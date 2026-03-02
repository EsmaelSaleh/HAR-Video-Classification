
import os, sys, json, warnings
warnings.filterwarnings("ignore")

# Patch for pytorchvideo compatibility with newer torchvision
import torchvision.transforms.functional
sys.modules["torchvision.transforms.functional_tensor"] = \
    sys.modules["torchvision.transforms.functional"]

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.cuda.amp import GradScaler, autocast
from torchvision import transforms as T

import decord
from decord import VideoReader, cpu

from transformers import VideoMAEForVideoClassification
from sklearn.utils.class_weight import compute_class_weight
import wandb

# ── Load shared config ────────────────────────────────────────────────────────
with open("/kaggle/working/train_config.json") as f:
    CONFIG = json.load(f)

label2id     = CONFIG["label2id"]
id2label     = {int(k): v for k, v in CONFIG["id2label"].items()}
train_labeled = CONFIG["train_labeled"]
val_labeled   = CONFIG["val_labeled"]
mean          = CONFIG["mean"]
std           = CONFIG["std"]
resize_to     = tuple(CONFIG["resize_to"])   # (H, W)
num_frames    = CONFIG["num_frames"]

# ── Custom Dataset (decord-based, supports len()) ─────────────────────────────
class HARVideoDataset(Dataset):
    def __init__(self, labeled_paths, num_frames, transform=None):
        self.labeled_paths = labeled_paths
        self.num_frames    = num_frames
        self.transform     = transform

    def __len__(self):
        return len(self.labeled_paths)

    def __getitem__(self, idx):
        video_path, meta = self.labeled_paths[idx]
        label            = meta["label"]
        try:
            vr      = VideoReader(video_path, ctx=cpu(0))
            total   = len(vr)
            indices = np.linspace(0, total - 1, self.num_frames, dtype=int)
            frames  = vr.get_batch(indices).asnumpy()   # (T, H, W, C) uint8
        except Exception:
            frames = np.zeros((self.num_frames, resize_to[0], resize_to[1], 3), dtype=np.uint8)

        frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0  # (T, C, H, W)
        if self.transform:
            frames = torch.stack([self.transform(f) for f in frames])           # (T, C, H, W)
        return frames, label  # (T, C, H, W), int

# ── Transforms ────────────────────────────────────────────────────────────────
normalize = T.Normalize(mean=mean, std=std)

train_transform = T.Compose([
    T.Resize((resize_to[0] + 32, resize_to[1] + 32)),
    T.RandomCrop(resize_to),
    T.RandomHorizontalFlip(p=0.5),
    normalize,
])
val_transform = T.Compose([
    T.Resize(resize_to),
    normalize,
])

train_ds = HARVideoDataset(train_labeled, num_frames, transform=train_transform)
val_ds   = HARVideoDataset(val_labeled,   num_frames, transform=val_transform)

def collate_fn(batch):
    frames = torch.stack([item[0] for item in batch])  # (B, T, C, H, W)
    labels = torch.tensor([item[1] for item in batch])
    return {"pixel_values": frames, "labels": labels}

# ── DDP init ──────────────────────────────────────────────────────────────────
dist.init_process_group(backend="nccl")
local_rank = int(os.environ["LOCAL_RANK"])
world_size = dist.get_world_size()
is_main    = (local_rank == 0)
torch.cuda.set_device(local_rank)
device = torch.device(f"cuda:{local_rank}")

if is_main:
    wandb.init(project="har-videomae", config=CONFIG, name="ddp-training")

train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=local_rank, shuffle=True)
val_sampler   = DistributedSampler(val_ds,   num_replicas=world_size, rank=local_rank, shuffle=False)

train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"],
                          sampler=train_sampler, collate_fn=collate_fn,
                          num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=CONFIG["batch_size"],
                          sampler=val_sampler,   collate_fn=collate_fn,
                          num_workers=2, pin_memory=True)

# ── Model ─────────────────────────────────────────────────────────────────────
model = VideoMAEForVideoClassification.from_pretrained(
    CONFIG["local_model_path"],
    label2id=label2id, id2label=id2label,
    ignore_mismatched_sizes=True,
).to(device)
model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

# ── Weighted loss ─────────────────────────────────────────────────────────────
train_labels_arr = np.array([entry[1]["label"] for entry in train_labeled])
cw = compute_class_weight("balanced", classes=np.arange(len(label2id)), y=train_labels_arr)
criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float).to(device))

# ── Optimizer & scheduler ─────────────────────────────────────────────────────
optimizer    = torch.optim.AdamW(model.parameters(),
                                  lr=CONFIG["learning_rate"],
                                  weight_decay=CONFIG["weight_decay"])
total_steps  = len(train_loader) * CONFIG["num_epochs"]
from torch.optim.lr_scheduler import OneCycleLR
scheduler = OneCycleLR(optimizer, max_lr=CONFIG["learning_rate"],
                       total_steps=total_steps, pct_start=CONFIG["warmup_ratio"])
scaler = GradScaler(enabled=CONFIG["mixed_precision"])

# ── Training loop ─────────────────────────────────────────────────────────────
best_val_acc = 0.0
history = {"train_loss": [], "val_loss": [], "val_acc": []}

for epoch in range(CONFIG["num_epochs"]):
    train_sampler.set_epoch(epoch)
    model.train()
    epoch_loss, correct, total = 0.0, 0, 0

    for step, batch in enumerate(train_loader):
        pv     = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        with autocast(enabled=CONFIG["mixed_precision"]):
            outputs = model(pixel_values=pv)
            loss    = criterion(outputs.logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        epoch_loss += loss.item()
        preds    = outputs.logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

        if is_main and step % 10 == 0:
            wandb.log({"train/loss": loss.item(),
                       "train/lr":   scheduler.get_last_lr()[0],
                       "epoch": epoch,
                       "step":  step + epoch * len(train_loader)})
            print(f"Epoch {epoch+1}/{CONFIG['num_epochs']} | "
                  f"Step {step}/{len(train_loader)} | Loss: {loss.item():.4f}")

    # ── Validation ────────────────────────────────────────────────────────────
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for batch in val_loader:
            pv     = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            with autocast(enabled=CONFIG["mixed_precision"]):
                outputs = model(pixel_values=pv)
                loss    = criterion(outputs.logits, labels)
            val_loss    += loss.item()
            val_correct += (outputs.logits.argmax(1) == labels).sum().item()
            val_total   += labels.size(0)

    train_acc = correct    / max(total,     1)
    val_acc   = val_correct / max(val_total, 1)
    avg_train = epoch_loss / max(len(train_loader), 1)
    avg_val   = val_loss   / max(len(val_loader),   1)

    if is_main:
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        history["val_acc"].append(val_acc)
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}: train_loss={avg_train:.4f} | "
              f"val_loss={avg_val:.4f} | val_acc={val_acc:.4f}")
        print(f"{'='*60}\n")
        wandb.log({"val/loss": avg_val, "val/accuracy": val_acc, "epoch": epoch+1})

        ckpt = {
            "epoch":               epoch,
            "model_state_dict":    model.module.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc":             val_acc,
            "history":             history,
        }
        torch.save(ckpt, f"{CONFIG['checkpoint_dir']}/epoch_{epoch+1}.pt")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(ckpt, f"{CONFIG['checkpoint_dir']}/best_model.pt")
            model.module.save_pretrained(CONFIG["final_model_dir"])
            print(f"  💾 New best model saved (val_acc={best_val_acc:.4f})")

    dist.barrier()

if is_main:
    wandb.finish()
    with open("/kaggle/working/train_history.json", "w") as f:
        json.dump(history, f)
    print("Training complete!")

dist.destroy_process_group()

