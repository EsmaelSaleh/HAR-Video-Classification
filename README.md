# 🎬 Human Activity Recognition — VideoMAE + TensorRT

> **Technical Assessment — AI Engineer Position | Esmael Saleh**

A FastAPI service that classifies human activities in video clips. Supports file uploads and URL-based prediction (direct links, etc.).

**Supported Activities**: Clapping · Meet and Split · Sitting · Standing Still · Walking · Walking While Reading Book · Walking While Using Phone

---

## ⚡ Quick Start — CPU Docker (Any Machine)

> My local machine doesn't have TensorRT/GPU support, so I Dockerized a CPU version to make testing easy on any hardware.

```bash
cd app_cpu
docker build -t har-api .
docker run -p 7860:7860 har-api
```

The API will be live at **http://localhost:7860**

> To use a different port: `docker run -p 8080:8080 -e PORT=8080 har-api`

### 🌐 Live Demo (Hugging Face Spaces)

This project is also deployed online on Hugging Face Spaces:

🔗 **Space**: [HAR-VideoClassification](https://huggingface.co/spaces/Esmael-Saleh/HAR-VideoClassification)

You can test the API endpoints directly via the interactive docs:

🔗 **Swagger UI**: [Swagger UI HAR-VideoClassification](https://esmael-saleh-har-videoclassification.hf.space/docs)


---

## 🖥️ TensorRT GPU Inference

> For running on a machine with an NVIDIA GPU and TensorRT installed.

**1. Download the TensorRT engine** (if not already present):

The engine file `videomae_har_fp16.engine` (~173 MB) should be in `app/models/`. You can download it from:

📁 **Google Drive**: *[Here](https://drive.google.com/drive/folders/1erpuNu2hmlcoIseel41fCBgl3FpeH-tG?usp=sharing)*

**2. Install dependencies & run:**

```bash
cd app
pip install fastapi uvicorn python-multipart opencv-python-headless numpy yt-dlp httpx pycuda
# TensorRT must be installed separately: https://docs.nvidia.com/deeplearning/tensorrt/install-guide/
uvicorn main:app --host 0.0.0.0 --port 8000
```

---

## 📓 Kaggle Notebook (No Setup Required)

The notebook at `notebooks/har-kaggle-notebook.ipynb` contains the full training, evaluation, and inference pipeline. You can **try TensorRT inference directly on Kaggle's GPU without retraining** by downloading the whole `app/` directory — which contains the model and running scripts — from the [Google Drive](https://drive.google.com/file/d/13oEY5ZK19sFMXFlxVSICH65Nd9hnyPdK/view?usp=sharing). The inference step with downloading the folder is ready to run at **step 18** in the notebook.

> Everything runs out of the box on Kaggle — just upload the notebook, add the dataset to the notebook's **Input**, and run all cells.

The notebook covers:
- Data exploration & preprocessing
- Fine-tuning with DDP on Kaggle's dual T4 GPUs
- Evaluation (confusion matrix, ROC/PR curves, benchmarks)
- TensorRT engine export & inference
- PyTorch vs. TensorRT benchmark comparison
- FastAPI inference server

All generated charts and outputs are saved in `notebooks/notebook outputs/`.

All generated models are saved in Google Drive: [Here](https://drive.google.com/drive/folders/1erpuNu2hmlcoIseel41fCBgl3FpeH-tG?usp=sharing).

---

## 🔗 API Usage

### Health Check

```bash
curl http://localhost:7860/health
```

### Predict from Video File

```bash
curl -X POST http://localhost:7860/predict/file \
     -F "file=@your_video.mp4"
```

### Predict from URL

Supports YouTube, TikTok, Twitter/X, Instagram, direct `.mp4` links, and more.

```bash
curl -X POST http://localhost:7860/predict/url \
     -H "Content-Type: application/json" \
     -d '{"url": "https://www.youtube.com/watch?v=example"}'
```

### Response Format

```json
{
  "predicted_activity": "Walking",
  "confidence": 0.9823,
  "all_scores": {
    "Clapping": 0.0012,
    "Meet and Split": 0.0034,
    "Sitting": 0.0021,
    "Standing Still": 0.0045,
    "Walking": 0.9823,
    "Walking While Reading Book": 0.0041,
    "Walking While Using Phone": 0.0024
  }
}
```

Interactive docs are also available at `/docs` (Swagger UI).

---

## 📂 Project Structure

```
├── app/                     # GPU inference server (TensorRT)
│   ├── main.py              # FastAPI endpoints
│   ├── inference.py         # TensorRT engine wrapper
│   ├── video_utils.py       # Frame extraction & video downloading
│   ├── schemas.py           # Request/response models
│   └── models/              # Engine file + label mapping
│
├── app_cpu/                 # CPU inference server (Docker)
│   ├── app.py               # FastAPI app (PyTorch backend)
│   ├── Dockerfile
│   ├── requirements.txt
│   └── model_final/         # HuggingFace model weights
│
└── notebooks/
    ├── har-kaggle-notebook.ipynb   # Full training, evaluation, and inference
    └── notebook outputs/           # Charts, sample data, scripts
```

---

## 📦 Resources & Links

| Resource | Link |
|---|---|
| 📂 **Zipped `app/` directory** (TensorRT model + scripts) | [Google Drive](https://drive.google.com/file/d/13oEY5ZK19sFMXFlxVSICH65Nd9hnyPdK/view?usp=sharing) |
| 📦 **Full project (zipped)** | [Google Drive](https://drive.google.com/file/d/1XlUBCmK4jUgQStHt4jsxsTA7bCaBqENK/view?usp=sharing) |
| 🧠 **Generated models** | [Google Drive](https://drive.google.com/drive/folders/1erpuNu2hmlcoIseel41fCBgl3FpeH-tG?usp=sharing) |
| 📊 **W&B Training Report (also in `notebooks/notebook outputs/charts/wandb_report.jpeg`)** | [Weights & Biases](https://api.wandb.ai/links/esmael-saleh61-vortex-robotics/wvrnh1cm) |
| 🌐 **Live Demo** | [Hugging Face Space](https://huggingface.co/spaces/Esmael-Saleh/HAR-VideoClassification) |
