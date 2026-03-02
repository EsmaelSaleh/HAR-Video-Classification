import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401 — initializes CUDA context automatically
import numpy as np

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

# ImageNet normalization constants — must match training preprocessing
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RESIZE_TO   = (224, 224)
NUM_FRAMES  = 16


def trt_dtype_to_numpy(trt_dtype):
    mapping = {
        trt.float32: np.float32,
        trt.float16: np.float16,
        trt.int32:   np.int32,
        trt.int8:    np.int8,
        trt.bool:    np.bool_,
    }
    return mapping.get(trt_dtype, np.float32)


class TRTInferenceEngine:
    """
    Wraps a TensorRT engine for single-sample (batch=1) video inference.
    Designed to be instantiated once at startup and reused across requests.
    """

    def __init__(self, engine_path: str, id2label: dict):
        self.id2label = id2label

        # ── Load engine ──────────────────────────────────────────────────────
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(TRT_LOGGER)
            self.engine = runtime.deserialize_cuda_engine(f.read())

        self.context = self.engine.create_execution_context()
        self.stream   = cuda.Stream()

        # ── Allocate buffers for batch_size=1 ────────────────────────────────
        self._input_shape = (1, NUM_FRAMES, 3, *RESIZE_TO)  # (1, 16, 3, 224, 224)

        if not self.context.set_input_shape("pixel_values", self._input_shape):
            raise RuntimeError("TRT engine rejected the input shape. Check optimization profile.")

        self.inputs   = []
        self.outputs  = []

        for i in range(self.engine.num_io_tensors):
            name   = self.engine.get_tensor_name(i)
            mode   = self.engine.get_tensor_mode(name)
            dtype  = trt_dtype_to_numpy(self.engine.get_tensor_dtype(name))
            shape  = self.context.get_tensor_shape(name)
            size   = trt.volume(shape) * np.dtype(dtype).itemsize

            d_ptr  = cuda.mem_alloc(size)
            self.context.set_tensor_address(name, int(d_ptr))

            binding = {
                "name":      name,
                "dtype":     dtype,
                "shape":     tuple(shape),
                "d_ptr":     d_ptr,
                "host_data": np.empty(shape, dtype=dtype),
            }

            if mode == trt.TensorIOMode.INPUT:
                self.inputs.append(binding)
            else:
                self.outputs.append(binding)

        # Warmup — eliminates first-call latency spike
        self._warmup()

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(self, frames: np.ndarray) -> dict:
        """
        Run inference on a single video clip.

        Args:
            frames: float32 numpy array of shape (16, 3, 224, 224),
                    already normalized.

        Returns:
            {
                "predicted_activity": str,
                "confidence": float,
                "all_scores": {label: score, ...}
            }
        """
        # Add batch dim → (1, 16, 3, 224, 224) and cast to engine dtype
        inp_dtype = self.inputs[0]["dtype"]
        data = frames[np.newaxis].astype(inp_dtype)
        self.inputs[0]["host_data"] = data

        # Host → Device
        for inp in self.inputs:
            cuda.memcpy_htod_async(inp["d_ptr"], inp["host_data"], self.stream)

        # Inference
        self.context.execute_async_v3(stream_handle=self.stream.handle)

        # Device → Host
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out["host_data"], out["d_ptr"], self.stream)

        self.stream.synchronize()

        # Post-process logits
        logits = self.outputs[0]["host_data"][0].astype(np.float32)  # (num_classes,)
        probs  = self._softmax(logits)

        predicted_id    = int(np.argmax(probs))
        predicted_label = self.id2label.get(predicted_id, f"Class_{predicted_id}")

        all_scores = {
            self.id2label.get(i, f"Class_{i}"): round(float(p), 4)
            for i, p in enumerate(probs)
        }

        return {
            "predicted_activity": predicted_label,
            "confidence":         round(float(probs[predicted_id]), 4),
            "all_scores":         all_scores,
        }

    # ── Private helpers ───────────────────────────────────────────────────────

    def _warmup(self, iterations: int = 5):
        dummy = np.random.randn(*self._input_shape).astype(self.inputs[0]["dtype"])
        self.inputs[0]["host_data"] = dummy
        for _ in range(iterations):
            for inp in self.inputs:
                cuda.memcpy_htod_async(inp["d_ptr"], inp["host_data"], self.stream)
            self.context.execute_async_v3(stream_handle=self.stream.handle)
            for out in self.outputs:
                cuda.memcpy_dtoh_async(out["host_data"], out["d_ptr"], self.stream)
            self.stream.synchronize()

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x))
        return e / e.sum()
