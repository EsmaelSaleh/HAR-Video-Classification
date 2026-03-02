import os
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import tempfile

from inference import TRTInferenceEngine
from video_utils import extract_and_preprocess_frames, download_video_from_url
from schemas import URLRequest, PredictionResponse, HealthResponse

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Config via environment variables (easy to override in Docker) ─────────────
ENGINE_PATH   = os.getenv("ENGINE_PATH",   "models/videomae_har_fp16.engine")
ID2LABEL_PATH = os.getenv("ID2LABEL_PATH", "models/id2label.json")

# ── Global engine instance ────────────────────────────────────────────────────
engine: TRTInferenceEngine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the TRT engine once at startup; release on shutdown."""
    global engine
    logger.info(f"Loading TensorRT engine from: {ENGINE_PATH}")

    if not os.path.exists(ENGINE_PATH):
        raise FileNotFoundError(
            f"Engine file not found at '{ENGINE_PATH}'. "
            "Set the ENGINE_PATH environment variable or place the file in models/."
        )

    # Load id2label mapping
    if os.path.exists(ID2LABEL_PATH):
        with open(ID2LABEL_PATH) as f:
            raw = json.load(f)
        # JSON keys are always strings — convert to int
        id2label = {int(k): v for k, v in raw.items()}
        logger.info(f"Loaded {len(id2label)} class labels.")
    else:
        logger.warning(
            f"id2label file not found at '{ID2LABEL_PATH}'. "
            "Class names will default to 'Class_N'."
        )
        id2label = {}

    engine = TRTInferenceEngine(engine_path=ENGINE_PATH, id2label=id2label)
    logger.info("TensorRT engine ready.")

    yield  # Application runs here

    logger.info("Shutting down — releasing engine resources.")
    engine = None


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Human Activity Recognition API",
    description=(
        "Classifies human activities in video clips using a VideoMAE model "
        "optimized with TensorRT. Accepts file uploads or any video URL "
        "supported by yt-dlp (YouTube, TikTok, Twitter/X, direct MP4 links, etc.)"
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# ── Helper ────────────────────────────────────────────────────────────────────
def _run_inference_on_path(video_path: str) -> dict:
    """Shared logic: preprocess video → run TRT inference → return result dict."""
    try:
        frames = extract_and_preprocess_frames(video_path)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Frame extraction failed: {e}")

    try:
        return engine.predict(frames)
    except Exception as e:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Utility"])
def health_check():
    """Returns API health status and loaded model info."""
    return {
        "status": "healthy",
        "device": "cuda",
        "model":  "VideoMAE-TensorRT-FP16",
    }


@app.post("/predict/file", response_model=PredictionResponse, tags=["Prediction"])
async def predict_from_file(file: UploadFile = File(...)):
    """
    Upload a video file and get the predicted activity.

    Accepts any format readable by OpenCV (mp4, avi, mov, mkv, etc.)
    """
    if engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    temp_path = None
    try:
        suffix = os.path.splitext(file.filename or "video.mp4")[1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            temp_path = tmp.name
            tmp.write(await file.read())

        logger.info(f"Running inference on uploaded file: {file.filename}")
        result = _run_inference_on_path(temp_path)
        return JSONResponse(result)

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/predict/url", response_model=PredictionResponse, tags=["Prediction"])
async def predict_from_url(request: URLRequest):
    """
    Provide a video URL and get the predicted activity.

    Supports YouTube, TikTok, Twitter/X, Instagram, direct MP4 links,
    and any other source supported by yt-dlp.
    """
    if engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    temp_path = None
    try:
        logger.info(f"Downloading video from URL: {request.url}")
        try:
            temp_path = download_video_from_url(request.url)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        logger.info("Download complete. Running inference...")
        result = _run_inference_on_path(temp_path)
        return JSONResponse(result)

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
