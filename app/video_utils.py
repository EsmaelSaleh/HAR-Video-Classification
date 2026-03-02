import cv2
import numpy as np
import tempfile
import os
import httpx
import yt_dlp

# Must match training preprocessing and TRT engine constants
MEAN       = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD        = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RESIZE_TO  = (224, 224)
NUM_FRAMES = 16


def extract_and_preprocess_frames(video_path: str, num_frames: int = NUM_FRAMES) -> np.ndarray:
    """
    Opens a video file, uniformly samples `num_frames` frames,
    resizes, normalizes, and returns a float32 array of shape (T, C, H, W).

    Raises:
        ValueError: if the video cannot be read or has no frames.
    """
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if frame_count <= 0:
        cap.release()
        raise ValueError("Could not read video or video has no frames.")

    # Uniformly sample frame indices across the full video duration
    indices = set(np.linspace(0, frame_count - 1, num_frames, dtype=int))
    frames_dict = {}

    for idx in range(frame_count):
        ret, frame = cap.read()
        if not ret:
            break
        if idx in indices:
            frame_rgb        = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_resized    = cv2.resize(frame_rgb, RESIZE_TO)
            frame_scaled     = frame_resized.astype(np.float32) / 255.0
            frame_normalized = (frame_scaled - MEAN) / STD
            frame_transposed = np.transpose(frame_normalized, (2, 0, 1))  # HWC → CHW
            frames_dict[idx] = frame_transposed

    cap.release()

    processed = [frames_dict[i] for i in sorted(frames_dict.keys())]

    # Pad by repeating last frame if video is shorter than expected
    while len(processed) < num_frames:
        processed.append(processed[-1])

    processed = processed[:num_frames]
    return np.array(processed, dtype=np.float32)  # (T, C, H, W)


def _is_direct_video_url(url: str) -> bool:
    """
    Returns True if the URL points directly to a video file.
    These should be downloaded with httpx, not yt-dlp.
    """
    DIRECT_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".m4v")
    clean = url.split("?")[0].lower()  # Strip query params before checking extension
    return any(clean.endswith(ext) for ext in DIRECT_EXTENSIONS)


def _download_direct(url: str) -> str:
    """
    Downloads a direct video file URL using httpx (streaming).
    Returns the path to the saved temp file.
    """
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
    try:
        with os.fdopen(tmp_fd, "wb") as f:
            with httpx.Client(follow_redirects=True, timeout=60.0) as client:
                with client.stream("GET", url) as response:
                    if response.status_code != 200:
                        raise ValueError(
                            f"Failed to download video — HTTP {response.status_code}"
                        )
                    for chunk in response.iter_bytes(chunk_size=8192):
                        f.write(chunk)

        if os.path.getsize(tmp_path) == 0:
            raise ValueError("Downloaded file is empty.")

        return tmp_path

    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise ValueError(f"Direct download failed: {e}")


def _download_with_ytdlp(url: str) -> str:
    """
    Downloads a video from a platform URL (YouTube, TikTok, Twitter/X, etc.)
    using yt-dlp. Returns the path to the saved temp file.
    """
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
    os.close(tmp_fd)

    ydl_opts = {
        "format":              "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl":             tmp_path.replace(".mp4", "") + ".%(ext)s",
        "quiet":               True,
        "no_warnings":         True,
        "merge_output_format": "mp4",
        "socket_timeout":      30,
        "retries":             3,
        "fragment_retries":    3,
    }

    ext = "mp4"
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            ext  = info.get("ext", "mp4")

        # yt-dlp appends its own extension — resolve the actual output file
        expected_path = tmp_path.replace(".mp4", "") + f".{ext}"
        if not os.path.exists(expected_path):
            expected_path = tmp_path.replace(".mp4", "") + ".mp4"

        if not os.path.exists(expected_path) or os.path.getsize(expected_path) == 0:
            raise ValueError("yt-dlp produced an empty or missing file.")

        # Remove the original empty placeholder if different from output
        if os.path.exists(tmp_path) and tmp_path != expected_path:
            os.remove(tmp_path)

        return expected_path

    except yt_dlp.utils.DownloadError as e:
        for p in [tmp_path, tmp_path.replace(".mp4", f".{ext}")]:
            if os.path.exists(p):
                os.remove(p)
        raise ValueError(f"yt-dlp could not download the video: {e}")
    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise ValueError(f"Unexpected error during yt-dlp download: {e}")


def download_video_from_url(url: str) -> str:
    """
    Smart video downloader — routes to the right strategy based on the URL:
      - Direct video file URLs (.mp4, .mov, etc.) → downloaded with httpx
      - Platform URLs (YouTube, TikTok, Twitter/X, etc.) → downloaded with yt-dlp

    The caller is responsible for deleting the returned file after use.

    Raises:
        ValueError: if the download fails for any reason.
    """
    if _is_direct_video_url(url):
        return _download_direct(url)
    else:
        return _download_with_ytdlp(url)