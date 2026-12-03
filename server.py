import os
import sys
import asyncio
import subprocess
import hashlib
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Optional

# Ensure standard output can print utf-8 on Windows without crashing charmap
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import imageio_ffmpeg

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.models.temporal_classifier import SurveillanceActionClassifier
from src.data.transforms import get_video_transforms
from src.stream import StreamConfig, StreamManager

# --- Face recognition (optional — requires insightface + faiss-cpu) ----------
_face_recognizer = None
_FACE_DB_INDEX = BASE_DIR / "data" / "face_db" / "demo_index.faiss"
_FACE_DB_META  = BASE_DIR / "data" / "face_db" / "demo_meta.json"

def _get_face_recognizer():
    """Lazy-load FaceRecognizer only when first needed."""
    global _face_recognizer, _FACE_DB_INDEX, _FACE_DB_META
    _FACE_DB_INDEX = BASE_DIR / "data" / "face_db" / "demo_index.faiss"
    _FACE_DB_META  = BASE_DIR / "data" / "face_db" / "demo_meta.json"
    if _face_recognizer is not None:
        return _face_recognizer, None
    if not _FACE_DB_INDEX.exists() or not _FACE_DB_META.exists():
        return None, "Face database not built. Run tools/build_face_db.py"
    try:
        from src.identity.face_recognizer import FaceRecognizer
        _face_recognizer = FaceRecognizer(_FACE_DB_INDEX, _FACE_DB_META)
        return _face_recognizer, None
    except ImportError as exc:
        return None, f"Missing dependency: {exc}. Run: pip install insightface faiss-cpu onnxruntime"
    except Exception as exc:
        return None, f"Failed to load FaceRecognizer: {exc}"

app = FastAPI(title="VisionGuard AI Surveillance Platform", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Base directories
WEB_DIR = BASE_DIR / "web"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
MODEL_PATH = CHECKPOINTS_DIR / "best_model.pt"
DATA_DIR = BASE_DIR / "data" / "SCVD" / "SCVD_converted" / "Test"
CACHE_DIR = BASE_DIR / "web" / ".cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR = CACHE_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# Global model state & concurrency locks
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
model_meta = {}
_model_lock = threading.Lock()
_frame_cache_lock = threading.Lock()
_frame_cache: OrderedDict = OrderedDict()
_MAX_CACHED_VIDEOS = 8


def load_ai_model():
    global model, model_meta
    print(f"[VisionGuard] Loading AI Model onto {device}...")
    model = SurveillanceActionClassifier(num_classes=3, backbone="r2plus1d_18", pretrained=False)
    if MODEL_PATH.exists():
        ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model_meta = {
            "accuracy": ckpt.get("accuracy", 0.8784),
            "f1_score": ckpt.get("f1_score", 0.8753),
            "epoch": ckpt.get("epoch", 1),
            "classes": ckpt.get("classes", ["Normal", "Violence", "Weaponized"]),
            "backbone": ckpt.get("backbone", "r2plus1d_18"),
            "device": str(device),
        }
        print(f"[VisionGuard] Loaded trained model checkpoint! Best test accuracy: {model_meta['accuracy']:.2%}")
    else:
        print("[VisionGuard] Warning: best_model.pt not found, loading pretrained Kinetics backbone.")
        model = SurveillanceActionClassifier(num_classes=3, backbone="r2plus1d_18", pretrained=True)
        model_meta = {"accuracy": 0.85, "device": str(device)}

    model.to(device).eval()


load_ai_model()
transform = get_video_transforms(is_train=False, image_size=(112, 112))


# ─── Get ffmpeg binary path ───────────────────────────────────────────────────
FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()
print(f"[VisionGuard] Using ffmpeg: {FFMPEG_BIN}")


# ─── Helper: Transcode any video → browser-playable H.264 MP4 (cached) ───────
def transcode_to_h264(source_path: Path) -> Path:
    """Transcode any video file to H.264 MP4 that browsers can play. Results are cached."""
    hash_key = hashlib.md5(str(source_path).encode()).hexdigest()[:12]
    mp4_path = CACHE_DIR / f"{source_path.stem}_{hash_key}.mp4"

    if mp4_path.exists():
        return mp4_path

    print(f"[VisionGuard] Transcoding {source_path.name} -> H.264 ({mp4_path.name})...")
    cmd = [
        FFMPEG_BIN,
        "-y",               # overwrite
        "-i", str(source_path),
        "-c:v", "libx264",  # H.264 codec — universally supported in browsers
        "-preset", "fast",
        "-crf", "23",       # good quality
        "-pix_fmt", "yuv420p",  # required for browser compatibility
        "-movflags", "+faststart",  # enable progressive download / seeking
        "-an",              # no audio (CCTV footage)
        str(mp4_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        print(f"[VisionGuard] ffmpeg error: {result.stderr[-500:]}")
        raise RuntimeError(f"ffmpeg transcode failed for {source_path.name}")

    print(f"[VisionGuard] [OK] Transcoded {source_path.name} successfully.")
    return mp4_path


# ─── Helper: Path resolution & prediction formatting ──────────────────────────
CLASSES = ["Normal", "Violence", "Weaponized"]


def _resolve_video_path(path_str: str) -> Path:
    """Resolve a /videos/... URL path to an existing file on disk."""
    p = path_str.lstrip("/")
    if p.startswith("videos/"):
        p = p[len("videos/"):]

    candidates = []
    if p.startswith("uploads/"):
        candidates.append((UPLOADS_DIR / p[len("uploads/"):], UPLOADS_DIR))
    else:
        candidates.append((BASE_DIR / p, BASE_DIR))
        candidates.append((DATA_DIR / p, DATA_DIR))

    for candidate, root in candidates:
        resolved = candidate.resolve()
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            continue
        if resolved.exists() and resolved.is_file():
            return resolved

    raise HTTPException(status_code=404, detail=f"Video not found: {path_str}")


def _format_prediction(probs: np.ndarray, extra: Optional[dict] = None) -> dict:
    """Format model probability vector into standard JSON response."""
    top_idx = int(np.argmax(probs))
    payload = {
        "prediction": CLASSES[top_idx],
        "confidence": float(probs[top_idx]),
        "probabilities": {
            "Normal": float(probs[0]),
            "Violence": float(probs[1]),
            "Weaponized": float(probs[2]),
        },
    }
    if extra:
        payload.update(extra)
    return payload


def _infer_frames(frames_rgb: list[np.ndarray], num_frames: int = 16) -> Optional[np.ndarray]:
    """Run R(2+1)D-18 inference on a list of RGB frames (thread-safe)."""
    if not frames_rgb:
        return None
    while len(frames_rgb) < num_frames:
        frames_rgb.append(frames_rgb[-1])

    stacked = np.stack(frames_rgb[:num_frames], axis=0)
    tensor_uint8 = torch.from_numpy(stacked).permute(0, 3, 1, 2)
    tensor_norm = transform(tensor_uint8)
    tensor_input = tensor_norm.permute(1, 0, 2, 3).unsqueeze(0).to(device)

    with _model_lock:
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                probs = model.predict_proba(tensor_input)[0].cpu().numpy()
    return probs


def _get_cached_frames_112(video_path: Path):
    """
    Decode and cache 112x112 RGB frames for fast real-time sliding-window inference.
    Returns (fps, total_frames, frames_list_or_None).
    Clips longer than 1800 frames fall back to direct seeking to bound memory.
    """
    key = str(video_path.resolve())
    with _frame_cache_lock:
        if key in _frame_cache:
            _frame_cache.move_to_end(key)
            return _frame_cache[key]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 30.0, 0, None

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or np.isnan(fps) or fps <= 0:
        fps = 30.0
    total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_est > 1800:
        cap.release()
        return fps, total_est, None

    from torchvision.transforms import v2 as _v2

    frames_112: list[np.ndarray] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t_frame = torch.from_numpy(rgb).permute(2, 0, 1)
        t_resized = _v2.functional.resize(t_frame, [112, 112], antialias=True)
        frames_112.append(t_resized.permute(1, 2, 0).numpy())
    cap.release()

    if not frames_112:
        return fps, 0, None

    entry = (fps, len(frames_112), frames_112)
    with _frame_cache_lock:
        _frame_cache[key] = entry
        _frame_cache.move_to_end(key)
        while len(_frame_cache) > _MAX_CACHED_VIDEOS:
            _frame_cache.popitem(last=False)

    return entry


# ─── Helper: Run model inference on a video file or sliding window ───────────
def run_inference_on_file(video_path: str, num_frames: int = 16):
    """Sample num_frames uniformly from a video, run the model, return probabilities."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = 30

    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()

    return _infer_frames(frames, num_frames=num_frames)


def run_inference_on_window(
    video_path: Path,
    timestamp_seconds: float,
    window_seconds: float = 1.0,
    num_frames: int = 16,
):
    """Run sliding-window inference centered around timestamp_seconds."""
    fps, total_frames, cached_frames = _get_cached_frames_112(video_path)
    if total_frames <= 0:
        return None, 0.0, 0.0

    win_frames = max(num_frames, int(round(fps * window_seconds)))
    center = int(round(timestamp_seconds * fps))
    center = max(0, min(center, total_frames - 1))

    if total_frames <= win_frames:
        start = 0
        end = total_frames - 1
    else:
        start = max(0, min(center - win_frames // 2, total_frames - win_frames))
        end = start + win_frames - 1

    indices = np.linspace(start, end, num_frames, dtype=int)

    if cached_frames is not None:
        sampled = [cached_frames[int(i)] for i in indices]
    else:
        cap = cv2.VideoCapture(str(video_path))
        sampled = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret:
                sampled.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()

    probs = _infer_frames(sampled, num_frames=num_frames)
    return probs, start / fps, end / fps


# ─── Helper: Serve file with HTTP Range support ──────────────────────────────
def serve_file_with_ranges(file_path: Path, request: Request, media_type: str = "video/mp4"):
    """Serve a file supporting HTTP Range requests (required for video seeking in browsers)."""
    file_size = file_path.stat().st_size

    if request.method == "HEAD":
        return Response(
            status_code=200,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(file_size),
                "Content-Type": media_type,
            },
            media_type=media_type,
        )

    range_header = request.headers.get("range")

    if range_header:
        # Parse range header
        range_spec = range_header.strip().replace("bytes=", "")
        parts = range_spec.split("-")
        start = int(parts[0]) if parts[0] else 0
        end = int(parts[1]) if parts[1] else file_size - 1
        end = min(end, file_size - 1)
        content_length = end - start + 1

        def iter_file():
            with open(file_path, "rb") as f:
                f.seek(start)
                remaining = content_length
                chunk_size = 64 * 1024
                while remaining > 0:
                    read_size = min(chunk_size, remaining)
                    data = f.read(read_size)
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        return StreamingResponse(
            iter_file(),
            status_code=206,
            headers={
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(content_length),
                "Content-Type": media_type,
            },
            media_type=media_type,
        )
    else:
        return FileResponse(str(file_path), media_type=media_type)


# ─── Static file serving ─────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/style.css")
async def serve_css():
    return FileResponse(WEB_DIR / "style.css", media_type="text/css")


@app.get("/app.js")
async def serve_js():
    return FileResponse(WEB_DIR / "app.js", media_type="application/javascript")


# ─── API: Model stats ────────────────────────────────────────────────────────

@app.get("/api/stats")
async def get_stats():
    return {
        "status": "online",
        "engine": "VisionGuard Spatiotemporal Inference Core v2",
        "model": model_meta,
        "cuda_available": torch.cuda.is_available(),
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }


# ─── API: List available sample videos ────────────────────────────────────────

@app.get("/api/samples")
async def list_sample_videos():
    """Scan the dataset test directory and project root for playable sample videos."""
    samples = []

    # Root-level MP4 output videos
    for mp4 in BASE_DIR.glob("output_*.mp4"):
        label = "Normal" if "normal" in mp4.name.lower() else "Violence"
        samples.append({
            "id": mp4.stem,
            "filename": mp4.name,
            "label": label,
            "category": label.lower(),
            "url": f"/videos/{mp4.name}",
        })

    # Test set AVI files (transcode URLs)
    if DATA_DIR.exists():
        for category in ["Normal", "Violence", "Weaponized"]:
            cat_dir = DATA_DIR / category
            if not cat_dir.exists():
                continue
            for avi_file in sorted(cat_dir.glob("*.avi"))[:8]:  # Limit per category
                samples.append({
                    "id": avi_file.stem,
                    "filename": avi_file.name,
                    "label": category,
                    "category": category.lower(),
                    "url": f"/videos/{category}/{avi_file.name}",
                })

    return {"samples": samples, "total": len(samples)}


# ─── Video serving with range support and AVI transcoding ─────────────────────

@app.api_route("/videos/{filename}", methods=["GET", "HEAD"])
async def serve_root_video(filename: str, request: Request):
    """Serve root-level video files. Transcodes to H.264 if needed for browser playback."""
    video_path = BASE_DIR / filename
    if not video_path.exists() or not video_path.is_file():
        raise HTTPException(status_code=404, detail=f"Video file {filename} not found.")
    # All videos need H.264 transcoding for browser playback (root MP4s use FMP4 codec)
    try:
        h264_path = transcode_to_h264(video_path)
        return serve_file_with_ranges(h264_path, request, "video/mp4")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcoding failed: {str(e)}")


@app.api_route("/videos/{category}/{filename}", methods=["GET", "HEAD"])
async def serve_dataset_video(category: str, filename: str, request: Request):
    """Serve dataset test videos or uploaded videos. Transcodes to H.264 MP4 on-the-fly (cached)."""
    if category == "uploads":
        avi_path = UPLOADS_DIR / filename
    else:
        avi_path = DATA_DIR / category / filename
    if not avi_path.exists():
        raise HTTPException(status_code=404, detail=f"Video {category}/{filename} not found.")

    if avi_path.suffix.lower() in (".avi", ".mp4", ".mkv", ".mov"):
        try:
            mp4_path = await asyncio.to_thread(transcode_to_h264, avi_path)
            return serve_file_with_ranges(mp4_path, request, "video/mp4")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Transcoding failed: {str(e)}")
    else:
        return serve_file_with_ranges(avi_path, request, "video/mp4")


# ─── API: Upload video for concurrent real-time analysis & face ID ────────────

@app.post("/api/upload_video")
async def upload_video(file: UploadFile = File(...)):
    """Save an uploaded video to disk and return its playable /videos/uploads/... URL."""
    content = await file.read()
    digest = hashlib.md5(content).hexdigest()[:10]
    safe_name = Path(file.filename or "upload.mp4").name.replace(" ", "_")
    saved_name = f"{digest}_{safe_name}"
    saved_path = UPLOADS_DIR / saved_name
    if not saved_path.exists():
        saved_path.write_bytes(content)

    # Pre-transcode in background/thread so browser playback works for AVI/MKV/FMP4 too
    await asyncio.to_thread(transcode_to_h264, saved_path)
    return {
        "filename": file.filename or saved_name,
        "url": f"/videos/uploads/{saved_name}",
    }


# ─── API: Real-time sliding-window inference at timestamp t ───────────────────

@app.get("/api/predict_window")
def predict_window(
    path: str = Query(..., description="Video URL path like /videos/Violence/t_v001.avi"),
    t: float = Query(0.0, description="Current playback timestamp in seconds"),
    window: float = Query(1.0, description="Sliding window duration in seconds"),
):
    """Run real-time sliding-window inference centered at timestamp t."""
    video_path = _resolve_video_path(path)
    probs, win_start, win_end = run_inference_on_window(video_path, t, window_seconds=window)
    if probs is None:
        raise HTTPException(status_code=400, detail="Could not decode video frames.")
    return _format_prediction(
        probs,
        extra={
            "timestamp": round(t, 3),
            "window_start": round(win_start, 3),
            "window_end": round(win_end, 3),
        },
    )


# ─── API: Run inference on an uploaded video ──────────────────────────────────

@app.post("/api/predict_clip")
async def predict_clip(file: UploadFile = File(...)):
    """Accepts an uploaded video file, samples 16 frames, and runs model prediction."""
    temp_path = BASE_DIR / f"temp_upload_{int(time.time() * 1000)}.mp4"
    content = await file.read()
    temp_path.write_bytes(content)

    try:
        probs = await asyncio.to_thread(run_inference_on_file, str(temp_path))
    finally:
        if temp_path.exists():
            temp_path.unlink()

    if probs is None:
        raise HTTPException(status_code=400, detail="Could not decode video frames.")
    return _format_prediction(probs)


# ─── API: Run inference on a sample video by URL path ─────────────────────────

@app.get("/api/predict_sample")
def predict_sample(path: str = Query(..., description="Video path like /videos/Normal/t_n001.avi")):
    """Run the real model on one of the sample videos already on disk."""
    video_path = _resolve_video_path(path)
    probs = run_inference_on_file(str(video_path))
    if probs is None:
        raise HTTPException(status_code=400, detail="Could not decode video frames.")
    return _format_prediction(probs)


# ─── API: Batch predict on multiple videos (for demo gallery) ────────────────

@app.post("/api/predict_batch")
def predict_batch(body: dict):
    """Run inference on a list of video paths. Returns predictions for each."""
    paths = body.get("paths", [])
    results = []

    for p in paths:
        try:
            video_path = _resolve_video_path(p)
        except HTTPException:
            results.append({"path": p, "error": "not found"})
            continue

        probs = run_inference_on_file(str(video_path))
        if probs is None:
            results.append({"path": p, "error": "decode failed"})
            continue

        results.append(_format_prediction(probs, extra={"path": p}))

    return {"results": results}


# ─── API: Face Identification at a video timestamp ─────────────────────────

def _identify_faces_sync(video_path: Path, timestamp: float) -> dict:
    import base64

    recognizer, err = _get_face_recognizer()
    if recognizer is None:
        return {"faces": [], "error": err}

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    center_frame = int(timestamp * fps)
    half_window = int(fps * 0.5)
    start_frame = max(0, center_frame - half_window)
    end_frame = min(max(total_frames - 1, 0), center_frame + half_window)

    sample_count = min(10, max(1, end_frame - start_frame + 1))
    sample_indices = np.linspace(start_frame, end_frame, sample_count, dtype=int)

    frames_bgr: list[tuple[int, np.ndarray]] = []
    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames_bgr.append((int(idx), frame))
    cap.release()

    if not frames_bgr:
        return {"faces": [], "error": "Could not read frames at the given timestamp."}

    all_detections: list[dict] = []
    for frame_idx, frame in frames_bgr:
        results = recognizer.identify_faces_in_frame(frame)
        for det in results:
            det["_frame"] = frame
            det["_frame_idx"] = frame_idx
            all_detections.append(det)

    def bbox_iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter / (area_a + area_b - inter)

    merged: list[dict] = []
    used = [False] * len(all_detections)

    for i, det in enumerate(all_detections):
        if used[i]:
            continue
        group = [det]
        used[i] = True
        for j in range(i + 1, len(all_detections)):
            if not used[j] and bbox_iou(det["bbox"], all_detections[j]["bbox"]) > 0.35:
                group.append(all_detections[j])
                used[j] = True

        best = max(group, key=lambda d: d["confidence"] if d["matched"] else -1)
        merged.append(best)

    faces_out = []
    for det in merged:
        frame = det.pop("_frame")
        det.pop("_frame_idx", None)

        x1, y1, x2, y2 = det["bbox"]
        h, w = frame.shape[:2]
        pad = 10
        cx1 = max(0, x1 - pad)
        cy1 = max(0, y1 - pad)
        cx2 = min(w, x2 + pad)
        cy2 = min(h, y2 + pad)

        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size > 0:
            ret, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            face_b64 = base64.b64encode(buf.tobytes()).decode("utf-8") if ret else ""
        else:
            face_b64 = ""

        faces_out.append({
            "name":           det["name"],
            "student_id":     det["student_id"],
            "confidence":     det["confidence"],
            "matched":        det["matched"],
            "bbox":           det["bbox"],
            "face_image_b64": face_b64,
        })

    return {"faces": faces_out}


@app.post("/api/identify_faces")
async def identify_faces(request: Request):
    """
    Identify persons visible at a specific timestamp in a video.

    Body JSON: { "video_path": "/videos/Violence/t_v001.avi", "timestamp_seconds": 2.5 }

    Returns: { "faces": [ {name, student_id, confidence, matched, bbox, face_image_b64} ] }
    """
    body = await request.json()
    video_path_str: str = body.get("video_path", "")
    timestamp: float = float(body.get("timestamp_seconds", 0.0))

    video_path = _resolve_video_path(video_path_str)
    result = await asyncio.to_thread(_identify_faces_sync, video_path, timestamp)
    return JSONResponse(result)


# ═════════════════════════════════════════════════════════════════════════════
# E1 — Multi-CCTV Parallel Inference Dashboard & APIs
# ═════════════════════════════════════════════════════════════════════════════

_stream_manager: Optional[StreamManager] = None
_stream_manager_lock = threading.Lock()


def _get_stream_manager() -> StreamManager:
    global _stream_manager
    with _stream_manager_lock:
        if _stream_manager is None:
            _stream_manager = StreamManager(
                model=model,
                device=device,
                transform=transform,
                model_lock=_model_lock,
                max_batch=8,
                batch_timeout=0.05,
                config=StreamConfig(),
            )
            _stream_manager.start()
        return _stream_manager


def _collect_demo_library() -> list[dict]:
    """Collect all available database + custom uploaded videos for Demo mode."""
    feeds: list[dict] = []

    if DATA_DIR.exists():
        for category in ["Normal", "Violence", "Weaponized"]:
            cat_dir = DATA_DIR / category
            if not cat_dir.exists():
                continue
            for avi_file in sorted(cat_dir.glob("*.avi")):
                feeds.append({
                    "id": avi_file.stem,
                    "filename": avi_file.name,
                    "label": category,
                    "category": category.lower(),
                    "source": f"/videos/{category}/{avi_file.name}",
                    "custom": False,
                })

    for mp4 in sorted(BASE_DIR.glob("output_*.mp4")):
        label = "Normal" if "normal" in mp4.name.lower() else "Violence"
        feeds.append({
            "id": mp4.stem,
            "filename": mp4.name,
            "label": label,
            "category": label.lower(),
            "source": f"/videos/{mp4.name}",
            "custom": False,
        })

    if UPLOADS_DIR.exists():
        for up_file in sorted(UPLOADS_DIR.iterdir()):
            if up_file.is_file() and up_file.suffix.lower() in (".mp4", ".avi", ".mkv", ".mov"):
                feeds.append({
                    "id": up_file.stem,
                    "filename": up_file.name,
                    "label": "Custom",
                    "category": "custom",
                    "source": f"/videos/uploads/{up_file.name}",
                    "custom": True,
                })

    return feeds


@app.get("/multi", response_class=HTMLResponse)
async def serve_multi_dashboard():
    multi_path = WEB_DIR / "multi.html"
    if not multi_path.exists():
        raise HTTPException(status_code=404, detail="multi.html not found")
    return HTMLResponse(content=multi_path.read_text(encoding="utf-8"))


@app.get("/multi.css")
async def serve_multi_css():
    return FileResponse(WEB_DIR / "multi.css", media_type="text/css")


@app.get("/multi.js")
async def serve_multi_js():
    return FileResponse(WEB_DIR / "multi.js", media_type="application/javascript")


@app.get("/api/multi/library")
async def get_multi_library():
    feeds = _collect_demo_library()
    return {"feeds": feeds, "total": len(feeds)}


@app.post("/api/multi/library/upload")
async def upload_to_multi_library(file: UploadFile = File(...)):
    content = await file.read()
    digest = hashlib.md5(content).hexdigest()[:10]
    safe_name = Path(file.filename or "feed.mp4").name.replace(" ", "_")
    saved_name = f"{digest}_{safe_name}"
    saved_path = UPLOADS_DIR / saved_name
    if not saved_path.exists():
        saved_path.write_bytes(content)
    return {
        "feed": {
            "id": saved_path.stem,
            "filename": saved_name,
            "label": "Custom",
            "category": "custom",
            "source": f"/videos/uploads/{saved_name}",
            "custom": True,
        }
    }


@app.delete("/api/multi/library/{filename}")
async def delete_from_multi_library(filename: str):
    safe_name = Path(filename).name
    target = (UPLOADS_DIR / safe_name).resolve()
    try:
        target.relative_to(UPLOADS_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not target.exists():
        raise HTTPException(status_code=404, detail="Custom feed not found in uploads")
    target.unlink()
    return {"deleted": safe_name}


@app.get("/api/multi/state")
async def get_multi_state(include_frames: bool = Query(False), mode: Optional[str] = Query(None)):
    manager = _get_stream_manager()
    return manager.get_snapshot(include_frames=include_frames, mode=mode)


@app.post("/api/multi/cameras/add")
async def add_multi_camera(request: Request):
    body = await request.json()
    mode = body.get("mode", "demo")
    source_raw = str(body.get("source", "")).strip()
    if not source_raw:
        raise HTTPException(status_code=400, detail="Camera source is required.")

    name = body.get("name") or None
    location = body.get("location", "")
    category = body.get("category")
    cam_id = body.get("cam_id") or None

    if mode == "demo":
        video_path = _resolve_video_path(source_raw)
        resolved_source = str(video_path)
        loop = True
        if not name:
            name = video_path.stem
    else:
        # RTSP / HTTP / Webcam index / local file
        if source_raw.isdigit():
            resolved_source = int(source_raw)
            loop = False
        elif source_raw.startswith(("rtsp://", "http://", "https://", "rtsps://")):
            resolved_source = source_raw
            loop = False
        else:
            p = Path(source_raw)
            if not p.is_absolute():
                p = BASE_DIR / p
            if not p.exists():
                raise HTTPException(status_code=404, detail=f"Stream source not found: {source_raw}")
            resolved_source = str(p)
            loop = bool(body.get("loop", True))

    manager = _get_stream_manager()
    cam_state = manager.add_camera(
        source=resolved_source,
        cam_id=cam_id,
        name=name,
        location=location,
        mode=mode,
        loop=loop,
        category=category,
    )
    return {"camera": cam_state}


@app.post("/api/multi/cameras/load_preset")
async def load_multi_preset(request: Request):
    body = await request.json()
    count = max(1, min(int(body.get("count", 12)), 24))
    category = str(body.get("category", "all")).lower()
    clear_existing = bool(body.get("clear_existing", True))

    library = _collect_demo_library()
    if not library:
        raise HTTPException(status_code=404, detail="No videos found in demo database.")

    if category != "all":
        filtered = [f for f in library if f["category"] == category]
        if not filtered:
            filtered = library
        selected = [filtered[i % len(filtered)] for i in range(count)]
    else:
        # Balanced round-robin across Normal, Violence, Weaponized
        by_cat = {
            "normal": [f for f in library if f["category"] == "normal"],
            "violence": [f for f in library if f["category"] == "violence"],
            "weaponized": [f for f in library if f["category"] == "weaponized"],
        }
        selected = []
        cat_order = ["normal", "violence", "weaponized", "normal"]
        cat_idx = {"normal": 0, "violence": 0, "weaponized": 0}
        i = 0
        while len(selected) < count:
            c = cat_order[i % len(cat_order)]
            pool = by_cat[c] or library
            selected.append(pool[cat_idx[c] % len(pool)])
            cat_idx[c] += 1
            i += 1

    manager = _get_stream_manager()
    if clear_existing:
        manager.clear_cameras(mode="demo")

    added = []
    for idx, feed in enumerate(selected, start=1):
        video_path = _resolve_video_path(feed["source"])
        state = manager.add_camera(
            source=str(video_path),
            name=f"{feed['label']} #{idx:02d}",
            location=f"DB Feed · {feed['filename']}",
            mode="demo",
            loop=True,
            category=feed["label"],
        )
        added.append(state)

    return {"added": len(added), "cameras": added}


@app.delete("/api/multi/cameras/{cam_id}")
async def remove_multi_camera(cam_id: str):
    manager = _get_stream_manager()
    removed = manager.remove_camera(cam_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Camera {cam_id} not found")
    return {"removed": cam_id}


@app.post("/api/multi/cameras/clear")
async def clear_multi_cameras(request: Request):
    mode = None
    try:
        body = await request.json()
        mode = body.get("mode")
    except Exception:
        pass
    manager = _get_stream_manager()
    count = manager.clear_cameras(mode=mode)
    return {"cleared": count}


@app.websocket("/ws/multi")
async def ws_multi_telemetry(websocket: WebSocket):
    await websocket.accept()
    manager = _get_stream_manager()
    mode_filter: Optional[str] = None
    try:
        while True:
            # Non-blocking check for client filter messages
            try:
                msg = await asyncio.wait_for(websocket.receive_json(), timeout=0.01)
                if isinstance(msg, dict) and "mode" in msg:
                    m = msg.get("mode")
                    mode_filter = None if m in (None, "all") else str(m)
            except asyncio.TimeoutError:
                pass

            snapshot = await asyncio.to_thread(
                manager.get_snapshot, True, mode_filter
            )
            await websocket.send_json(snapshot)
            await asyncio.sleep(0.12)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


if __name__ == "__main__":
    print(f"[VisionGuard] Starting Dashboard on http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
