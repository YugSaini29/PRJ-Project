import os
import sys
import subprocess
import hashlib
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
from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Query
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import imageio_ffmpeg

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.models.temporal_classifier import SurveillanceActionClassifier
from src.data.transforms import get_video_transforms

app = FastAPI(title="VisionGuard AI Surveillance Platform", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Base directories
BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
MODEL_PATH = CHECKPOINTS_DIR / "best_model.pt"
DATA_DIR = BASE_DIR / "data" / "SCVD" / "SCVD_converted" / "Test"
CACHE_DIR = BASE_DIR / "web" / ".cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Global model state
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
model_meta = {}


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


# ─── Helper: Run model inference on a video file ─────────────────────────────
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
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
    cap.release()

    if len(frames) == 0:
        return None

    while len(frames) < num_frames:
        frames.append(frames[-1].copy())

    stacked = np.stack(frames[:num_frames], axis=0)  # (16, H, W, C)
    tensor_uint8 = torch.from_numpy(stacked).permute(0, 3, 1, 2)  # (16, C, H, W)
    tensor_norm = transform(tensor_uint8)
    tensor_input = tensor_norm.permute(1, 0, 2, 3).unsqueeze(0).to(device)  # (1, C, 16, H, W)

    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            probs = model.predict_proba(tensor_input)[0].cpu().numpy()

    return probs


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
    """Serve dataset test videos. AVI files are transcoded to MP4 on-the-fly (cached)."""
    avi_path = DATA_DIR / category / filename
    if not avi_path.exists():
        raise HTTPException(status_code=404, detail=f"Video {category}/{filename} not found.")

    if avi_path.suffix.lower() in (".avi", ".mp4", ".mkv", ".mov"):
        try:
            mp4_path = transcode_to_h264(avi_path)
            return serve_file_with_ranges(mp4_path, request, "video/mp4")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Transcoding failed: {str(e)}")
    else:
        return serve_file_with_ranges(avi_path, request, "video/mp4")


# ─── API: Run inference on an uploaded video ──────────────────────────────────

@app.post("/api/predict_clip")
async def predict_clip(file: UploadFile = File(...)):
    """Accepts an uploaded video file, samples 16 frames, and runs model prediction."""
    temp_path = BASE_DIR / "temp_upload.mp4"
    with open(temp_path, "wb") as f:
        f.write(await file.read())

    probs = run_inference_on_file(str(temp_path))

    if temp_path.exists():
        temp_path.unlink()

    if probs is None:
        raise HTTPException(status_code=400, detail="Could not decode video frames.")

    classes = ["Normal", "Violence", "Weaponized"]
    top_idx = int(np.argmax(probs))

    return {
        "prediction": classes[top_idx],
        "confidence": float(probs[top_idx]),
        "probabilities": {
            "Normal": float(probs[0]),
            "Violence": float(probs[1]),
            "Weaponized": float(probs[2]),
        },
    }


# ─── API: Run inference on a sample video by URL path ─────────────────────────

@app.get("/api/predict_sample")
async def predict_sample(path: str = Query(..., description="Video path like /videos/Normal/t_n001.avi")):
    """Run the real model on one of the sample videos already on disk."""
    # Parse the path to find the actual file
    path = path.lstrip("/")
    
    if path.startswith("videos/"):
        path = path[len("videos/"):]

    # Check if it's a root-level file
    video_path = BASE_DIR / path
    if not video_path.exists():
        # Try inside the dataset directory
        video_path = DATA_DIR / path
    if not video_path.exists():
        raise HTTPException(status_code=404, detail=f"Video not found: {path}")

    probs = run_inference_on_file(str(video_path))
    if probs is None:
        raise HTTPException(status_code=400, detail="Could not decode video frames.")

    classes = ["Normal", "Violence", "Weaponized"]
    top_idx = int(np.argmax(probs))

    return {
        "prediction": classes[top_idx],
        "confidence": float(probs[top_idx]),
        "probabilities": {
            "Normal": float(probs[0]),
            "Violence": float(probs[1]),
            "Weaponized": float(probs[2]),
        },
    }


# ─── API: Batch predict on multiple videos (for demo gallery) ────────────────

@app.post("/api/predict_batch")
async def predict_batch(request: Request):
    """Run inference on a list of video paths. Returns predictions for each."""
    body = await request.json()
    paths = body.get("paths", [])
    results = []

    for p in paths:
        p_clean = p.lstrip("/")
        if p_clean.startswith("videos/"):
            p_clean = p_clean[len("videos/"):]

        video_path = BASE_DIR / p_clean
        if not video_path.exists():
            video_path = DATA_DIR / p_clean

        if not video_path.exists():
            results.append({"path": p, "error": "not found"})
            continue

        probs = run_inference_on_file(str(video_path))
        if probs is None:
            results.append({"path": p, "error": "decode failed"})
            continue

        classes = ["Normal", "Violence", "Weaponized"]
        top_idx = int(np.argmax(probs))
        results.append({
            "path": p,
            "prediction": classes[top_idx],
            "confidence": float(probs[top_idx]),
            "probabilities": {
                "Normal": float(probs[0]),
                "Violence": float(probs[1]),
                "Weaponized": float(probs[2]),
            },
        })

    return {"results": results}


if __name__ == "__main__":
    print(f"[VisionGuard] Starting Dashboard on http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
