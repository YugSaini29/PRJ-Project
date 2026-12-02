"""
tools/build_face_db.py — VisionGuard Demo Face Database Builder
==============================================================
Scans all AVI videos in data/SCVD/SCVD_converted/Test/ (Normal, Violence, Weaponized),
samples 5 evenly-spaced frames per video, detects faces with InsightFace (buffalo_sc),
quality-filters, extracts 512-d embeddings, and stores:

  data/face_db/demo_index.faiss  — FAISS IndexFlatIP (cosine via L2 normalisation)
  data/face_db/demo_meta.json    — {"0": {"name": ..., "id": ..., "source_video": ..., "frame": ...}, ...}

NOTE: First run downloads buffalo_sc (~300 MB) automatically to ~/.insightface/models/.
      Requires: pip install insightface faiss-cpu onnxruntime opencv-python numpy

Usage (from project root):
    python tools/build_face_db.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure project root on path
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Dependency check
# ---------------------------------------------------------------------------
try:
    import cv2
    import numpy as np
    import faiss
    from insightface.app import FaceAnalysis
except ImportError as e:
    print(f"[ERROR] Missing dependency: {e}")
    print("Install with: pip install insightface faiss-cpu onnxruntime opencv-python numpy")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_DIR = ROOT / "data" / "SCVD" / "SCVD_converted" / "Test"
OUT_DIR  = ROOT / "data" / "face_db"
FAISS_PATH = OUT_DIR / "demo_index.faiss"
META_PATH  = OUT_DIR / "demo_meta.json"

FRAMES_PER_VIDEO = 5
MIN_DET_SCORE    = 0.5
MIN_FACE_DIM     = 30  # px — both width and height must exceed this

# ---------------------------------------------------------------------------
# Fake realistic names for demo data (25 names, cycling)
# ---------------------------------------------------------------------------
FAKE_NAMES = [
    "Alex Carter",    "Jamie Rivera",   "Morgan Lee",    "Taylor Brooks",
    "Jordan Kim",     "Casey Nguyen",   "Riley Patel",   "Drew Hassan",
    "Quinn Okafor",   "Avery Chen",     "Blake Mendez",  "Skylar Russo",
    "Reese Tanaka",   "Finley Walsh",   "Logan Singh",   "Sage Moreau",
    "Cameron Flores", "Robin Osei",     "Peyton Cruz",   "Kendall Yıldız",
    "Ashton Müller",  "Harper Diallo",  "Dakota Ferreira","Emery Nakamura",
    "Rowan Achebe",
]

# Matching fake IDs
FAKE_IDS = [f"STU-{i+1:03d}" for i in range(len(FAKE_NAMES))]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sample_frames(video_path: Path, n: int = 5) -> list[np.ndarray]:
    """Return n evenly-spaced BGR frames from a video."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = 30  # fallback estimate

    indices = np.linspace(0, max(total - 1, 0), n, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
    cap.release()
    return frames


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[build_face_db] Initialising InsightFace (buffalo_sc) on CPU …")
    print("               First run will download ~300 MB to ~/.insightface/models/")
    fa = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
    fa.prepare(ctx_id=-1, det_size=(640, 640))
    print("[build_face_db] InsightFace ready.\n")

    # Collect all AVI files
    categories = ["Normal", "Violence", "Weaponized"]
    all_videos: list[Path] = []
    for cat in categories:
        cat_dir = DATA_DIR / cat
        if cat_dir.exists():
            all_videos.extend(sorted(cat_dir.glob("*.avi")))

    print(f"[build_face_db] Found {len(all_videos)} video(s) across {len(categories)} categories.")

    embeddings_list: list[np.ndarray] = []
    metadata: dict[str, dict] = {}
    entry_idx = 0
    name_counter = 0

    total_videos  = len(all_videos)
    skipped_frames = 0
    total_faces    = 0

    for v_idx, video_path in enumerate(all_videos):
        print(f"  [{v_idx+1:3d}/{total_videos}] {video_path.relative_to(ROOT)} …", end=" ", flush=True)
        frames = sample_frames(video_path, FRAMES_PER_VIDEO)

        faces_this_video = 0
        for f_idx, frame in enumerate(frames):
            detected = fa.get(frame)
            for face in detected:
                # Quality filter
                if face.det_score < MIN_DET_SCORE:
                    skipped_frames += 1
                    continue
                x1, y1, x2, y2 = face.bbox.astype(int)
                if (x2 - x1) < MIN_FACE_DIM or (y2 - y1) < MIN_FACE_DIM:
                    skipped_frames += 1
                    continue

                emb: np.ndarray = face.embedding.astype(np.float32)
                embeddings_list.append(emb)

                name  = FAKE_NAMES[name_counter % len(FAKE_NAMES)]
                fid   = FAKE_IDS[name_counter % len(FAKE_IDS)]
                name_counter += 1

                metadata[str(entry_idx)] = {
                    "name":         name,
                    "id":           fid,
                    "source_video": video_path.name,
                    "frame":        f_idx,
                }
                entry_idx    += 1
                faces_this_video += 1
                total_faces  += 1

        print(f"{faces_this_video} face(s)")

    # ---------------------------------------------------------------------------
    # Build FAISS index
    # ---------------------------------------------------------------------------
    if len(embeddings_list) == 0:
        print("\n[build_face_db] WARNING: No faces detected! Check video quality or InsightFace setup.")
        return

    dim = embeddings_list[0].shape[0]
    matrix = np.stack(embeddings_list, axis=0).astype(np.float32)
    faiss.normalize_L2(matrix)  # cosine similarity via inner product

    index = faiss.IndexFlatIP(dim)
    index.add(matrix)

    faiss.write_index(index, str(FAISS_PATH))
    with open(META_PATH, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(f"[build_face_db] ✓ Done!")
    print(f"  Videos processed : {total_videos}")
    print(f"  Faces stored     : {total_faces}")
    print(f"  Faces skipped    : {skipped_frames} (low quality / small)")
    print(f"  Embedding dim    : {dim}")
    print(f"  FAISS index      : {FAISS_PATH}")
    print(f"  Metadata JSON    : {META_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
