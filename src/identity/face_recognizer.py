"""
VisionGuard — Face Recognizer
Uses InsightFace (buffalo_sc) for face detection + embedding,
and FAISS IndexFlatIP with L2-normalised vectors for cosine-similarity search.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Lazy imports so server doesn't crash if packages are absent
# ---------------------------------------------------------------------------
try:
    import faiss
    _FAISS_OK = True
except ImportError:
    _FAISS_OK = False

try:
    from insightface.app import FaceAnalysis
    _INSIGHTFACE_OK = True
except ImportError:
    _INSIGHTFACE_OK = False


class FaceRecognizer:
    """
    Detects faces in a BGR frame and matches them against a prebuilt FAISS index.

    Parameters
    ----------
    index_path : str | Path
        Path to the FAISS index file (demo_index.faiss).
    meta_path : str | Path
        Path to the JSON metadata file (demo_meta.json).
    threshold : float
        Cosine-similarity threshold for a positive match (0–1).
        Default 0.45 — tune higher for fewer false positives.
    """

    def __init__(
        self,
        index_path: str | Path,
        meta_path: str | Path,
        threshold: float = 0.45,
    ) -> None:
        if not _FAISS_OK:
            raise ImportError(
                "faiss-cpu is not installed. Run: pip install faiss-cpu"
            )
        if not _INSIGHTFACE_OK:
            raise ImportError(
                "insightface is not installed. Run: pip install insightface onnxruntime"
            )

        self.threshold = threshold
        self.index_path = Path(index_path)
        self.meta_path = Path(meta_path)

        # --- Load FAISS index ------------------------------------------------
        self.index = faiss.read_index(str(self.index_path))

        # --- Load metadata ---------------------------------------------------
        with open(self.meta_path, "r", encoding="utf-8") as fh:
            self.metadata: dict[str, dict] = json.load(fh)

        # --- InsightFace model (CPU) -----------------------------------------
        self._fa = FaceAnalysis(
            name="buffalo_sc",
            providers=["CPUExecutionProvider"],
        )
        self._fa.prepare(ctx_id=-1, det_size=(640, 640))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def identify_faces_in_frame(self, frame_bgr: np.ndarray) -> list[dict]:
        """
        Detect all faces in *frame_bgr* and attempt to match each one against
        the face database.

        Returns
        -------
        list of dicts with keys:
            bbox        – [x1, y1, x2, y2] ints
            name        – matched name or "Unknown"
            student_id  – matched ID or ""
            confidence  – cosine similarity (0–1) or 0.0 if no DB hit
            matched     – True / False
        """
        faces = self._fa.get(frame_bgr)
        results = []

        for face in faces:
            # Quality filter
            if face.det_score < 0.5:
                continue
            x1, y1, x2, y2 = (int(v) for v in face.bbox)
            if (x2 - x1) < 30 or (y2 - y1) < 30:
                continue

            embedding: np.ndarray = face.embedding.astype(np.float32).reshape(1, -1)
            faiss.normalize_L2(embedding)

            scores, indices = self.index.search(embedding, 1)
            top_score = float(scores[0][0])
            top_idx = int(indices[0][0])

            if top_score >= self.threshold and top_idx >= 0:
                meta = self.metadata.get(str(top_idx), {})
                results.append(
                    {
                        "bbox": [x1, y1, x2, y2],
                        "name": meta.get("name", "Unknown"),
                        "student_id": meta.get("id", ""),
                        "confidence": round(top_score, 4),
                        "matched": True,
                    }
                )
            else:
                results.append(
                    {
                        "bbox": [x1, y1, x2, y2],
                        "name": "Unknown",
                        "student_id": "",
                        "confidence": round(max(top_score, 0.0), 4),
                        "matched": False,
                    }
                )

        return results
