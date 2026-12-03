"""
VisionGuard E1 — Multi-CCTV Parallel Inference CLI Entry Point.
Reads a camera config YAML (configs/cameras.yaml), spawns one CameraWorker per
camera, starts a single shared InferenceServer, and prints live telemetry/alerts.
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.data.transforms import get_video_transforms
from src.models.temporal_classifier import SurveillanceActionClassifier
from src.stream import StreamConfig, StreamManager


def load_model(weights_path: Path, backbone: str, device: torch.device):
    model = SurveillanceActionClassifier(num_classes=3, backbone=backbone, pretrained=False)
    if weights_path.exists():
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[MultiDetect] Loaded checkpoint {weights_path} (acc={ckpt.get('accuracy', 0):.2%})")
    else:
        print(f"[MultiDetect] Warning: {weights_path} not found; using pretrained Kinetics backbone.")
        model = SurveillanceActionClassifier(num_classes=3, backbone=backbone, pretrained=True)
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description="VisionGuard Multi-CCTV Parallel Inference (E1)")
    parser.add_argument("--config", type=str, default="configs/cameras.yaml", help="Path to cameras YAML")
    parser.add_argument("--weights", type=str, default="checkpoints/best_model.pt", help="Model checkpoint")
    parser.add_argument("--backbone", type=str, default="r2plus1d_18", choices=["r2plus1d_18", "r3d_18"])
    parser.add_argument("--max-batch", type=int, default=8, help="Max GPU batch size for InferenceServer")
    parser.add_argument("--duration", type=float, default=0.0, help="Optional run duration in seconds (0=forever)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[MultiDetect] Device: {device}")

    model = load_model(BASE_DIR / args.weights, args.backbone, device)
    transform = get_video_transforms(is_train=False, image_size=(112, 112))

    cfg_path = BASE_DIR / args.config
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg_data = yaml.safe_load(f) or {}

    cameras = cfg_data.get("cameras", [])
    if not cameras:
        print(f"[MultiDetect] No cameras defined in {cfg_path}")
        return

    manager = StreamManager(
        model=model,
        device=device,
        transform=transform,
        max_batch=args.max_batch,
        config=StreamConfig(),
    )
    manager.start()

    for cam in cameras:
        src = cam["source"]
        if isinstance(src, str) and not src.startswith(("rtsp://", "http://", "https://")) and not src.isdigit():
            p = Path(src)
            if not p.is_absolute():
                src = str(BASE_DIR / p)
        manager.add_camera(
            cam_id=cam.get("id"),
            source=src,
            name=cam.get("name"),
            location=cam.get("location", ""),
            mode=cam.get("mode", "demo"),
            loop=bool(cam.get("loop", True)),
            category=cam.get("category"),
        )
        print(f"[MultiDetect] Started {cam.get('id')} -> {cam.get('source')}")

    start_t = time.time()
    try:
        while True:
            time.sleep(2.0)
            snap = manager.get_snapshot(include_frames=False)
            stats = snap["stats"]
            summary = " | ".join(
                f"{c['cam_id']}:{c['prediction']}({c['confidence']:.0%})"
                for c in snap["cameras"]
            )
            print(
                f"[Batch avg={stats['avg_batch_size']} lat={stats['avg_latency_ms']}ms "
                f"inf={stats['total_inferences']}] {summary}"
            )
            if args.duration > 0 and (time.time() - start_t) >= args.duration:
                break
    except KeyboardInterrupt:
        print("\n[MultiDetect] Stopping...")
    finally:
        manager.stop()


if __name__ == "__main__":
    main()
