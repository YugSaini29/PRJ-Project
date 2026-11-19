import os
import cv2
from pathlib import Path
from collections import defaultdict
import json

def analyze_dataset_structure(base_path):
    print(f"\n==========================================")
    print(f"Analyzing: {base_path}")
    print(f"==========================================")
    
    base_dir = Path(base_path)
    if not base_dir.exists():
        print(f"Error: {base_path} does not exist.")
        return None

    stats = {}
    total_videos = 0

    for split in ["Train", "Test"]:
        split_dir = base_dir / split
        if not split_dir.exists():
            continue
        stats[split] = {}
        for category in ["Normal", "Violence", "Weaponized"]:
            cat_dir = split_dir / category
            if not cat_dir.exists():
                continue
            video_files = [f for f in cat_dir.iterdir() if f.suffix.lower() in ['.mp4', '.avi', '.mkv', '.mov']]
            stats[split][category] = len(video_files)
            total_videos += len(video_files)

    print(json.dumps(stats, indent=2))
    print(f"Total videos found: {total_videos}")
    return stats

def inspect_sample_videos(base_path, samples_per_class=2):
    base_dir = Path(base_path)
    print(f"\n--- Sampling Video Metadata from {base_dir.name} ---")
    
    samples_info = []
    for split in ["Train", "Test"]:
        for category in ["Normal", "Violence", "Weaponized"]:
            cat_dir = base_dir / split / category
            if not cat_dir.exists():
                continue
            video_files = [f for f in cat_dir.iterdir() if f.suffix.lower() in ['.mp4', '.avi', '.mkv', '.mov']]
            for video_path in video_files[:samples_per_class]:
                cap = cv2.VideoCapture(str(video_path))
                if not cap.isOpened():
                    print(f"Warning: Could not open {video_path}")
                    continue
                
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                duration = frame_count / fps if fps > 0 else 0
                cap.release()

                samples_info.append({
                    "split": split,
                    "category": category,
                    "filename": video_path.name,
                    "resolution": f"{width}x{height}",
                    "fps": round(fps, 2),
                    "frames": frame_count,
                    "duration_sec": round(duration, 2),
                    "size_kb": round(video_path.stat().st_size / 1024, 2)
                })

    print(f"{'Split':<6} | {'Category':<11} | {'Resolution':<10} | {'FPS':<6} | {'Frames':<7} | {'Duration (s)':<12} | {'Filename'}")
    print("-" * 80)
    for s in samples_info:
        print(f"{s['split']:<6} | {s['category']:<11} | {s['resolution']:<10} | {s['fps']:<6} | {s['frames']:<7} | {s['duration_sec']:<12} | {s['filename']}")

if __name__ == "__main__":
    p1 = r"c:\Users\yugsa\Desktop\School stuff\Sem 5\PRJ\data\SCVD\SCVD_converted"
    p2 = r"c:\Users\yugsa\Desktop\School stuff\Sem 5\PRJ\data\SCVD\SCVD_converted_sec_split"
    
    analyze_dataset_structure(p1)
    inspect_sample_videos(p1, samples_per_class=2)

    analyze_dataset_structure(p2)
    inspect_sample_videos(p2, samples_per_class=1)
