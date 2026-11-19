import os
import cv2
import pandas as pd
from pathlib import Path
from tqdm import tqdm

def generate_manifest(root_dir, output_csv_path):
    root_path = Path(root_dir)
    records = []
    
    categories = {"Normal": 0, "Violence": 1, "Weaponized": 2}
    
    video_extensions = {".avi", ".mp4", ".mkv", ".mov"}
    
    print(f"Scanning {root_path}...")
    
    for split in ["Train", "Test"]:
        split_dir = root_path / split
        if not split_dir.exists():
            continue
            
        for category, label_id in categories.items():
            cat_dir = split_dir / category
            if not cat_dir.exists():
                continue
                
            video_files = [f for f in cat_dir.iterdir() if f.suffix.lower() in video_extensions]
            print(f"Processing {split}/{category}: {len(video_files)} files...")
            
            for v_path in video_files:
                cap = cv2.VideoCapture(str(v_path))
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                duration = frame_count / fps if fps > 0 else 0
                cap.release()
                
                # Binary label: 0 for Normal, 1 for Violence or Weaponized
                binary_label = 0 if category == "Normal" else 1
                
                records.append({
                    "video_path": str(v_path.resolve()),
                    "relative_path": str(v_path.relative_to(root_path)),
                    "filename": v_path.name,
                    "split": split,
                    "category": category,
                    "label_3class": label_id,
                    "label_binary": binary_label,
                    "frame_count": frame_count,
                    "fps": round(fps, 2),
                    "width": width,
                    "height": height,
                    "duration_sec": round(duration, 3)
                })
                
    df = pd.DataFrame(records)
    output_path = Path(output_csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Manifest saved to {output_path} with {len(df)} records.")
    return df

if __name__ == "__main__":
    # 1. 1-second segment split dataset
    manifest_sec_split = Path("data/manifest_sec_split.csv")
    generate_manifest(
        root_dir="data/SCVD/SCVD_converted_sec_split",
        output_csv_path=manifest_sec_split
    )
    
    # 2. Full clip dataset
    manifest_full = Path("data/manifest_full_videos.csv")
    generate_manifest(
        root_dir="data/SCVD/SCVD_converted",
        output_csv_path=manifest_full
    )
