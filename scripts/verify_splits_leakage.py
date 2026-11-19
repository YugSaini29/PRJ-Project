import pandas as pd
from pathlib import Path
import re

def verify_splits():
    df_full = pd.read_csv("data/manifest_full_videos.csv")
    df_sec = pd.read_csv("data/manifest_sec_split.csv")
    
    print("=" * 60)
    print("1. FULL VIDEOS DATASET (SCVD_converted)")
    print("=" * 60)
    for split in ["Train", "Test"]:
        for cat in ["Normal", "Violence", "Weaponized"]:
            sub = df_full[(df_full["split"] == split) & (df_full["category"] == cat)]
            sample_names = sub["filename"].head(4).tolist()
            print(f"[{split}] [{cat}] (Count: {len(sub)}): Samples -> {sample_names}")

    # Check for direct filename overlap between Train and Test in full videos
    train_full_names = set(df_full[df_full["split"] == "Train"]["filename"])
    test_full_names = set(df_full[df_full["split"] == "Test"]["filename"])
    overlap_full = train_full_names.intersection(test_full_names)
    print(f"\nDirect full video filename overlap between Train and Test: {len(overlap_full)}")

    print("\n" + "=" * 60)
    print("2. 1-SECOND SPLIT DATASET (SCVD_converted_sec_split)")
    print("=" * 60)
    for split in ["Train", "Test"]:
        for cat in ["Normal", "Violence", "Weaponized"]:
            sub = df_sec[(df_sec["split"] == split) & (df_sec["category"] == cat)]
            sample_names = sub["filename"].head(4).tolist()
            print(f"[{split}] [{cat}] (Count: {len(sub)}): Samples -> {sample_names}")

    # Notice naming convention:
    # Train: Normal001.avi, Normal002.avi ... Violence001.avi ...
    # Test: Normal-Test001.avi ... Violence-Test001.avi ...
    
    # Let's inspect data.zip or original files to trace how sec_split was created
    # Check if there is any other mapping file or if sec_split videos correspond to full videos.
    print("\n" + "=" * 60)
    print("3. CHECKING CORRESPONDENCE BETWEEN FULL VIDEOS AND SEC SPLITS")
    print("=" * 60)
    # Total frames in full Train Normal videos vs sum of frames in Train Normal sec_split
    for split in ["Train", "Test"]:
        for cat in ["Normal", "Violence", "Weaponized"]:
            full_sub = df_full[(df_full["split"] == split) & (df_full["category"] == cat)]
            sec_sub = df_sec[(df_sec["split"] == split) & (df_sec["category"] == cat)]
            
            full_dur = full_sub["duration_sec"].sum()
            sec_dur = sec_sub["duration_sec"].sum() # each is 1.0s, so sum = count
            
            print(f"[{split}] [{cat}]: Full Videos duration sum = {full_dur:.1f}s ({len(full_sub)} vids) | Sec Split duration sum = {sec_dur:.1f}s ({len(sec_sub)} vids)")

if __name__ == "__main__":
    verify_splits()
