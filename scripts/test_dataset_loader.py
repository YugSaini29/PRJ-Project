import time
import torch
from torch.utils.data import DataLoader
from pathlib import Path
import sys

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import SCVDVideoDataset

def test_loader(manifest_path, name, channel_first_temporal=True):
    print(f"\n==========================================")
    print(f"Testing DataLoader on: {name}")
    print(f"Manifest: {manifest_path}")
    print(f"Channel first temporal (C, T, H, W): {channel_first_temporal}")
    print(f"==========================================")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Target compute device: {device}")
    
    # Train dataset with random temporal jitter
    train_dataset = SCVDVideoDataset(
        manifest_path=manifest_path,
        split="Train",
        num_frames=16,
        sampling_strategy="random",
        task_type="binary",
        channel_first_temporal=channel_first_temporal,
        image_size=(224, 224)
    )
    
    test_dataset = SCVDVideoDataset(
        manifest_path=manifest_path,
        split="Test",
        num_frames=16,
        sampling_strategy="uniform",
        task_type="binary",
        channel_first_temporal=channel_first_temporal,
        image_size=(224, 224)
    )
    
    print(f"Train samples count: {len(train_dataset)}")
    print(f"Test samples count:  {len(test_dataset)}")
    
    batch_size = 8
    # On Windows, num_workers=2 or 0 (0 is safest for debugging OpenCV contexts)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )
    
    print(f"\nFetching first batch (batch_size={batch_size})...")
    t0 = time.time()
    for batch_idx, batch in enumerate(train_loader):
        videos = batch["video"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        elapsed = time.time() - t0
        
        print(f"Batch {batch_idx + 1} loaded in {elapsed:.3f}s:")
        print(f"  - Video tensor shape: {videos.shape} (dtype: {videos.dtype}, device: {videos.device})")
        print(f"  - Labels: {labels.tolist()}")
        print(f"  - Sample categories: {batch['category'][:4]}")
        print(f"  - Tensor value range: [{videos.min().item():.2f}, {videos.max().item():.2f}]")
        
        # Test 3 batches for speed
        if batch_idx >= 2:
            break
        t0 = time.time()
        
    print("\n DataLoader test PASSED successfully!")

if __name__ == "__main__":
    # Test on 1-second segment split (3D CNN tensor layout: (B, C, T, H, W))
    test_loader(
        manifest_path="data/manifest_sec_split.csv",
        name="SCVD 1-Second Segments (3D Layout)",
        channel_first_temporal=True
    )
    
    # Test on full video clips (2D+Temporal layout: (B, T, C, H, W))
    test_loader(
        manifest_path="data/manifest_full_videos.csv",
        name="SCVD Full Videos (2D+Temporal Layout)",
        channel_first_temporal=False
    )
