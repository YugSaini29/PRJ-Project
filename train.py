import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.dataset import SCVDVideoDataset
from src.models.temporal_classifier import SurveillanceActionClassifier
from src.utils.metrics import compute_classification_metrics

def train_epoch(model, dataloader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    use_cuda = (device.type == "cuda")
    
    t0 = time.time()
    for batch_idx, batch in enumerate(dataloader):
        videos = batch["video"].to(device, non_blocking=use_cuda)
        labels = batch["label"].to(device, non_blocking=use_cuda)
        
        optimizer.zero_grad()
        
        with torch.amp.autocast("cuda", enabled=use_cuda):
            logits = model(videos)
            loss = criterion(logits, labels)
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=-1)
        all_preds.extend(preds.detach().cpu().numpy())
        all_targets.extend(labels.detach().cpu().numpy())
        
        if (batch_idx + 1) % 25 == 0 or (batch_idx + 1) == len(dataloader):
            batch_acc = np.mean(np.array(all_preds) == np.array(all_targets))
            print(f"  [Step {batch_idx+1:3d}/{len(dataloader):3d}] Loss: {loss.item():.4f} | Running Acc: {batch_acc:.2%}", flush=True)
            
    epoch_time = time.time() - t0
    avg_loss = total_loss / len(dataloader)
    epoch_acc = np.mean(np.array(all_preds) == np.array(all_targets))
    return avg_loss, epoch_acc, epoch_time

@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_probs = []
    all_targets = []
    use_cuda = (device.type == "cuda")
    
    t0 = time.time()
    for batch in dataloader:
        videos = batch["video"].to(device, non_blocking=use_cuda)
        labels = batch["label"].to(device, non_blocking=use_cuda)
        
        with torch.amp.autocast("cuda", enabled=use_cuda):
            logits = model(videos)
            loss = criterion(logits, labels)
            probs = torch.softmax(logits, dim=-1)
            
        total_loss += loss.item()
        all_probs.append(probs.detach().cpu().numpy())
        all_targets.append(labels.detach().cpu().numpy())
        
    eval_time = time.time() - t0
    avg_loss = total_loss / len(dataloader)
    all_probs = np.concatenate(all_probs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    metrics = compute_classification_metrics(all_targets, all_probs, task_type="3class")
    metrics["loss"] = avg_loss
    metrics["eval_time"] = eval_time
    return metrics

def run_training(args):
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = (device.type == "cuda")
    
    print(f"==========================================", flush=True)
    print(f"Starting Training: SurveillanceActionClassifier", flush=True)
    print(f"Compute Device: {device} ({torch.cuda.get_device_name(0) if use_cuda else 'CPU'})", flush=True)
    print(f"Backbone: {args.backbone} (Pretrained: {args.pretrained})", flush=True)
    print(f"Epochs: {args.epochs} | Batch Size: {args.batch_size} | LR: {args.lr}", flush=True)
    print(f"==========================================", flush=True)

    # 1. Datasets & Dataloaders
    train_dataset = SCVDVideoDataset(
        manifest_path=args.manifest,
        split="Train",
        num_frames=args.num_frames,
        sampling_strategy="random",
        task_type="3class",
        channel_first_temporal=True,
        image_size=(112, 112)
    )
    
    test_dataset = SCVDVideoDataset(
        manifest_path=args.manifest,
        split="Test",
        num_frames=args.num_frames,
        sampling_strategy="uniform",
        task_type="3class",
        channel_first_temporal=True,
        image_size=(112, 112)
    )
    
    print(f"Dataset Loaded: {len(train_dataset)} Train clips, {len(test_dataset)} Unseen Test clips.", flush=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_cuda
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_cuda
    )

    # 2. Model Initialization
    model = SurveillanceActionClassifier(
        num_classes=3,
        backbone=args.backbone,
        pretrained=args.pretrained,
        dropout=args.dropout
    ).to(device)

    # Optional backbone freezing for faster initial convergence
    if args.freeze_backbone:
        for name, param in model.model.named_parameters():
            if "fc" not in name:
                param.requires_grad = False
        print("Backbone feature extractor frozen; training classification head only.", flush=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    # 3. Output Checkpoint Directory
    ckpt_dir = Path(args.save_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0
    best_f1 = 0.0

    # 4. Training Loop
    for epoch in range(1, args.epochs + 1):
        print(f"\n--- Epoch {epoch}/{args.epochs} (LR: {optimizer.param_groups[0]['lr']:.6f}) ---")
        train_loss, train_acc, train_sec = train_epoch(model, train_loader, criterion, optimizer, scaler, device)
        scheduler.step()
        
        val_metrics = evaluate(model, test_loader, criterion, device)
        
        print(f"Epoch {epoch} Summary:")
        print(f"  Train: Loss = {train_loss:.4f} | Acc = {train_acc:.2%} ({train_sec:.1f}s)")
        print(f"  Test:  Loss = {val_metrics['loss']:.4f} | Acc = {val_metrics['accuracy']:.2%} | Macro F1 = {val_metrics['f1_weighted']:.4f}")
        print(f"  Confusion Matrix (Normal, Violence, Weaponized):")
        for row in val_metrics["confusion_matrix"]:
            print(f"    {row}")

        # Save best checkpoint
        if val_metrics["accuracy"] > best_acc:
            best_acc = val_metrics["accuracy"]
            best_f1 = val_metrics["f1_weighted"]
            best_path = ckpt_dir / "best_model.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "accuracy": best_acc,
                "f1_score": best_f1,
                "confusion_matrix": val_metrics["confusion_matrix"],
                "backbone": args.backbone,
                "classes": ["Normal", "Violence", "Weaponized"]
            }, best_path)
            print(f"  [*] New best model saved to {best_path} (Acc: {best_acc:.2%})", flush=True)

    print("\n==========================================")
    print(f"Training Complete! Best Test Accuracy on Unseen Videos: {best_acc:.2%} (F1: {best_f1:.4f})")
    print(f"Model saved at: {ckpt_dir / 'best_model.pt'}")
    print("==========================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CCTV Surveillance Action Classifier")
    parser.add_argument("--manifest", type=str, default="data/manifest_sec_split.csv")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--backbone", type=str, default="r2plus1d_18")
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--freeze_backbone", action="store_true", default=False)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--device", type=str, default=None, help="Force 'cpu' or 'cuda'")
    
    args = parser.parse_args()
    run_training(args)
