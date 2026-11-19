import os
import sys
import time
import argparse
from pathlib import Path
from collections import deque
import cv2
import numpy as np
import torch

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.models.temporal_classifier import SurveillanceActionClassifier
from src.data.transforms import get_video_transforms

CLASSES = ["Normal", "Violence", "Weaponized"]
COLORS = {
    "Normal": (0, 200, 0),       # Green
    "Violence": (0, 69, 255),     # Orange-Red
    "Weaponized": (0, 0, 255)     # Deep Red
}

def run_detection(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint: {args.weights} on {device}...")

    # Load model
    model = SurveillanceActionClassifier(num_classes=3, backbone=args.backbone, pretrained=False)
    if os.path.exists(args.weights):
        ckpt = torch.load(args.weights, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded weights with Best Test Accuracy: {ckpt.get('accuracy', 0.0):.2%}")
    else:
        print(f"Warning: Checkpoint {args.weights} not found. Running with pretrained Kinetics weights.")
        model = SurveillanceActionClassifier(num_classes=3, backbone=args.backbone, pretrained=True)
        
    model.to(device).eval()
    
    transform = get_video_transforms(is_train=False, image_size=(112, 112))

    # Open video source
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Unable to open video source: {args.source}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 25.0

    print(f"Video stream: {width}x{height} @ {fps:.1f} FPS")

    # Output writer setup
    out_writer = None
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        print(f"Saving output visualization to: {output_path}")

    # Sliding window buffer of raw RGB frames
    window_buffer = deque(maxlen=args.window_size)
    pred_history = deque(maxlen=args.smooth_windows)
    
    curr_label = "Normal"
    curr_conf = 1.0
    curr_probs = [1.0, 0.0, 0.0]
    frame_idx = 0
    stride = args.stride

    t_start = time.time()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_idx += 1
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        window_buffer.append(frame_rgb)

        # Run inference periodically when buffer is full
        if len(window_buffer) == args.window_size and (frame_idx % stride == 0):
            # Sample exactly num_frames from the window buffer
            indices = np.linspace(0, len(window_buffer) - 1, args.num_frames, dtype=int)
            sampled_frames = [window_buffer[i] for i in indices]
            
            # Stack into (T, H, W, C) -> torch tensor -> (T, C, H, W)
            stacked = np.stack(sampled_frames, axis=0)
            tensor_uint8 = torch.from_numpy(stacked).permute(0, 3, 1, 2)
            
            # Apply transform -> (T, C, H, W), float32
            tensor_norm = transform(tensor_uint8)
            # Permute to (C, T, H, W) for 3D CNN
            tensor_input = tensor_norm.permute(1, 0, 2, 3).unsqueeze(0).to(device)

            with torch.no_grad():
                with torch.amp.autocast("cuda"):
                    probs = model.predict_proba(tensor_input)[0].cpu().numpy()

            pred_history.append(probs)
            # Temporal smoothing (average probabilities over recent sliding windows)
            smoothed_probs = np.mean(pred_history, axis=0)
            curr_probs = smoothed_probs
            top_class_id = int(np.argmax(smoothed_probs))
            curr_label = CLASSES[top_class_id]
            curr_conf = smoothed_probs[top_class_id]

        # Draw UI overlay
        color = COLORS.get(curr_label, (255, 255, 255))
        
        # Header banner
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 85), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Status text
        status_text = f"EVENT: {curr_label.upper()} ({curr_conf:.1%})"
        cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2, cv2.LINE_AA)
        
        # Probability bars info
        prob_str = f"Normal: {curr_probs[0]:.1%} | Violence: {curr_probs[1]:.1%} | Weaponized: {curr_probs[2]:.1%}"
        cv2.putText(frame, prob_str, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
        
        # Alert border if violent/weaponized
        if curr_label in ["Violence", "Weaponized"] and curr_conf >= args.alert_threshold:
            cv2.rectangle(frame, (0, 0), (width - 1, height - 1), color, 6)
            cv2.putText(frame, "!! ALTERCATION ALERT !!", (width - 320, 40), cv2.FONT_HERSHEY_DUPLEX, 0.7, color, 2, cv2.LINE_AA)

        if out_writer is not None:
            out_writer.write(frame)

        if args.show:
            cv2.imshow("VisionGuard - Real-time Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if out_writer is not None:
        out_writer.release()
    cv2.destroyAllWindows()
    
    total_time = time.time() - t_start
    print(f"\nProcessing finished! Processed {frame_idx} frames in {total_time:.2f}s ({frame_idx/total_time:.1f} FPS).")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CCTV Fight & Altercation Detection on Video")
    parser.add_argument("--source", type=str, required=True, help="Path to video file or webcam index")
    parser.add_argument("--weights", type=str, default="checkpoints/best_model.pt", help="Path to model weights")
    parser.add_argument("--backbone", type=str, default="r2plus1d_18")
    parser.add_argument("--window_size", type=int, default=30, help="Sliding window size in frames (~1 sec)")
    parser.add_argument("--num_frames", type=int, default=16, help="Frames sampled per inference window")
    parser.add_argument("--stride", type=int, default=5, help="Inference stride in frames")
    parser.add_argument("--smooth_windows", type=int, default=3, help="Rolling average window count")
    parser.add_argument("--alert_threshold", type=float, default=0.6, help="Alert confidence threshold")
    parser.add_argument("--output", type=str, default=None, help="Path to save annotated video")
    parser.add_argument("--show", action="store_true", default=False, help="Display live video window")
    
    args = parser.parse_args()
    run_detection(args)
