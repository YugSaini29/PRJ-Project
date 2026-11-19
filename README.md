# VisionGuard — CCTV Fight & Altercation Detection Prototype

An AI-powered spatiotemporal event detection pipeline built for real-time surveillance cameras. This prototype focuses on detecting **physical altercations, fighting, and weaponized violence** using spatiotemporal deep learning (`R(2+1)D-18` pretrained on Kinetics-400) trained on the **SCVD (Surveillance Camera Violence Detection)** dataset.

---

## 1. System Pipeline

```text
[CCTV Video / Camera Feed]
          │
          ▼
[Sliding Window Ingestion (1 sec ~ 30 frames)]
          │
          ▼
[Temporal Preprocessor (16 sampled frames, 112x112, Kinetics Norm)]
          │
          ▼
[Spatiotemporal AI Classifier: R(2+1)D-18]
          │
          ▼
[Predicted Probabilities: Normal · Violence · Weaponized]
          │
          ▼
[Temporal Smoothing & Rolling Consensus (Debounce Filter)]
          │
          ▼
[Real-Time Overlay UI & Altercation Alert Trigger]
```

---

## 2. Dataset & Split Verification (No Data Leakage)

We verified the dataset structure across both formats in `data/SCVD/`:
- **1-Second Split (`SCVD_converted_sec_split`)**:
  - `Train`: 872 Normal, 970 Violence, 832 Weaponized (**2,674 clips**)
  - `Test`: 169 Normal, 118 Violence, 190 Weaponized (**477 clips**)
- **Data Leakage Check**:
  - `Train` segments originated strictly from source `Train` videos.
  - `Test` segments originated strictly from source `Test` videos.
  - **Zero cross-split leakage**: No frames or video segments from the training split exist in the test split. Evaluation on the test split represents true unseen surveillance footage.

Pre-indexed metadata manifests are located at:
- `data/manifest_sec_split.csv`
- `data/manifest_full_videos.csv`

---

## 3. Project Structure

```text
PRJ/
├── data/
│   ├── SCVD/                     # SCVD dataset
│   ├── manifest_sec_split.csv    # Precomputed training index
│   └── manifest_full_videos.csv  # Precomputed full clip index
├── src/
│   ├── data/
│   │   ├── dataset.py            # PyTorch SCVDVideoDataset
│   │   └── transforms.py         # Spatiotemporal augmentations (transforms.v2)
│   ├── models/
│   │   └── temporal_classifier.py# SurveillanceActionClassifier (R(2+1)D-18 / R3D-18)
│   └── utils/
│       └── metrics.py            # Evaluation metrics (Accuracy, F1, FPR, FNR)
├── notebooks/
│   └── train_on_kaggle.ipynb     # Ready-to-run Kaggle training notebook
├── scripts/
│   ├── explore_dataset.py        # Dataset distribution analyzer
│   ├── create_dataset_manifests.py
│   └── verify_splits_leakage.py  # Split audit script
├── train.py                      # Model training & validation script
├── detect.py                     # Video stream detection & visualization
└── README.md
```

---

## 4. Option A: Training on Kaggle (Free GPU T4)

If your laptop is unplugged or you want fast, free GPU training:
1. Open [Kaggle](https://www.kaggle.com) and create a **New Notebook**.
2. Under **Notebook Options** (right sidebar):
   - Set **Accelerator** to **GPU T4 x2** (or GPU T4).
   - Turn **Internet** to **On**.
3. Upload `notebooks/train_on_kaggle.ipynb` (or copy the cells).
4. Upload `data.zip` as a dataset or drag-and-drop into Kaggle.
5. Run the cells:
   - It will train `SurveillanceActionClassifier` for 5 epochs (~5–8 minutes).
   - It will save `checkpoints/best_model.pt`.
   - Download `best_model.pt` directly to your local computer.

---

## 5. Option B: Training Locally on Laptop (When Plugged In)

Whenever your laptop is plugged in with the NVIDIA RTX 5050 active:

```bash
# Train for 5 epochs with batch size 16
python train.py --epochs 5 --batch_size 16 --lr 3e-4 --save_dir checkpoints
```

### Key Training Options:
- `--epochs`: Number of epochs (default: `5`).
- `--batch_size`: Batch size (default: `16`).
- `--lr`: Learning rate (default: `3e-4`).
- `--backbone`: `r2plus1d_18` (default) or `r3d_18`.
- `--freeze_backbone`: Set this flag to train only the classification head first.
- `--device`: Force compute device: `cuda` or `cpu`.

---

## 6. Running Inference on Unseen Test Videos

Once you have `checkpoints/best_model.pt` (trained either locally or downloaded from Kaggle):

### 1. Test on an Unseen Test Video:
```bash
python detect.py \
  --source data/SCVD/SCVD_converted/Test/Violence/t_v001_converted.avi \
  --weights checkpoints/best_model.pt \
  --output output_violence_result.mp4
```

### 2. Test on a Normal Video:
```bash
python detect.py \
  --source data/SCVD/SCVD_converted/Test/Normal/t_n001_converted.avi \
  --weights checkpoints/best_model.pt \
  --output output_normal_result.mp4
```

### 3. Test on Live Webcam:
```bash
python detect.py --source 0 --show
```

### Detection Output Features:
- **Real-Time Header Banner**: Shows current event state (`NORMAL`, `VIOLENCE`, `WEAPONIZED`) and confidence percentage.
- **Probability Bars**: Displays live softmax distribution across all 3 classes.
- **Temporal Debounce Smoothing**: Prevents single-frame false-alarm flicker by averaging consecutive sliding windows.
- **Visual Alert**: Highlights red warning border and trigger text whenever violence confidence exceeds the `--alert_threshold` (default `0.6`).
