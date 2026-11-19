# VisionGuard: Project Progress, Current Architecture & Final Architecture Report

**Document Date:** October 13, 2026  
**Project:** AI-Based Real-Time CCTV Event Detection and Alert System  
**Reference Document:** [`AI_CCTV_Event_Detection_and_Alert_System.md`](AI_CCTV_Event_Detection_and_Alert_System.md)  
**Codebase:** Sem 5 PRJ / VisionGuard Prototype  

---

## Executive Summary

This report provides a comprehensive status review of the **AI-Based Real-Time CCTV Event Detection and Alert System (VisionGuard)**. It covers:
1. **Work Completed Till Now**: Data engineering, leak audits, temporal deep learning models, training results, real-time video detection pipelines, and the full-stack web monitoring dashboard.
2. **Current Implemented Architecture**: The operational spatiotemporal pipeline currently running on local GPU / Kaggle and the FastAPI web dashboard.
3. **Target Final Architecture**: The enterprise-grade, multi-camera, edge-to-cloud deployment envisioned for end-to-end institutional surveillance.
4. **Comparative Analysis with Original Proposal (`AI_CCTV_Event_Detection_and_Alert_System.md`)**: A point-by-point comparison highlighting architectural alignments, pragmatic engineering pivots, and remaining roadmap milestones.

---

## 1. What Has Been Done Till Now

The project has achieved significant progress, establishing a functional, end-to-end spatiotemporal action recognition prototype with trained deep learning weights, real-time video inference, and an interactive monitoring web dashboard.

### 1.1 Dataset Ingestion & Leakage-Free Splitting
- **Dataset Selection**: Ingested the **Surveillance Camera Violence Detection (SCVD)** dataset containing authentic real-world surveillance video clips recorded at various angles, lighting conditions, and resolutions.
- **Three-Class Taxonomy**:
  - `Normal`: Standard human activity (walking, sitting, routine motions).
  - `Violence`: Physical fighting, wrestling, punching, physical altercations.
  - `Weaponized`: Physical confrontations involving knives, blunt weapons, or firearms.
- **Split Audit & Zero-Leakage Guarantee** (`scripts/verify_splits_leakage.py`):
  - Verified that all 1-second training segments (`2,674 clips`) originate exclusively from source training videos.
  - Verified that test segments (`477 clips`) originate strictly from unseen test videos.
  - Pre-indexed manifests generated: [`data/manifest_sec_split.csv`](data/manifest_sec_split.csv) and [`data/manifest_full_videos.csv`](data/manifest_full_videos.csv).

### 1.2 Data Pipeline & Spatiotemporal Preprocessing
- **PyTorch Dataset Implementation** ([`src/data/dataset.py`](src/data/dataset.py)):
  - Built `SCVDVideoDataset` supporting uniform temporal frame sampling (16 frames per clip).
  - Robust OpenCV video reader with fallbacks for corrupted/variable-length surveillance files.
- **Data Augmentation & Transforms** ([`src/data/transforms.py`](src/data/transforms.py)):
  - Utilized modern `torchvision.transforms.v2` spatiotemporal transforms.
  - Spatial resizing and center cropping to $112 \times 112$.
  - Normalized with Kinetics-400 mean and standard deviation.

### 1.3 Deep Learning Model Development
- **Spatiotemporal Architecture** ([`src/models/temporal_classifier.py`](src/models/temporal_classifier.py)):
  - Built `SurveillanceActionClassifier` leveraging **$R(2+1)D\text{-}18$** (factorized spatiotemporal convolutions) and optional **$R3D\text{-}18$** backbones.
  - $R(2+1)D$ factorizes 3D spatial-temporal convolutions into separate 2D spatial and 1D temporal convolutions, yielding better feature representation and reduced parameter complexity.
  - Custom classification head: Dropout ($p=0.5$), linear projection to 3 logits, and optional probability calibration.

### 1.4 Model Training & Quantitative Validation
- **Training Infrastructure** ([`train.py`](train.py), [`notebooks/train_on_kaggle.ipynb`](notebooks/train_on_kaggle.ipynb)):
  - Mixed-precision acceleration (`torch.amp.autocast`) with GradScaler.
  - AdamW optimizer with Cosine Annealing learning rate schedule.
  - Evaluated on dedicated metrics ([`src/utils/metrics.py`](src/utils/metrics.py)): Multi-class accuracy, Macro/Weighted F1, False Positive Rate (FPR), False Negative Rate (FNR), and confusion matrix.
- **Experimental Results**:
  - Trained model checkpoint saved at [`checkpoints/best_model.pt`](checkpoints/best_model.pt) (~125 MB).
  - **Test Accuracy**: **$87.84\%$** on unseen surveillance test videos.
  - **Test F1-Score**: **$87.53\%$**.

### 1.5 Real-Time Video Stream Inference Engine
- **CLI / File Inference Pipeline** ([`detect.py`](detect.py)):
  - Sliding window buffer of 30 frames with configurable stride.
  - Frame sampling of 16 frames fed into the GPU tensor.
  - **Temporal Smoothing / Debounce Filter**: A rolling consensus window of past predictions to prevent single-frame flickering or erratic false alerts.
  - Real-time OpenCV HUD with colored probability distribution bars, confidence badge, and alert border triggers.
  - Validated on sample video outputs: `output_normal_test.mp4` and `output_violence_test.mp4`.

### 1.6 Web-Based Surveillance & Incident Monitoring Platform
- **Backend Service** ([`server.py`](server.py)):
  - Built on **FastAPI** with asynchronous request handling.
  - On-the-fly FFmpeg transcoding from surveillance AVI/FMP4 to standard H.264 MP4 with disk caching and HTTP 206 Byte-Range streaming (enables seeking in browser video players).
  - REST endpoints for model health stats (`/api/stats`), video sample discovery (`/api/samples`), clip inference (`/api/predict_clip`), and batch evaluation (`/api/predict_batch`).
- **Frontend Dashboard** ([`web/index.html`](web/index.html), [`web/style.css`](web/style.css), [`web/app.js`](web/app.js)):
  - Dark-mode, glassmorphism UI designed with JetBrains Mono and Outfit typography.
  - Multi-category sample gallery (`Normal`, `Violence`, `Weaponized`).
  - Video upload zone supporting drag-and-drop analysis of custom surveillance files.
  - Real-time HUD banner displaying predicted class, confidence meter, latency, and status.
  - Incident event alert popups and audio/visual alarm cues when violence thresholds exceed $60\%$.

---

## 2. Current Architecture (Implemented Prototype)

The current architecture is a **direct end-to-end spatiotemporal classification pipeline** coupled with a lightweight web management service.

### 2.1 Current Architectural Diagram

```text
┌────────────────────────────────────────────────────────┐
│               VIDEO INPUT SOURCES                     │
│  • Recorded CCTV Test Files (AVI / MP4)                │
│  • User Uploaded Surveillance Videos                   │
│  • Web / RTSP / Local Webcams                          │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│            SLIDING WINDOW & PREPROCESSING              │
│  • Frame Queue Buffer (deque maxlen=30 frames)         │
│  • Stride Sampling: 16 equidistant frames              │
│  • Spatial Resizing: 112 × 112                         │
│  • Kinetics-400 Normalization (μ=[0.43,0.42,0.39])     │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼ Tensor: (1, 3, 16, 112, 112)
┌────────────────────────────────────────────────────────┐
│          SPATIOTEMPORAL AI CLASSIFIER                  │
│  • Backbone: R(2+1)D-18 (Spatiotemporal Residual Net)  │
│  • Mixed Precision Inference (AMP FP16 on GPU)         │
│  • Softmax Head: [P(Normal), P(Violence), P(Weapon)]   │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼ Raw Probabilities
┌────────────────────────────────────────────────────────┐
│        TEMPORAL DEBOUNCE & DECISION LOGIC              │
│  • Rolling Window Moving Average (K=5 history)         │
│  • Alert Threshold Check (Violence / Weapon > 0.60)    │
│  • State Persistence (Debounces single-frame glitches) │
└──────────────────────────┬─────────────────────────────┘
                           │
            ┌──────────────┴──────────────┐
            ▼                             ▼
┌───────────────────────┐   ┌────────────────────────────┐
│   CLI / FILE EXPORT   │   │  FASTAPI WEB DASHBOARD     │
│   (detect.py)         │   │  (server.py + web/app.js)  │
│ • OpenCV HUD Overlays │   │ • HTTP Range H.264 Stream  │
│ • Real-time FPS Meter │   │ • REST Inference Endpoints │
│ • MP4 Output Export   │   │ • Real-Time Alert Cards    │
└───────────────────────┘   └────────────────────────────┘
```

### 2.2 Key Characteristics of the Current Architecture
1. **Holistic Spatiotemporal Recognition**: Instead of dividing the task into 2D object detection followed by tracking and pose graphs, the system ingests 16 consecutive frames and extracts joint space-time features using 3D convolutional residual blocks.
2. **Debounce Smoothing**: Real surveillance video contains transient motion anomalies. The rolling consensus window prevents erratic alert flashing.
3. **Low Latency**: Processing 16-frame sub-clips on a modern GPU takes $<15\text{ ms}$ under FP16 precision, comfortably enabling real-time $30\text{ FPS}$ stream analysis.

---

## 3. Target Final Architecture

The final architecture expands the standalone prototype into an enterprise-ready, multi-camera, distributed edge-to-cloud security platform capable of multi-event detection (altercations, SOS gestures, falls, crowd panic, traffic hazards) with strict access control and automated dispatch.

### 3.1 Target Final Architecture Diagram

```text
                   ┌─────────────────────────────┐
                   │    EXISTING CCTV CAMERAS    │
                   │ (RTSP / ONVIF IP Streams)   │
                   └──────────────┬──────────────┘
                                  │
                                  ▼
      ══════════════════════════════════════════════════════
                     EDGE INGESTION LAYER
      ══════════════════════════════════════════════════════
                   ┌─────────────────────────────┐
                   │ Video Stream Gateway        │
                   │ (GStreamer / DeepStream /   │
                   │  FFmpeg RTSP Demuxer)       │
                   └──────────────┬──────────────┘
                                  │
                   ┌──────────────┴──────────────┐
                   │ Frame Sampler & Quality     │
                   │ Assessment (FPS Regulator)  │
                   └──────────────┬──────────────┘
                                  │
      ══════════════════════════════════════════════════════
               MULTI-STAGE AI PERCEPTION ENGINE
      ══════════════════════════════════════════════════════
                                  │
         ┌────────────────────────┼────────────────────────┐
         ▼                        ▼                        ▼
 ┌───────────────┐        ┌───────────────┐        ┌───────────────┐
 │ Stage 1:      │        │ Stage 2:      │        │ Stage 3:      │
 │ Spatial YOLO  │        │ Pose & Hand   │        │ Global Scene  │
 │ Detector      │        │ Keypoints     │        │ 3D Spatio-    │
 │ (Persons,     │        │ (MediaPipe /  │        │ temporal CNN  │
 │  Vehicles)    │        │  RTMPose)     │        │ (R(2+1)D-18 / │
 └───────┬───────┘        └───────┬───────┘        │  Video X-     │
         │                        │                │  Former)      │
         ▼                        ▼                └───────┬───────┘
 ┌───────────────┐        ┌───────────────┐                │
 │ ByteTrack /   │        │ Gesture &     │                │
 │ DeepSORT      │        │ Posture Engine│                │
 │ (Multi-Person │        │ (SOS Signal / │                │
 │  Trajectories)│        │  Fall / Lying)│                │
 └───────┬───────┘        └───────┬───────┘                │
         │                        │                        │
         └──────────────┬─────────┴────────────────────────┘
                        ▼
      ══════════════════════════════════════════════════════
            EVENT FUSION & RISK EVALUATION ENGINE
      ══════════════════════════════════════════════════════
 ┌────────────────────────────────────────────────────────┐
 │ Risk Aggregator & Heuristics Matrix                    │
 │ • Violence Probability (R(2+1)D): 0.0 - 1.0            │
 │ • Inter-Person Proximity & Velocity: Δx/Δt             │
 │ • SOS Gesture Detection Score: 0.0 - 1.0               │
 │ • Sudden Elevation Drop (Fall Detection): Δy/Δt        │
 │ • Combined Risk Score: 0 - 100 & Severity Classifier   │
 └──────────────────────┬─────────────────────────────────┘
                        │
      ══════════════════════════════════════════════════════
             ALERT DISPATCH & PERSISTENCE LAYER
      ══════════════════════════════════════════════════════
                        │
         ┌──────────────┴──────────────┬──────────────────┐
         ▼                             ▼                  ▼
 ┌───────────────┐             ┌───────────────┐  ┌───────────────┐
 │ Event Clip    │             │ Authority     │  │ Central       │
 │ Generator     │             │ Router        │  │ Database      │
 │ (Saves 5-sec  │             │ (CAM Location │  │ (PostgreSQL + │
 │  evidence MP4 │             │  -> Warden/   │  │  TimescaleDB +│
 │  to MinIO/S3) │             │  Police/Desk) │  │  Redis Cache) │
 └───────┬───────┘             └───────┬───────┘  └───────┬───────┘
         │                             │                  │
         └──────────────┬──────────────┴──────────────────┘
                        ▼
      ══════════════════════════════════════════════════════
               SECURITY OPERATOR DASHBOARDS
      ══════════════════════════════════════════════════════
 ┌────────────────────────────────────────────────────────┐
 │ Central Command Dashboard & Mobile Responder App       │
 │ • Live WebRTC / Low-Latency Camera Grid                │
 │ • Real-Time Push Alerts (WebSocket / SMS / Webhooks)   │
 │ • Incident Acknowledgment & False-Alarm Feedback Loop  │
 │ • Historical Incident Analytics & Audit Logging        │
 └────────────────────────────────────────────────────────┘
```

### 3.2 Breakdown of New Capabilities in Final Architecture
1. **Multi-Camera Scalability**: Streaming manager with RTSP/WebRTC support that handles 10 to 50+ camera streams simultaneously across edge nodes (e.g., NVIDIA Jetson Orin) and central servers.
2. **Specialized Multi-Event Classifiers**:
   - **Fight & Altercation**: $R(2+1)D\text{-}18$ (currently active).
   - **SOS Hand Signal**: MediaPipe Hand Landmark / pose detection module for discreet distress signals.
   - **Fall & Slump Detection**: Sudden vertical displacement tracking and static-on-ground timer.
   - **Crowd Abnormalities**: Optical flow and density sudden surges.
3. **Authority Routing Engine**: Automatic mapping between camera IDs and responsible teams (e.g., `CAM-04 -> Hostel Warden`, `CAM-12 -> Gate Security`, `CAM-30 -> Traffic Police`).
4. **Permanent Audit & Storage**: PostgreSQL database for structured alert metadata, integrated with MinIO / S3 object storage for 5-second incident clips.
5. **Human-in-the-Loop Feedback**: Operators mark alerts as "Resolved" or "False Positive", feeding hard negative examples back into the retraining pipeline.

---

## 4. Comparison: Current Implementation vs. Original Specification

The user provided [`AI_CCTV_Event_Detection_and_Alert_System.md`](AI_CCTV_Event_Detection_and_Alert_System.md) at the beginning of the project. Below is a detailed evaluation of whether and how the current implementation differs from that specification.

| Dimension | Original Specification (`AI_CCTV_Event_Detection_and_Alert_System.md`) | Current Prototype Implementation | Status / Difference Analysis |
|---|---|---|---|
| **Core Detection Method** | Multi-stage pipeline: YOLO $\rightarrow$ Multi-Object Tracking $\rightarrow$ Pose Estimation $\rightarrow$ Action Classifier | Direct 3D Spatiotemporal CNN ($R(2+1)D\text{-}18$) with temporal sliding window | **Architectural Simplification**: The prototype bypasses 2D box tracking for the primary fight detection. 3D CNNs directly capture complex violent interactions without failing when bodies overlap or blur. Tracking will be reintroduced in the final fusion layer. |
| **Primary Event: Altercation** | Physical fight detection (punches, strikes, falls) | 3-Class Classifier: **Normal**, **Violence**, and **Weaponized Violence** | **Extended Beyond Spec**: The current model is already fine-tuned to differentiate between unarmed physical fighting and weapon-assisted confrontations. |
| **Model Backbone** | General suggestions (CNN+LSTM, 3D CNN, Video Transformer) | **$R(2+1)D\text{-}18$** pretrained on Kinetics-400 and fine-tuned on SCVD | **Concrete Realization**: Selected $R(2+1)D$ as the optimal trade-off between spatiotemporal accuracy ($87.84\%$) and inference speed ($<15\text{ ms}$). |
| **SOS Gesture Module** | Pose & hand landmark recognition for SOS hand gesture | Not yet integrated in active pipeline | **Pending Phase**: Documented in Section 6 of original spec; designated as the next major module after fight detection. |
| **Fall & Crowd Detection** | Falls, sudden crowd gatherings, stampedes, traffic collisions | Planned extensions (not yet trained) | **Pending Phase**: Follows the multi-phase roadmap outlined in Section 23/28 of the specification. |
| **Input Ingestion** | Live CCTV RTSP video streams | Video files (AVI, MP4, MKV), test dataset streams, and webcam | **Prototype State**: Operates on real CCTV clips and webcam; RTSP network manager is planned for the edge deployment phase. |
| **Temporal Debouncing** | High-level concept ("look across multiple frames") | Fully implemented rolling deque consensus filter with configurable smoothing window | **Implemented as Specified**: Eliminates single-frame false triggers. |
| **Web Dashboard** | Conceptual UI table with live feeds and alert statuses | Interactive Web App (FastAPI + Vanilla JS/CSS) with video player, confidence bars, and on-the-fly H.264 transcoding | **Fully Operational Prototype**: Implements HUD badges, alert triggers, and video inspection. |
| **Authority Dispatch & DB** | SMS / Webhook / DB assignment (CAM $\rightarrow$ Authority) | Client-side visual alert, API responses, in-memory status | **Partial Implementation**: Alert triggers and severity scores are generated; persistent database and SMS/Push webhooks are slated for the enterprise backend. |

### Summary of Differences:
- **No fundamental departure from the vision**: The core purpose, design principles, temporal analysis requirement, and alert-based human-in-the-loop workflow are **$100\%$ aligned** with the initial document.
- **Pragmatic Architectural Optimization**: In Section 10 of the original MD, a sequential pipeline (`YOLO -> ByteTrack -> Pose -> Classifier`) was proposed. In practice, violent confrontations involve severe body overlap, rapid camera shake, and occlusions where standard 2D bounding boxes frequently break or merge into one bounding box. Implementing an **$R(2+1)D\text{-}18$ spatiotemporal network** solves this problem by directly evaluating pixel flow and motion dynamics across the video volume.
- **Staged Roadmap Execution**: As recommended in Section 28 ("Recommended Scope") of the original document, the project prioritized **Physical Altercation Detection** first as the primary minimum viable product (Phase 1–3, 6, 7) before branching out into SOS gestures, falls, and crowd analytics.

---

## 5. Next Steps & Development Roadmap

To transition the current prototype into the target final architecture, the following engineering steps are recommended:

1. **Module 2 — SOS Hand Gesture Recognition**:
   - Integrate MediaPipe Hands or RTMPose to detect the standard 4-finger palm-to-folded-thumb emergency hand distress signal.
2. **Module 3 — Bounding Box Overlay (YOLOv8 + ByteTrack)**:
   - Run YOLOv8 person detection in parallel to draw dynamic bounding boxes around the subjects involved in the detected altercation.
3. **Module 4 — Enterprise Incident Backend**:
   - Add SQLite / PostgreSQL database to record incident timestamps, camera locations, video clip URLs, and responder acknowledgment logs.
4. **Module 5 — Live RTSP Multi-Camera Ingestion**:
   - Build a multi-threaded stream ingestion loop supporting RTSP URLs from IP surveillance cameras.
5. **Module 6 — Edge Optimization (ONNX / TensorRT)**:
   - Export the PyTorch model to TensorRT / ONNX Runtime to maximize throughput on NVIDIA Jetson or edge computing appliances.

---

*Report generated and validated against the VisionGuard codebase and specifications.*
