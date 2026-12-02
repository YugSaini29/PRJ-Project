# VisionGuard — Expansion Implementation Plan

**Document Date:** November 23, 2026  
**Builds Upon:** [`PROJECT_STATUS_AND_ARCHITECTURE_REPORT.md`](PROJECT_STATUS_AND_ARCHITECTURE_REPORT.md)  
**Current Prototype Accuracy:** 87.84% (R(2+1)D-18, 3-class: Normal / Violence / Weaponized)

---

## Overview of Expansions

| # | Expansion | Key New Capability |
|---|---|---|
| **E1** | Multi-CCTV Parallel Inference | Run N camera streams concurrently on a single GPU/CPU node |
| **E2** | School Bully Face Identification | Capture faces during bully events; match against ID-card database using SSIM + face recognition |
| **E3** | Smart-City Traffic Monitoring | License plate OCR + face capture + weapon detection at traffic lights; city-wide surveillance center |
| **E4** | Police Mobile Alert App | Real-time push alerts with incident clip + geotag to officers' phones |

---

## E1 — Multi-CCTV Parallel Inference

### Goal
Allow the system to ingest and analyze **N concurrent RTSP / webcam / file streams** simultaneously without blocking, while sharing a single loaded model on GPU.

### Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                    STREAM MANAGER (AsyncIO / ThreadPool)           │
│                                                                    │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐       ┌──────────┐     │
│  │  CAM-01  │  │  CAM-02  │  │  CAM-03  │  ...  │  CAM-N   │     │
│  │  RTSP /  │  │  RTSP /  │  │  RTSP /  │       │  RTSP /  │     │
│  │  Webcam  │  │  Webcam  │  │  File    │       │  File    │     │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘       └────┬─────┘     │
│       │              │             │                   │           │
│  Each stream gets its own frame-buffer deque + per-cam state      │
└───────┼──────────────┼─────────────┼───────────────────┼──────────┘
        │              │             │                   │
        └──────────────▼─────────────▼───────────────────┘
                   Shared Inference Queue
                   (thread-safe; GPU batch assembly)
                              │
                              ▼
              ┌─────────────────────────────┐
              │  SHARED MODEL (single load) │
              │  R(2+1)D-18 on GPU/CPU      │
              │  Batch inference: B clips   │
              └──────────────┬──────────────┘
                             │
                             ▼
                  Per-Camera Result Dispatcher
                  (routes results back by cam_id)
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
       Alert Pipeline               Dashboard WebSocket
       (per-cam debounce,           (live grid view)
        event clip saver)
```

### Implementation Steps

#### Step 1 — `src/stream/camera_worker.py`
- Each camera runs in its own **Python thread** (or `asyncio` task).
- Maintains its own `deque(maxlen=window_size)` frame buffer and `deque(maxlen=smooth_windows)` prediction history.
- Pushes `(cam_id, tensor)` tuples to a shared `queue.Queue` (or `asyncio.Queue`) for batch inference.

```python
# Pseudo-structure
class CameraWorker(threading.Thread):
    def __init__(self, cam_id, source, shared_queue, config):
        self.cap = cv2.VideoCapture(source)
        self.window_buffer = deque(maxlen=config.window_size)
        self.pred_history = deque(maxlen=config.smooth_windows)
        ...

    def run(self):
        while True:
            ret, frame = self.cap.read()
            self.window_buffer.append(frame)
            if ready_for_inference():
                tensor = preprocess(self.window_buffer)
                shared_queue.put((self.cam_id, tensor))
```

#### Step 2 — `src/stream/inference_server.py`
- A single **inference worker thread** dequeues tensors, assembles GPU batches (batch size B=4–8 cameras at once), runs `model.predict_proba(batch)`, and dispatches results back to per-cam result queues.
- This avoids reloading the model per-camera — a single model instance serves all streams.

```python
class InferenceServer(threading.Thread):
    def run(self):
        while True:
            batch = collect_batch(shared_queue, max_batch=8, timeout=0.05)
            if batch:
                cam_ids, tensors = zip(*batch)
                stacked = torch.stack(tensors).to(device)
                probs = model.predict_proba(stacked)
                for cam_id, prob in zip(cam_ids, probs):
                    result_queues[cam_id].put(prob)
```

#### Step 3 — `multi_detect.py` (new entry point)
- Replaces single-cam `detect.py` with a multi-cam launcher.
- Reads a **camera config YAML** (`configs/cameras.yaml`).
- Spawns one `CameraWorker` per entry, starts `InferenceServer`, and runs the alert dispatcher.

```yaml
# configs/cameras.yaml example
cameras:
  - id: CAM-01
    source: rtsp://192.168.1.10:554/stream
    location: "School Main Entrance"
    type: school
    authority: warden@school.edu

  - id: CAM-02
    source: rtsp://192.168.1.11:554/stream
    location: "Traffic Light — MG Road Junction"
    type: traffic
    authority: traffic_control_center

  - id: CAM-03
    source: 0  # webcam index
    location: "Lab Test Camera"
    type: school
    authority: admin@school.edu
```

#### Step 4 — Resource Management
- **GPU memory**: Share a single model instance across all workers via a thread-safe wrapper.
- **CPU fallback**: If no GPU, use `torch.set_num_threads(N)` and process streams sequentially with batching.
- **Adaptive FPS throttling**: Normal scenes infer every 10 frames; alert state bumps to every 2 frames.

---

## E2 — Face Detection, Recognition & Identity Database

### Goal
When a bullying / violence event is detected on any CCTV, **capture and identify the faces** of all involved persons by searching against a connected identity database. The system supports **any database** as a pluggable backend, with a dedicated easy-import format for schools (CSV/Excel roster + ID card photos).

---

### Face Detection — InsightFace (RetinaFace)

**Chosen detector: RetinaFace** (bundled inside `insightface`)

RetinaFace is a dedicated face detector — unlike general object detectors, it outputs **5 facial landmarks** (eyes, nose corners, mouth corners) alongside bounding boxes. These landmarks are used to **geometrically align** the face crop to a canonical frontal pose before embedding, which is critical for ArcFace accuracy on angled or tilted CCTV faces.

```
Frame from CCTV
      │
      ▼
RetinaFace (InsightFace)
      │
      ├── Bounding box [x1, y1, x2, y2]
      ├── Detection confidence score
      └── 5 Landmarks (eyes, nose, mouth)
                │
                ▼
         Face Alignment
         (affine warp to 112×112 canonical pose)
                │
                ▼
         ArcFace Embedding (512-d)
```

---

### Face Recognition — ArcFace (InsightFace `buffalo_l`)

**Chosen embedder: ArcFace ResNet-100** via InsightFace `buffalo_l` model pack.

ArcFace uses **Angular Margin Loss** — identities are maximally separated in angular embedding space, making it robust to lighting changes, aging, and partial occlusion (common in CCTV). Accuracy: **99.83% on LFW benchmark**.

The entire detection + alignment + embedding pipeline runs as **one unified call**:

```python
from insightface.app import FaceAnalysis

# Single unified pipeline: RetinaFace + ArcFace
app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=0)      # ctx_id=0 → GPU, -1 → CPU

def get_faces(frame_bgr):
    faces = app.get(frame_bgr)
    return [
        {
            "bbox":      face.bbox,          # [x1,y1,x2,y2]
            "embedding": face.embedding,     # 512-d ArcFace vector
            "det_score": face.det_score,     # detection confidence
        }
        for face in faces
        if face.det_score > 0.6             # quality threshold
    ]
```

**Quality pre-filter** (replaces SSIM — faster and more meaningful):
```python
def is_usable_face(bbox, frame_shape):
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    if w < 40 or h < 40:                          # too small for recognition
        return False
    face_crop = frame[int(y1):int(y2), int(x1):int(x2)]
    blur_score = cv2.Laplacian(face_crop, cv2.CV_64F).var()
    return blur_score >= 50                        # skip motion-blurred faces
```

---

### Full Face Recognition Pipeline (on alert trigger)

```
Violence / Bully Alert Triggered (R(2+1)D-18)
              │
              ▼
  Grab ±2 second frame window (~50 frames)
              │
              ▼
  InsightFace app.get(frame) on each frame
  → RetinaFace detects + aligns faces
  → ArcFace extracts 512-d embedding per face
              │
              ▼
  Quality filter
  (det_score > 0.6, face size > 40px, blur check)
              │
              ▼
  Per-track embedding aggregation
  (DeepSORT track ID → average embedding across
   all usable frames for that person = stable ID)
              │
              ▼
  Identity Resolver
  (search tiered FAISS databases in priority order)
              │
       ┌──────┴──────┐
       ▼             ▼
  Match Found      No Match
  (cosine sim      → "Unknown Person"
   > 0.50)         → Flag for manual review
       │
       ▼
  Record from matched DB tier
  (name, ID, source DB, confidence)
              │
              ▼
  Alert enriched with identities
  → Surveillance Center + Police App
```

---

### Identity Database — Tiered & Pluggable

The system supports **any identity database** as a pluggable FAISS-backed tier. Each tier is an independent FAISS index + metadata JSON. The resolver searches them in priority order and returns on the first match above threshold.

```
┌─────────────────────────────────────────────────────────────┐
│                  IDENTITY RESOLVER                          │
│                                                             │
│  Priority 1 — Wanted / Criminal DB      [CRITICAL alert]   │
│    • Police-maintained wanted persons list                  │
│    • Loaded from: data/face_db/wanted.faiss                 │
│                                                             │
│  Priority 2 — Institution DB            [HIGH alert]        │
│    • School / college students + staff                      │
│    • Loaded from: data/face_db/school.faiss                 │
│    • ← Dedicated easy-import tool for schools              │
│                                                             │
│  Priority 3 — City / External DB        [MEDIUM alert]      │
│    • Any external DB (city residents, hospital staff, etc.) │
│    • Loaded from: data/face_db/city.faiss                   │
│    • Pluggable: swap in any FAISS index + metadata JSON     │
│                                                             │
│  No match → "Unknown" — clip saved for manual review        │
└─────────────────────────────────────────────────────────────┘
```

```python
# src/identity/identity_resolver.py

class IdentityResolver:
    def __init__(self, config: dict):
        self.tiers = []
        for tier in config["identity_tiers"]:
            if tier["enabled"]:
                self.tiers.append({
                    "name":      tier["name"],
                    "priority":  tier["alert_priority"],
                    "index":     faiss.read_index(tier["faiss_path"]),
                    "metadata":  json.load(open(tier["metadata_path"])),
                    "threshold": tier.get("threshold", 0.50),
                })
        # Sort by priority (Critical first)
        self.tiers.sort(key=lambda t: ["CRITICAL","HIGH","MEDIUM"].index(t["priority"]))

    def resolve(self, embedding: np.ndarray) -> dict:
        for tier in self.tiers:
            D, I = tier["index"].search(embedding.reshape(1, -1), k=1)
            cosine_sim = float(D[0][0])
            if cosine_sim >= tier["threshold"]:
                record = tier["metadata"][str(I[0][0])]
                return {
                    "status":        "MATCHED",
                    "alert_priority": tier["priority"],
                    "source_db":     tier["name"],
                    "confidence":    cosine_sim,
                    "record":        record,
                    "note":          "Possible match — verify before action"
                }
        return {"status": "UNKNOWN", "alert_priority": "LOW", "record": None}
```

Configured via `configs/identity.yaml`:
```yaml
identity_tiers:
  - name: "Wanted Persons"
    enabled: true
    alert_priority: CRITICAL
    faiss_path: "data/face_db/wanted.faiss"
    metadata_path: "data/face_db/wanted_meta.json"
    threshold: 0.55          # slightly stricter for wanted persons

  - name: "School DB"
    enabled: true
    alert_priority: HIGH
    faiss_path: "data/face_db/school.faiss"
    metadata_path: "data/face_db/school_meta.json"
    threshold: 0.50

  - name: "City Residents"
    enabled: false           # toggle on/off per deployment
    alert_priority: MEDIUM
    faiss_path: "data/face_db/city.faiss"
    metadata_path: "data/face_db/city_meta.json"
    threshold: 0.50
```

---

### School Easy-Import Tool

Schools get a dedicated import script that handles the most common data formats they already have:

#### `tools/import_school_db.py`

**Supported input formats:**
| Format | Description |
|---|---|
| `--csv roster.csv` | CSV/Excel with columns: `name, roll_no, class, photo_path` |
| `--folder id_cards/` | Folder of ID card images named `RollNo_Name.jpg` |
| `--zip id_cards.zip` | Zipped folder of ID card images |

```bash
# Import from CSV roster with photo paths
python tools/import_school_db.py \
  --input data/school_roster.csv \
  --format csv \
  --out data/face_db/school

# Import from a folder of ID card scans
python tools/import_school_db.py \
  --input data/id_card_scans/ \
  --format folder \
  --out data/face_db/school

# Output: data/face_db/school.faiss + school_meta.json
# Shows progress bar; skips unreadable/no-face images with a report
```

```python
# tools/import_school_db.py — core logic
def import_from_csv(csv_path, out_dir):
    df = pd.read_csv(csv_path)           # or pd.read_excel()
    app = FaceAnalysis(name='buffalo_l')
    app.prepare(ctx_id=-1)               # CPU is fine for one-time enrollment

    embeddings, metadata = [], {}
    skipped = []

    for i, row in df.iterrows():
        img = cv2.imread(row["photo_path"])
        faces = app.get(img)

        if not faces:
            skipped.append(row["name"])
            continue

        best_face = max(faces, key=lambda f: f.det_score)
        embeddings.append(best_face.embedding)
        metadata[str(len(embeddings) - 1)] = {
            "name":    row["name"],
            "roll_no": row["roll_no"],
            "class":   row.get("class", ""),
            "dept":    row.get("department", ""),
        }

    # Build FAISS index (cosine similarity via inner product on L2-normalized vecs)
    dim = 512
    index = faiss.IndexFlatIP(dim)
    vecs = np.array(embeddings, dtype="float32")
    faiss.normalize_L2(vecs)             # normalize for cosine similarity
    index.add(vecs)

    faiss.write_index(index, f"{out_dir}.faiss")
    json.dump(metadata, open(f"{out_dir}_meta.json", "w"))
    print(f"Enrolled {len(embeddings)} faces. Skipped {len(skipped)}: {skipped}")
```

---

### Alert Payload (Enriched with Tiered DB Result)
```json
{
  "event": "BullyingIndicator",
  "camera": "CAM-05",
  "location": "School Corridor B",
  "timestamp": "2026-11-23T09:12:44",
  "violence_confidence": 0.87,
  "persons_detected": [
    {
      "track_id": 3,
      "role": "aggressor_candidate",
      "identity": {
        "status": "MATCHED",
        "source_db": "School DB",
        "alert_priority": "HIGH",
        "confidence": 0.81,
        "record": {"name": "Rohan Sharma", "roll_no": "10B-042", "class": "10B"},
        "note": "Possible match — verify before action"
      }
    },
    {
      "track_id": 7,
      "role": "victim_candidate",
      "identity": {"status": "UNKNOWN", "alert_priority": "LOW", "record": null}
    }
  ],
  "clip_url": "incidents/CAM-05_20261123_091244.mp4"
}
```

---

### Privacy & Ethical Safeguards
- All embeddings stored locally — raw face photos never leave the institution.
- Every match displayed as **"Possible Match — Requires Human Verification"**.
- Face DB access restricted to admin role; every lookup logged with operator ID + timestamp.
- Configurable per-tier confidence display threshold (hide low-confidence matches from UI).
- School import tool is a **one-time offline process** — no cloud upload required.
- Wanted DB synced only by police admin; not editable by institution operators.

---

## E3 — Smart-City Traffic Light Monitoring

### Goal
At traffic-light cameras, detect and log: **vehicle license plates**, **faces of persons in/near vehicles**, and **weapons**. Aggregate across cameras into a **City Surveillance Center** dashboard; also push critical alerts to the **Police App (E4)**.

### Detection Pipeline (Traffic Camera)

```
Traffic Light CCTV Stream (RTSP)
              │
              ▼
  ┌──────────────────────────────────────┐
  │   YOLO Multi-Detector (parallel)    │
  │   • YOLOv8 — Vehicles (car, bike,   │
  │     truck, auto)                    │
  │   • YOLOv8 — Persons (pedestrian,  │
  │     driver visible)                 │
  │   • YOLOv8 — Weapons (knife, gun)  │
  └──────────────────────────────────────┘
              │
        ┌─────┴──────┐
        ▼            ▼
  License Plate    Face Detection
  Region Crop      (windshield / pedestrian)
        │            │
        ▼            ▼
  LPR Engine       Face Recognition
  (PaddleOCR /     (same FAISS pipeline
   EasyOCR /        as E2 — shared module)
   OpenALPR)        │
        │            │
        ▼            ▼
  Plate Number     Identity (if in DB)
  + State/Format   or "Unknown"
  Validation
        │
        └──────────────┬──────────────┘
                       │
                       ▼
              Event Fusion Engine
              • Weapon + Vehicle → CRITICAL
              • Plate + Wanted DB check → ALERT
              • Normal traffic → LOG only
                       │
                       ▼
              ┌────────────────────┐
              │ Surveillance DB    │
              │ (Supabase /        │
              │  Firebase /        │
              │  PostgreSQL)       │
              └────────────────────┘
                       │
              ┌────────┴────────┐
              ▼                 ▼
   City Dashboard          Police App (E4)
   (Surveillance Center)   Push Notification
```

### Sub-modules

#### `src/traffic/plate_reader.py` — License Plate Recognition
- Use **EasyOCR** (easy setup, good accuracy) or **PaddleOCR** (faster).
- Flow: vehicle bounding box → expand ROI by 20% → crop → LPR model → regex clean → validate format (India: `XX 00 XX 0000`).
- Store plate + timestamp + camera_id in `traffic_events` table.

```python
class PlateReader:
    def __init__(self):
        self.reader = easyocr.Reader(['en'], gpu=True)

    def read_plate(self, vehicle_crop):
        results = self.reader.readtext(vehicle_crop)
        raw_text = " ".join([r[1] for r in results if r[2] > 0.5])
        plate = clean_and_validate_plate(raw_text)   # regex
        return plate  # e.g. "MH12AB1234" or None
```

#### `src/traffic/wanted_check.py` — Plate / Face Wanted List
- Simple lookup table (CSV or DB table) of flagged plates / persons.
- If a matched plate or face appears in wanted list → immediate CRITICAL alert.
- Updated by police/admin via dashboard.

#### `src/traffic/traffic_event_classifier.py`
- Extends existing `R(2+1)D-18` Violence/Weapon classifier with traffic-specific post-processing:
  - Weapon detected in a vehicle scene → `TRAFFIC_WEAPON_ALERT`
  - Multiple persons surrounding a stopped vehicle + aggression score > 0.6 → `ROAD_RAGE_ALERT`
  - Plate matched in wanted DB → `WANTED_VEHICLE_ALERT`

### City Surveillance Center

```
                    ┌─────────────────────────────────────────────┐
                    │          CITY SURVEILLANCE CENTER           │
                    │    (Central monitoring station / NOC)       │
                    └──────────────┬──────────────────────────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              │                    │                    │
      ┌───────▼──────┐   ┌────────▼──────┐   ┌────────▼──────┐
      │  Zone A      │   │  Zone B       │   │  Zone C       │
      │  School CCTVs│   │  Traffic Cams │   │  Public Space │
      │  (CAM 01-20) │   │  (CAM 21-60)  │   │  (CAM 61-100) │
      └───────┬──────┘   └────────┬──────┘   └────────┬──────┘
              │                    │                    │
              └──────────┬─────────┴──────────┬────────┘
                         ▼                    ▼
              ┌───────────────────┐  ┌──────────────────────┐
              │  Central Backend  │  │  Alert Router         │
              │  (FastAPI +       │  │  • Severity >= HIGH  │
              │   Supabase /      │  │    → Police App Push  │
              │   Firebase RT DB) │  │  • Severity = MEDIUM │
              └───────────────────┘  │    → Operator Screen │
                                     │  • CRITICAL (weapon) │
                                     │    → SMS + App + NOC │
                                     └──────────────────────┘
```

#### Surveillance Center Dashboard (Web)
Extends existing FastAPI + `web/` frontend:

| Panel | Content |
|---|---|
| **Camera Grid** | Live thumbnail grid (N×M), color-coded by alert status |
| **Alert Feed** | Real-time incident cards (cam, type, severity, clip preview) |
| **Map View** | Geotag pins on city map (Leaflet.js); camera locations; incident markers |
| **Plate / Face Search** | Search historical events by plate number or identity name |
| **Zone Assignment** | Assign cameras to zones; map zones to police jurisdictions |

---

## E4 — Police Mobile Alert App

### Goal
A lightweight mobile app for police officers that receives **real-time incident push notifications** including event type, severity, incident video clip, and geotag. Officers can acknowledge or escalate incidents.

### Tech Stack Options

| Option | Backend | Realtime | Pros |
|---|---|---|---|
| **Option A** | Firebase (Firestore + FCM) | Firebase Realtime DB | Zero infra, easy FCM push, free tier |
| **Option B** | Supabase + PostgreSQL | Supabase Realtime | Open source, self-hostable, SQL |
| **Option C** | Local FastAPI + WebSocket | WebSocket | No external dependency, works on LAN |

> **Recommended: Option A (Firebase) for the app**, paired with Option C (FastAPI) as the core backend. Firebase gives you free, reliable push notifications (FCM) with minimal setup — critical for a police app that must wake the phone even when backgrounded.

### App Architecture

```
VisionGuard Backend (FastAPI)
        │
        │ On alert trigger:
        │  1. Save clip to Firebase Storage / local MinIO
        │  2. Write incident doc to Firestore
        │  3. Send FCM push via Firebase Admin SDK
        │
        ▼
  Firebase Cloud Messaging (FCM)
        │
        ▼
  Officer's Phone (Android / iOS)
        │
        ▼
  VisionGuard Police App
  ┌─────────────────────────────────┐
  │  🔔 Push Notification           │
  │  "ALERT: Weapon detected        │
  │   CAM-34 | MG Road Junction"    │
  └─────────────────────────────────┘
        │ Tap
        ▼
  ┌─────────────────────────────────┐
  │  Incident Detail Screen         │
  │                                 │
  │  📹 Incident Clip (5-sec MP4)   │
  │  📍 Map / Geotag                │
  │  🕐 Timestamp                   │
  │  📷 Cam ID + Location           │
  │  🚨 Alert Type + Severity       │
  │  👤 Identified Persons (if any) │
  │  🚗 Plate Number (if traffic)   │
  │                                 │
  │  [✅ Acknowledge]  [🚨 Escalate]│
  │  [❌ False Alarm]               │
  └─────────────────────────────────┘
```

### App Screens (Minimal MVP)

```
App Navigation:
  🏠 Home / Alert Feed     ← Live list of unacknowledged alerts
  🔔 Notifications         ← Push notification history
  📋 Incident Detail       ← Clip + geotag + person info
  🗺️  Map View             ← All active incidents on city map
  ⚙️  Settings             ← Zone filter, notification prefs
```

### Implementation Steps

#### Step 1 — Firebase Project Setup
1. Create Firebase project in [console.firebase.google.com](https://console.firebase.google.com).
2. Enable: **Firestore**, **Firebase Storage**, **Cloud Messaging (FCM)**, **Authentication**.
3. Add `firebase_admin` Python SDK to backend: `pip install firebase-admin`.

#### Step 2 — `src/alerts/firebase_dispatcher.py`
```python
import firebase_admin
from firebase_admin import credentials, firestore, messaging, storage

cred = credentials.Certificate("configs/firebase_serviceaccount.json")
firebase_admin.initialize_app(cred, {'storageBucket': 'visionguard.appspot.com'})
db = firestore.client()

def dispatch_alert(alert: dict, clip_path: str, officer_fcm_tokens: list[str]):
    # 1. Upload clip
    bucket = storage.bucket()
    blob = bucket.blob(f"incidents/{alert['incident_id']}.mp4")
    blob.upload_from_filename(clip_path)
    clip_url = blob.public_url

    # 2. Write to Firestore
    doc_ref = db.collection("alerts").document(alert['incident_id'])
    doc_ref.set({**alert, "clip_url": clip_url, "status": "unacknowledged"})

    # 3. Send FCM push
    message = messaging.MulticastMessage(
        tokens=officer_fcm_tokens,
        notification=messaging.Notification(
            title=f"🚨 {alert['event_type']} — {alert['location']}",
            body=f"{alert['camera_id']} | Confidence: {alert['confidence']:.0%}"
        ),
        data={"incident_id": alert['incident_id'], "severity": alert['severity']},
        android=messaging.AndroidConfig(priority="high")
    )
    messaging.send_multicast(message)
```

#### Step 3 — Mobile App (Flutter)

**Flutter** — single codebase → Android + iOS, free, easy Firebase integration.

**Key packages:**
- `firebase_core`, `cloud_firestore`, `firebase_messaging` — Firebase integration
- `firebase_storage` — Clip download
- `google_maps_flutter` — Geotag map
- `video_player` — Incident clip playback
- `flutter_local_notifications` — Foreground notification banners

**Core screens to build:**

```dart
// Alert Feed (HomeScreen)
StreamBuilder<QuerySnapshot>(
  stream: FirebaseFirestore.instance
    .collection('alerts')
    .where('zone', whereIn: officer.assignedZones)
    .where('status', isEqualTo: 'unacknowledged')
    .orderBy('timestamp', descending: true)
    .snapshots(),
  builder: (ctx, snap) => AlertListView(snap.data?.docs),
)
```

```dart
// Incident Detail Screen
class IncidentDetailScreen extends StatelessWidget {
  // Shows: VideoPlayer(clip_url), GoogleMap(geotag),
  //        AlertMetadataCard, AcknowledgeButton
}
```

#### Step 4 — Geotag Integration
- Each camera entry in `configs/cameras.yaml` includes `lat` and `lng`.
- Alert payload carries `geotag: {lat, lng}`.
- Incident Detail Screen opens Google Maps centered on camera location.
- Officer can tap to open native Maps navigation to the incident site.

#### Step 5 — Zone-Based Alert Routing
```python
# Alert router logic
def get_officer_tokens_for_camera(cam_id: str) -> list[str]:
    cam = camera_registry[cam_id]
    zone = cam["zone"]           # e.g. "Zone-A-North"
    officers = db.collection("officers") \
                 .where("assignedZones", "array_contains", zone) \
                 .where("onDuty", "==", True) \
                 .stream()
    return [o.to_dict()["fcmToken"] for o in officers]
```

---

## Integrated System Architecture (All Expansions Combined)

```
         CAMERA NETWORK (City-Wide)
  School CCTVs │ Traffic Cams │ Public Spaces
       │               │              │
       └───────┬────────┘──────────┬──┘
               │                   │
               ▼                   ▼
  ┌─────────────────────────────────────────┐
  │       MULTI-CCTV INFERENCE ENGINE       │  ← E1
  │  CameraWorker threads (1 per stream)    │
  │  Shared InferenceServer (GPU batch)     │
  │  R(2+1)D-18 Violence/Weapon Classifier │
  └────────────────────┬────────────────────┘
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
  ┌──────────────┐         ┌──────────────────┐
  │  School Mode │         │  Traffic Mode    │
  │  (cam.type   │         │  (cam.type       │
  │   = school)  │         │   = traffic)     │
  └──────┬───────┘         └────────┬─────────┘
         │                          │
         ▼                          ▼
  Face Identification       License Plate OCR    ← E3
  (YOLOv8-face →            (EasyOCR / Paddle)
   SSIM pre-filter →        Face Capture
   FAISS ID-card DB)   ←E2→ Wanted DB Check
         │                          │
         └──────────┬───────────────┘
                    │
                    ▼
         ┌────────────────────┐
         │  Event Fusion &    │
         │  Alert Dispatcher  │
         │  (FastAPI backend) │
         └─────────┬──────────┘
                   │
         ┌─────────┴──────────┐
         ▼                    ▼
  City Surveillance      Firebase / Supabase
  Center Dashboard  ←E3→ (Firestore + FCM)
  (Operator NOC)              │
                              ▼
                       Police Mobile App   ← E4
                       (Flutter, Android/iOS)
                       Push Alert + Clip + Geotag
```

---

## Implementation Phases & Priority

### Phase 1 — Multi-CCTV Parallelism (E1) `[2–3 weeks]`

| Task | File(s) | Priority |
|---|---|---|
| CameraWorker thread class | `src/stream/camera_worker.py` | 🔴 High |
| Shared InferenceServer (batched GPU) | `src/stream/inference_server.py` | 🔴 High |
| Camera config YAML loader | `configs/cameras.yaml`, `src/config/loader.py` | 🔴 High |
| Multi-cam entry point | `multi_detect.py` | 🔴 High |
| Per-cam alert state + debounce | Update `src/stream/camera_worker.py` | 🔴 High |
| Test with 3–5 simulated streams | `tests/test_multicam.py` | 🟡 Medium |

### Phase 2 — Face Identification for Bully Detection (E2) `[3–4 weeks]`

| Task | File(s) | Priority |
|---|---|---|
| Face enrollment script (ID card ingestion) | `src/identity/enroll_faces.py` | 🔴 High |
| FAISS index build & save | `src/identity/enroll_faces.py` | 🔴 High |
| Face recognizer (SSIM + cosine distance) | `src/identity/face_recognizer.py` | 🔴 High |
| Integration with alert pipeline | `src/stream/camera_worker.py` | 🔴 High |
| Privacy config (confidence threshold display) | `configs/identity.yaml` | 🟡 Medium |
| Enrich alert payload with identity info | `src/alerts/alert_builder.py` | 🟡 Medium |
| Test with synthetic student face DB | `tests/test_face_recognition.py` | 🟡 Medium |

### Phase 3 — Traffic Monitoring (E3) `[3–4 weeks]`

| Task | File(s) | Priority |
|---|---|---|
| Plate reader module (EasyOCR) | `src/traffic/plate_reader.py` | 🔴 High |
| Traffic event classifier | `src/traffic/traffic_event_classifier.py` | 🔴 High |
| Wanted vehicle/person lookup | `src/traffic/wanted_check.py` | 🟡 Medium |
| Traffic cam type handling in multi_detect | `multi_detect.py` | 🔴 High |
| City dashboard map view (Leaflet.js) | `web/map_view.js` | 🟡 Medium |
| Surveillance center zone management | `web/admin_zones.html` | 🟢 Low |

### Phase 4 — Police Mobile App (E4) `[3–5 weeks]`

| Task | File(s) | Priority |
|---|---|---|
| Firebase project setup + service account | `configs/firebase_serviceaccount.json` | 🔴 High |
| Firebase alert dispatcher | `src/alerts/firebase_dispatcher.py` | 🔴 High |
| FCM push integration in alert pipeline | `src/alerts/alert_pipeline.py` | 🔴 High |
| Flutter app scaffold (Android) | `police_app/` | 🔴 High |
| Alert Feed screen (Firestore stream) | `police_app/lib/screens/home.dart` | 🔴 High |
| Incident Detail screen (clip + map) | `police_app/lib/screens/incident_detail.dart` | 🔴 High |
| FCM foreground/background handler | `police_app/lib/services/fcm_service.dart` | 🔴 High |
| Officer auth (Firebase Auth) | `police_app/lib/services/auth_service.dart` | 🟡 Medium |
| Zone filter in officer profile | `police_app/lib/screens/settings.dart` | 🟡 Medium |
| iOS build config | `police_app/ios/` | 🟢 Low |

---

## Dependencies to Install

```bash
# Core additions (Python backend)
pip install \
  easyocr \
  paddleocr \
  deepface \
  face-recognition \
  faiss-cpu \
  insightface \
  firebase-admin \
  supabase \
  scikit-image \
  ultralytics

# Flutter (police mobile app)
# In police_app/ directory:
flutter pub add \
  firebase_core \
  cloud_firestore \
  firebase_messaging \
  firebase_storage \
  google_maps_flutter \
  video_player \
  flutter_local_notifications
```

---

## Privacy & Ethics — Expanded Principles

> **IMPORTANT:** Face identification and license plate capture carry significant legal and privacy implications. These safeguards must be built in from the start.

| Concern | Mitigation |
|---|---|
| **Wrongful ID accusation** | All face matches shown as "Possible Match — requires human verification" |
| **Data retention** | Configurable clip & face embedding retention (default 30 days) |
| **Access control** | Face DB and incident clips behind role-based auth (admin, operator, officer) |
| **Encryption** | All clips and embeddings encrypted at rest (Firebase Storage default encryption) |
| **Audit log** | Every face DB access logged with officer ID and timestamp |
| **Consent** | School ID photo enrollment must follow institutional data policy |
| **Plate data** | Plate logs purged after configurable window unless linked to an incident |

---

## New File / Folder Structure

```
PRJ/
├── multi_detect.py                    ← E1: Multi-cam entry point
├── configs/
│   ├── cameras.yaml                   ← E1: Camera registry
│   └── identity.yaml                  ← E2: Face ID thresholds
├── src/
│   ├── stream/
│   │   ├── camera_worker.py           ← E1: Per-cam thread
│   │   └── inference_server.py        ← E1: Shared GPU batch inference
│   ├── identity/
│   │   ├── enroll_faces.py            ← E2: ID card DB builder
│   │   └── face_recognizer.py         ← E2: SSIM + FAISS matcher
│   ├── traffic/
│   │   ├── plate_reader.py            ← E3: LPR (EasyOCR)
│   │   ├── traffic_event_classifier.py← E3: Traffic event fusion
│   │   └── wanted_check.py            ← E3: Wanted DB lookup
│   └── alerts/
│       ├── alert_builder.py           ← E2/E3: Enriched alert payload
│       ├── alert_pipeline.py          ← E1–E4: Central alert router
│       └── firebase_dispatcher.py     ← E4: FCM push + Firestore write
├── data/
│   └── face_db/
│       ├── school_index.faiss         ← E2: FAISS face index
│       └── school_metadata.json       ← E2: Student/staff records
├── web/
│   ├── map_view.js                    ← E3: City map (Leaflet)
│   └── admin_zones.html               ← E3: Zone management UI
└── police_app/                        ← E4: Flutter app
    └── lib/
        ├── screens/
        │   ├── home.dart              ← Alert feed
        │   ├── incident_detail.dart   ← Clip + map + metadata
        │   └── settings.dart          ← Zone prefs
        └── services/
            ├── fcm_service.dart       ← Push notification handler
            └── auth_service.dart      ← Firebase Auth
```

---

## Summary Checklist

- [ ] **E1**: `CameraWorker` + `InferenceServer` + `multi_detect.py` + `cameras.yaml`
- [ ] **E2**: `enroll_faces.py` + FAISS DB + `face_recognizer.py` (SSIM + cosine) + alert enrichment
- [ ] **E3**: `plate_reader.py` (EasyOCR) + `traffic_event_classifier.py` + `wanted_check.py` + map view
- [ ] **E4**: Firebase setup + `firebase_dispatcher.py` + Flutter police app (Feed + Detail + Map + FCM)

---

*Document generated for VisionGuard v2.0 expansion — builds on the existing R(2+1)D-18 prototype.*
