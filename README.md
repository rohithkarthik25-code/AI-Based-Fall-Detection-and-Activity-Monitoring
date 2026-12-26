# AegisMotion AI — Real-Time Fall Detection, Activity Monitoring & 3D Biomechanical Telemetry

**YOLOv8 + ByteTrack + MediaPipe 3D Pose Estimation with Biomechanical Scoring, Synthetic Media Defense, Supabase Cloud Incident Ledger & Interactive Three.js Viewport**

[![CI](https://github.com/rohithkarthik25-code/AI-Based-Fall-Detection-and-Activity-Monitoring/actions/workflows/ci.yml/badge.svg)](https://github.com/rohithkarthik25-code/AI-Based-Fall-Detection-and-Activity-Monitoring/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose%20Landmarker-red)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket%20%2B%20MJPEG-009688)
![Three.js](https://img.shields.io/badge/Three.js-WebGL-black)
![Supabase](https://img.shields.io/badge/Supabase-Postgres%20%2B%20RLS%20%2B%20Auth-3ECF8E)

A real-time, CPU-optimized computer vision and ambient-safety platform engineered for elderly care and independent living. It ingests live camera or recorded video streams via a zero-buffer-lag capture thread, tracks multiple subjects with YOLOv8n + ByteTrack, extracts 33 metric 3D skeleton landmarks, classifies daily activities (ADL), scores 14 biomechanical signals through a temporal state machine, verifies video authenticity against synthetic/AI-generated media, streams real-time telemetry to a Three.js WebGL dashboard, and dispatches idempotent email alerts backed by Supabase PostgreSQL, Row-Level Security (RLS), and Storage.

![Pipeline Architecture](assets/pipeline_architecture.png)

![Demo Strip](assets/demo_strip.png)

---

## ✨ Key Engineering Capabilities

### 1. 🦿 Multi-Person Fall Detection & Biomechanical Scoring
- **Multi-Person Tracking:** YOLOv8 Nano (`yolov8n.pt`) + ByteTrack with adaptive confidence thresholds (`0.35` normal, `0.30` post-recovery, `0.25` active fall) and persistent per-person state.
- **14-Signal Biomechanical Scorer (`src/core/weighted_scoring.py`):** Combines torso angle, hip/head velocity, vertical height drop, bounding-box aspect ratio, persistence, height collapse, width expansion, shoulder-hip separation, bilateral asymmetry, knee collapse, post-impact stillness, 3D torso tilt, angular velocity, and upward recovery suppression into a continuous fall probability with `MILD` / `MODERATE` / `SEVERE` grading.
- **Temporal State Machine (`src/core/temporal_state_machine.py`):** 8-frame confirmation window (plus immediate override above `0.55`) and dual-path reset (20-frame normal cooldown or 5-frame upright geometry reset) to suppress bending and sitting false positives.
- **Zero-Latency Capture (`ZeroLatencyWebcamReader`):** Dedicated daemon thread continuously drains OpenCV's camera buffer so downstream inference always processes the freshest frame.

### 2. 🚶 Continuous Activity Recognition (ADL)
- Real-time classification across **`STANDING`**, **`SITTING`**, **`WALKING`**, **`BENDING`**, **`LYING DOWN`**, and **`FALLEN`** using 3D/2D joint angles and motion vectors.
- Tracks per-session activity durations, posture transition counts, and sedentary risk indicators in the dashboard HUD and analytics view.

### 3. 🛡️ Synthetic / AI-Generated Video Defense
- **`src/core/ai_video_detector.py`:** Multi-modal authenticity check combining 2D FFT spectral checkerboard ratio, spectral slope, Laplacian texture variance, optical flow motion coherence, Newtonian gravitational acceleration consistency, and skeletal bone-length rigidity checks (`REAL`, `AI/FAKE`, `INCONCLUSIVE`).

### 4. 🌐 Interactive 3D Skeleton Visualization (Desktop & Browser)
- **WebGL Dashboard (`frontend/`):** FastAPI MJPEG video stream (`/video_feed`) paired with a low-latency WebSocket (`/ws/telemetry`) driving a Three.js 3D metric skeleton viewport.
- **Desktop OpenCV 3D Viewport (`src/visualization/visualizer_3d.py`):** Interactive 3D perspective projection with mouse orbit/zoom and keyboard view presets (`f` Front, `s` Side, `t` Top, `i`/`r` Isometric, `+`/`-` Zoom, `q` Quit).

### 5. ☁️ Cloud Incident Ledger, Auth & Hardened Email Alerting
- **Two-Phase Local Audio Alarm (`src/alerts/alarm_system.py`):** Soft alert on confirmation escalating to a continuous high-pitch alarm after sustained ground time.
- **Supabase Integration (`supabase/` & `src/alerts/supabase_dispatcher.py`):** Google OAuth login, PostgreSQL incident table with RLS policies, role management (`user_roles`, admin console, account suspension), snapshot uploads to Storage, and Edge Function trigger (`supabase/functions/notify-fall`).
- **Idempotent & SSRF-Safe Email Dispatch (`src/alerts/email_alert_service.py` & `frontend/api/alerts/send-email.js`):**
  - Verifies caller JWT server-side via Supabase Auth (`/auth/v1/user`).
  - Executes an **atomic DB claim** (`email_status = 'CLAIMED'` with 2-minute lock recovery) so concurrent triggers never send duplicate emails.
  - Enforces strict UUID `.jpg` regex validation on snapshot URLs before fetching bytes from the Supabase Storage API (preventing SSRF).
- **API Hardening (`src/web/web_server.py`):** Explicit `ALLOWED_ORIGINS` CORS policy (no wildcard `*` with credentials) and strict `/api/source` path-traversal validation restricted to webcam indices `0–15` or clips in `Demo Videos/`.

---

## 🏗️ System Architecture

```text
[Camera / Video Stream] ─▶ [ZeroLatencyWebcamReader] ─▶ [YOLOv8n + ByteTrack] ─▶ [MediaPipe Pose (2D + 3D World)]
                                                                                          │
        ┌─────────────────────────────┬──────────────────────────┬────────────────────────┴──────────────────────┐
        ▼                             ▼                          ▼                                               ▼
[Biomechanical Features]     [Activity Monitor]       [AI Video Defense]                         [FastAPI + WebSocket / HUD]
  - 14-Signal Scorer           - Standing / Sitting     - 2D FFT Spectral Check                    - Three.js 3D Viewport
  - 8-Frame State Machine      - Walking / Bending      - Newtonian Gravity / Rigidity             - MJPEG Stream + Telemetry
  - Severity Classification    - Lying / Fallen                                                    - Supabase Cloud + SMTP
```

| Layer | Module Location | Responsibility |
|---|---|---|
| **Detection & Tracking** | `src/core/yolo_detector.py`, `src/core/person_tracker.py` | Person detection, ByteTrack IDs, persistent per-person state |
| **Pose Estimation** | `src/core/pose_estimator.py` | 33-point 2D pixel landmarks and metric 3D world landmarks |
| **Feature & Scoring** | `src/core/feature_extractor.py`, `src/core/weighted_scoring.py` | Biomechanical signal extraction, weighted fall probability, severity |
| **State Machine & ADL** | `src/core/temporal_state_machine.py`, `src/core/activity_monitor.py` | Multi-frame confirmation, geometry reset, ADL duration analytics |
| **Synthetic Media Defense** | `src/core/ai_video_detector.py` | 2D FFT spectral, optical flow, and Newtonian kinematic verification |
| **3D & HUD Rendering** | `src/visualization/visualizer_3d.py`, `src/visualization/dashboard.py` | OpenCV 3D orbit projection and HUD overlays |
| **Web Gateway** | `src/web/web_server.py`, `src/web/web_pipeline.py`, `web_server.py` | FastAPI REST/WebSocket server, MJPEG streaming, hardened source switching |
| **Alerts & Cloud Ledger** | `src/alerts/alarm_system.py`, `src/alerts/alert_dispatcher.py`, `src/alerts/email_alert_service.py`, `src/alerts/supabase_dispatcher.py`, `src/alerts/fall_logger.py` | Audio alarms, SMTP alerts, JWT/SSRF-safe email claiming, CSV & Supabase sync |
| **Frontend & Serverless** | `frontend/`, `frontend/api/alerts/send-email.js`, `supabase/` | Three.js WebGL dashboard, Vercel serverless email handler, SQL migrations & RLS |
| **Profiling & Benchmarks** | `src/utils/pipeline_profiler.py`, `src/utils/benchmark_configurations.py`, `scripts/simple_eval.py` | Per-stage latency profiling and URFD evaluation |

---

## 📊 Benchmark Results (UR Fall Detection Dataset)

Evaluated on the **UR Fall Detection Dataset (URFD)** (30 fall clips + 30 ADL clips):

| Metric | Value |
|---|---|
| **Sensitivity (Recall)** | **93.33%** |
| **Precision** | 80.00% |
| **F1 Score** | **86.15%** |
| **Accuracy** | 85.00% |
| **Specificity** | 76.67% |
| **False Alarm Rate** | 23.33% |
| **Throughput** | 25–30 FPS (CPU-only laptop) |

| | Predicted: FALL | Predicted: NO FALL |
|---|---|---|
| **Actual: FALL** | TP = 28 | FN = 2 |
| **Actual: NO FALL** | FP = 7 | TN = 23 |

> The scorer intentionally prioritizes sensitivity over precision because missed falls carry far higher clinical risk than transient alerts. Stage-level profiling (`PipelineProfiler`) also identifies YOLOv8 CPU inference as the primary latency contributor (~91% of frame time), making ONNX/OpenVINO export the clearest path for further throughput gains.

---

## 📦 Project Structure

```text
AI-Based-Fall-Detection-and-Activity-Monitoring/
├── .github/workflows/ci.yml        # GitHub Actions: Ruff lint, unittest matrix (3.10/3.11), Docker build
├── Dockerfile                      # CPU-optimized container image
├── docker-compose.yml              # One-command local web dashboard container
├── pyproject.toml                  # Package metadata, Ruff config, pytest options
├── requirements.txt                # Runtime dependencies
├── requirements-dev.txt            # Testing, linting, and presentation tooling
├── .env.example                    # Environment variable template (CORS, Supabase, SMTP)
├── main.py                         # Desktop CLI & OpenCV dual-panel entrypoint
├── web_server.py                   # Backward-compatible root launcher for src/web/web_server.py
├── src/
│   ├── core/                       # Detection, tracking, pose, features, scoring, ADL, AI defense
│   ├── web/                        # Canonical FastAPI server (web_server.py) & async pipeline
│   ├── alerts/                     # Audio alarm, SMTP dispatcher, Supabase sync, email claim service
│   ├── visualization/              # OpenCV HUD & 3D skeleton renderer
│   └── utils/                      # PipelineProfiler & ablation benchmarks
├── frontend/                       # Three.js WebGL UI + Vercel config & serverless email endpoint
├── supabase/                       # Postgres schema migrations, RLS tests & notify-fall Edge Function
├── tests/                          # Automated unit & integration test suite (132 tests)
├── Demo Videos/                    # Included sample clips for immediate out-of-the-box testing
├── assets/                         # Architecture & demo diagrams
└── docs/                           # Technical documentation and project reports
```

---

## 🚀 Getting Started

### Option 1: Docker Compose (Fastest)

```bash
cp .env.example .env   # Optional: edit for live Supabase/SMTP; runs in safe local mode by default
docker compose up --build
```
Open **http://localhost:8000** in your browser.

### Option 2: Local Python Environment

```bash
git clone https://github.com/rohithkarthik25-code/AI-Based-Fall-Detection-and-Activity-Monitoring.git
cd AI-Based-Fall-Detection-and-Activity-Monitoring

python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

#### Launch WebGL Dashboard (FastAPI + Three.js)
```bash
# Default demo clip or webcam (--source 0)
python -m src.web.web_server --source "Demo Videos/Old_man_falling_from_chair_cd1e196a.mp4"
# Or via root launcher:
python web_server.py --source 0
```
Open **http://localhost:8000** (landing portal) or **http://localhost:8000/dashboard**.

#### Launch Desktop Dual-Panel GUI (OpenCV)
```bash
# Run with default demo clip
python main.py

# Run with live webcam or headless video export
python main.py --source 0
python main.py --source "Demo Videos/new_human_falling.mp4" --no-display --output result_3d.mp4
```

---

## 🧪 Verification & Testing

Run the full automated unit & integration test suite (covering 3D math/projection, temporal state machine, multi-person tracking, ADL classification, synthetic video defense, FastAPI/WebSocket endpoints, CORS & source validation, and JWT/SSRF email alert security):

```bash
python -m unittest discover -s tests -p "test_*.py"
```

Run linter checks:
```bash
pip install -r requirements-dev.txt
ruff check src tests web_server.py main.py
```

---

## 🛠️ Tech Stack

Python 3.10+ · FastAPI · Uvicorn · Three.js WebGL · OpenCV · Ultralytics YOLOv8 · ByteTrack · MediaPipe Pose Landmarker · NumPy · SciPy · Supabase (PostgreSQL, RLS, Auth, Storage, Edge Functions) · Vercel · Docker · GitHub Actions
