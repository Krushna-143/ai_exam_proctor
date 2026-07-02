# AI-Powered Classroom Cheating Detection System

> Real-time exam proctoring using a single camera with computer vision, deep learning, and multi-student tracking.

![Python](https://img.shields.io/badge/Python-3.9+-blue) ![Flask](https://img.shields.io/badge/Flask-3.0-green) ![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple) ![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-orange)

---

## 📋 Overview

This system detects cheating behaviour during examinations using:

| Module | Technology | Purpose |
|--------|-----------|---------|
| **Head Pose Detection** | MediaPipe Face Mesh + solvePnP | Tracks yaw/pitch/roll angles |
| **Object Detection** | YOLOv8 (PyTorch) | Detects phones, books, papers |
| **Multi-Student Tracking** | Deep SORT | Persistent student identity tracking |
| **Risk Scoring** | Weighted composite formula | 0.0–1.0 risk score with severity levels |
| **Analytics Dashboard** | HTML5 + Chart.js | Live video feed, risk gauge, timeline |

---

## 🏗 Project Structure

```
ai_exam_proctor/
├── backend/
│   ├── app.py                    # Flask REST API server
│   ├── config.py                 # Central configuration
│   ├── models/
│   │   ├── head_pose.py          # MediaPipe head pose detection
│   │   └── object_detector.py    # YOLOv8 object detection
│   ├── tracking/
│   │   └── tracker.py            # Deep SORT multi-student tracker
│   ├── scoring/
│   │   └── risk_scorer.py        # Weighted risk scoring engine
│   ├── reports/
│   │   └── report_generator.py   # JSON report generation
│   ├── training/
│   │   ├── train_head_pose.py    # Head pose classifier training
│   │   ├── train_object_detector.py  # YOLOv8 fine-tuning
│   │   └── evaluate_models.py    # Model evaluation
│   └── utils/
│       ├── video_processor.py    # Frame processing pipeline
│       └── visualization.py      # Drawing overlays
├── frontend/
│   ├── index.html                # Landing page
│   ├── dashboard.html            # Analytics dashboard
│   ├── css/
│   │   ├── styles.css            # Global styles
│   │   └── dashboard.css         # Dashboard styles
│   └── js/
│       ├── app.js                # Landing page logic
│       └── dashboard.js          # Dashboard logic
├── datasets/
│   ├── generate_head_pose_dataset.py
│   ├── prepare_object_dataset.py
│   └── generate_behavior_dataset.py
├── models/                       # Trained model weights
├── docs/
│   └── project_report.md         # Full academic documentation
└── README.md
```

---

## ⚡ Quick Start

### 1. Prerequisites

- Python 3.9+ (3.10 recommended)
- pip or conda
- Webcam (optional, for live detection)

### 2. Setup Environment

```bash
# Clone/navigate to project
cd ai_exam_proctor

# Create virtual environment
python -m venv venv
source venv/bin/activate   # macOS/Linux
# venv\Scripts\activate    # Windows

# Install dependencies
pip install -r backend/requirements.txt
```

**Conda alternative:**
```bash
conda create -n examproctor python=3.10 -y
conda activate examproctor
pip install -r backend/requirements.txt
```

### 3. Generate Datasets (Optional)

```bash
# Head pose dataset (synthetic)
python datasets/generate_head_pose_dataset.py --mode synthetic --samples 2000

# Object detection dataset
python datasets/prepare_object_dataset.py --mode synthetic --num-images 500

# Behavior dataset
python datasets/generate_behavior_dataset.py --students 20 --duration 3600
```

### 4. Train Models (Optional)

```bash
# Train head pose classifier
python backend/training/train_head_pose.py

# Train YOLOv8 object detector (requires generated dataset)
python backend/training/train_object_detector.py --epochs 50

# Evaluate all models
python backend/training/evaluate_models.py
```

### 5. Run the Application

```bash
# Start the backend server
python backend/app.py
```

Then open your browser:
- **Landing Page:** http://localhost:5000/app
- **Dashboard:** http://localhost:5000/app/dashboard

### 6. Usage

1. Open the **Dashboard** in your browser.
2. Click **▶ Start Exam** to begin webcam-based proctoring.
3. The system will detect faces, objects, and compute risk scores.
4. Click **⬛ Stop** to end the session and generate a report.
5. Download the JSON report from the **Reports** panel.

You can also upload a pre-recorded video from the landing page.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/start_exam` | Start a proctoring session |
| `POST` | `/api/stop_exam` | Stop session & generate report |
| `POST` | `/api/upload_video` | Upload video for processing |
| `GET`  | `/api/video_feed` | MJPEG video stream |
| `GET`  | `/api/get_live_stats` | Real-time session statistics |
| `GET`  | `/api/get_report` | List or retrieve reports |

---

## 📊 Risk Scoring Formula

```
Risk Score = 0.35 × head_pose + 0.30 × object + 0.20 × movement + 0.15 × interaction
```

| Severity | Score Range | Color |
|----------|-----------|-------|
| Normal   | 0.0 – 0.3 | 🟢 Green |
| Low      | 0.3 – 0.5 | 🟡 Yellow |
| Medium   | 0.5 – 0.7 | 🟠 Orange |
| High     | 0.7 – 1.0 | 🔴 Red |

---

## 🖥 System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **CPU** | Intel i5 / M1 | Intel i7 / M2 |
| **RAM** | 8 GB | 16 GB |
| **GPU** | None (CPU mode) | NVIDIA GTX 1060+ |
| **Python** | 3.9 | 3.10 |
| **Storage** | 2 GB | 5 GB |

**Performance:** 20–30 FPS on CPU, 60+ FPS on GPU with CUDA.

---

## 📝 License

This project is developed for academic research and educational purposes.
