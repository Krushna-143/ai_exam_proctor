"""
Central Configuration for AI Exam Cheating Detection System
"""

import os

# Load .env file if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

# ─── Base Paths ───────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATASETS_DIR = os.path.join(PROJECT_ROOT, "datasets")
REPORTS_DIR = os.path.join(BASE_DIR, "reports", "generated")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")

# Create directories if they don't exist
for d in [MODELS_DIR, DATASETS_DIR, REPORTS_DIR, UPLOADS_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── Head Pose Detection ─────────────────────────────────────
HEAD_POSE = {
    "yaw_threshold": 25,        # degrees – left/right (25° catches moderate sideways looks)
    "pitch_threshold": 30,      # degrees – up/down (30° catches looking at neighbor's paper)
    "extreme_pitch_threshold": 40,  # degrees – extreme downward = suspicious (hidden phone/notes)
    "roll_threshold": 30,       # degrees – tilt
    "min_detection_confidence": 0.4,  # lowered to detect distant faces
    "min_tracking_confidence": 0.4,
    "lookaway_duration_threshold": 3.0,  # seconds before flagging
    "score_dead_zone": 15,      # degrees — head angles below this produce zero score
}

# ─── Object Detection ────────────────────────────────────────
OBJECT_DETECTION = {
    "model_path": os.path.join(MODELS_DIR, "object_detector_best.pt"),
    "confidence_threshold": 0.22,   # balanced — catches real phones (30%+) while filtering desk noise
    "iou_threshold": 0.5,
    "target_classes": {
        "cell phone": "phone",
        "book": "book",
    },
    "coco_class_ids": [67, 73],   # cell phone=67, book=73
    "img_size": 800,              # higher resolution = better small phone/book detection
}

# ─── Tracking ─────────────────────────────────────────────────
TRACKING = {
    "max_age": 3,          # delete track after 3 detection frames without match (~0.5s live, ~0.2s upload)
    "n_init": 1,           # confirm track on first detection (ghost filtering handles false positives)
    "max_iou_distance": 0.6,  # balanced matching — not too loose, not too strict
    "max_cosine_distance": 0.3,
    "nn_budget": 100,
}

# ─── Risk Scoring ─────────────────────────────────────────────
SCORING = {
    "weights": {
        "head_pose":      0.25,   # instantaneous head angle
        "object":         0.35,   # phone/book detection (strongest single evidence)
        "movement":       0.05,   # body movement (minor signal)
        "interaction":    0.15,   # proximity to other students
        "behavior_time":  0.20,   # accumulated time in suspicious behaviors (boosted)
    },
    "severity_levels": {
        "normal":  (0.0, 0.30),   # 0-30% = normal
        "low":     (0.30, 0.50),  # 30-50% = low concern
        "medium":  (0.50, 0.70),  # 50-70% = medium concern
        "high":    (0.70, 1.0),   # 70-100% = high risk
    },
    "temporal_window": 30,       # faster response — 30 frames (~1s at 30fps)
    "decay_factor": 0.85,        # faster decay — recent scores matter more
    "violation_threshold": 0.45, # alert threshold lowered to 45%
}

# ─── Video / Camera ──────────────────────────────────────────
VIDEO = {
    "default_camera":0 ,
    "frame_width": 1280,
    "frame_height": 720,
    "fps": 30,
    "codec": "MJPG",
    "allowed_extensions": {"mp4", "avi", "mov", "mkv", "webm"},
}

# ─── Flask App ────────────────────────────────────────────────
FLASK = {
    "host": "0.0.0.0",
    "port": 5001,
    "debug": True,
    "secret_key": os.environ.get("FLASK_SECRET_KEY", "cheating-detection-secret-key-2024"),
}

# ─── Email / SMTP ─────────────────────────────────────────────
EMAIL = {
    "smtp_server": os.environ.get("SMTP_SERVER", "smtp.gmail.com"),
    "smtp_port": int(os.environ.get("SMTP_PORT", "587")),
    "sender_email": os.environ.get("SENDER_EMAIL", "aiexamproctorcutm@gmail.com"),
    "sender_password": os.environ.get("SENDER_PASSWORD", ""),
    "admin_email": os.environ.get("ADMIN_EMAIL", "aiexamproctorcutm@gmail.com"),
}
