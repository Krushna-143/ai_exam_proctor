"""
AI Exam Cheating Detection System — Flask Backend
Provides REST API endpoints for exam proctoring.
Supports: live webcam monitoring AND offline video upload processing.
"""

import os
import sys
import json
import time
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, request, jsonify, send_from_directory
from flask_cors import CORS

# Ensure backend package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.config import FLASK, VIDEO, UPLOADS_DIR, REPORTS_DIR, EMAIL
from backend.utils.video_processor import VideoProcessor
from backend.utils.visualization import draw_detections, draw_status_bar
from backend.database import db, User, ExamSession, SessionReport, SessionVideo, Camera
from backend.camera_manager import CameraManager, CameraStream
from backend.services.email_service import (
    generate_otp, verify_otp, send_otp_email, send_cheating_alert,
)
import jwt
from functools import wraps
from flask_socketio import SocketIO, emit

# ─── Flask App ────────────────────────────────────────────────
app = Flask(__name__, static_folder=None)
CORS(app)

# ─── Database Setup ───────────────────────────────────────────
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exam_proctor.db")
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{DB_PATH}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["SECRET_KEY"] = FLASK.get("secret_key", "dev-secret")

db.init_app(app)

# ─── SocketIO (real-time alerts) ──────────────────────────────
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

with app.app_context():
    db.create_all()

# ─── Global State ─────────────────────────────────────────────
cam_manager = CameraManager()

# Alert cooldown per student (avoid spamming)
_alert_cooldown: dict[int, float] = {}
_ALERT_COOLDOWN_SECS = 10.0

# Upload processing state
_upload_jobs: dict[str, dict] = {}  # session_id → {status, progress, ...}

PROCESSED_DIR = os.path.join(UPLOADS_DIR, "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════
# HEALTH CHECK
# ═══════════════════════════════════════════════════════════════

@app.route("/api/health")
def health_check():
    """Health check endpoint for Colab/monitoring."""
    import torch
    device = "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"
    return jsonify({"status": "ok", "device": device})


# ═══════════════════════════════════════════════════════════════
# MULTI-CAMERA FRAME GENERATOR
# ═══════════════════════════════════════════════════════════════

def _generate_camera_frames(stream: CameraStream):
    """Generator that yields MJPEG frames for a specific camera stream."""
    while True:
        frame = stream.read_frame()
        if frame is None:
            break

        # Process frame if session is running
        if stream.processor.is_running:
            try:
                results = stream.processor.process_frame(frame)

                frame = draw_detections(
                    frame,
                    results.get("faces", []),
                    results.get("objects", []),
                    results.get("tracked_students", []),
                    results.get("risk_scores", []),
                    teachers=results.get("teachers", []),
                )
                frame = draw_status_bar(
                    frame,
                    results.get("fps", 0),
                    results.get("frame_number", 0),
                    stream.processor.session_id,
                    len(results.get("tracked_students", [])),
                )

                # Record annotated frame
                if stream.writer is not None:
                    stream.writer.write(frame)

                # ── WebSocket: emit real-time alerts + Email alerts ──
                try:
                    now = time.time()
                    risk_scores = results.get("risk_scores", [])
                    tracked = results.get("tracked_students", [])

                    for risk in risk_scores:
                        sid = risk.get("student_id", 0)
                        smoothed = risk.get("smoothed_score", 0)
                        if smoothed >= 0.45:
                            last_alert = _alert_cooldown.get(sid, 0)
                            if now - last_alert >= _ALERT_COOLDOWN_SECS:
                                _alert_cooldown[sid] = now
                                behavior = ""
                                for t in tracked:
                                    if t.get("track_id") == sid:
                                        behavior = t.get("behavior", "Unknown")
                                        break

                                print(f"  🚨 ALERT [{stream.camera_name}]: Student {sid} risk={smoothed:.0%} behavior={behavior}")

                                socketio.emit("risk_alert", {
                                    "student_id": sid,
                                    "risk_score": round(smoothed, 4),
                                    "severity": risk.get("severity", "high"),
                                    "behavior": behavior,
                                    "camera_name": stream.camera_name,
                                    "camera_id": stream.camera_id,
                                    "timestamp": datetime.now().strftime("%I:%M:%S %p"),
                                })

                                # ── Email cheating alert with screenshot ──
                                try:
                                    proc = stream.processor
                                    if not hasattr(proc, 'evidence_dir') or not proc.evidence_dir:
                                        evidence_base = os.path.join(
                                            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                            "uploads", "evidence"
                                        )
                                        proc.evidence_dir = os.path.join(evidence_base, proc.session_id or "live")
                                        os.makedirs(proc.evidence_dir, exist_ok=True)

                                    screenshot = ""
                                    try:
                                        evidence_frame = frame.copy()
                                        for t in tracked:
                                            if t.get("track_id") == sid:
                                                bx, by, bw, bh = t.get("bbox", (0, 0, 0, 0))
                                                cv2.rectangle(evidence_frame, (bx, by), (bx + bw, by + bh), (0, 0, 255), 3)
                                                lbl = f"Student {sid} | Risk: {smoothed:.0%} | {behavior}"
                                                cv2.putText(evidence_frame, lbl, (bx, by - 10),
                                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                                                break
                                        fname = f"alert_student{sid}_{int(now)}.jpg"
                                        screenshot = os.path.join(proc.evidence_dir, fname)
                                        cv2.imwrite(screenshot, evidence_frame)

                                        if hasattr(proc, 'evidence_files'):
                                            proc.evidence_files.append({
                                                "path": screenshot,
                                                "filename": fname,
                                                "student_id": sid,
                                                "risk_score": round(smoothed, 4),
                                                "behavior": behavior,
                                                "frame": results.get("frame_number", 0),
                                                "timestamp": round(now - (proc._session_start if hasattr(proc, '_session_start') else now), 2),
                                            })
                                    except Exception as e:
                                        print(f"  ⚠️ Screenshot save failed: {e}")

                                    alert_emails = []
                                    with app.app_context():
                                        try:
                                            admins = User.query.filter_by(role="admin").all()
                                            alert_emails += [u.email for u in admins if u.email]
                                        except Exception:
                                            pass
                                        try:
                                            teachers = User.query.filter_by(role="teacher").all()
                                            alert_emails += [t.email for t in teachers if t.email]
                                        except Exception:
                                            pass

                                    if EMAIL.get("admin_email"):
                                        alert_emails.append(EMAIL["admin_email"])
                                    alert_emails = list(set(alert_emails))

                                    if alert_emails and screenshot:
                                        send_cheating_alert(
                                            student_id=sid,
                                            risk_score=smoothed,
                                            behavior=behavior,
                                            screenshot_path=screenshot,
                                            session_id=proc.session_id or "unknown",
                                            recipient_emails=alert_emails,
                                        )
                                except Exception as e:
                                    print(f"  ⚠️ Email alert error: {e}")

                    # Periodic stats push (every 15 frames)
                    if results.get("frame_number", 0) % 15 == 0:
                        all_stats = cam_manager.get_live_stats()
                        socketio.emit("stats_update", all_stats)
                except Exception as e:
                    print(f"  ⚠️ Alert block error: {e}")

            except Exception:
                import traceback
                traceback.print_exc()

        # Encode and yield
        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 55])
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
        )


# ═══════════════════════════════════════════════════════════════
# BACKGROUND VIDEO PROCESSING
# ═══════════════════════════════════════════════════════════════

def _process_video_background(
    session_id: str,
    input_path: str,
    original_name: str,
):
    """
    Process an uploaded video fully in the background.
    Saves annotated output video and generates report.
    """
    job = _upload_jobs[session_id]
    job["status"] = "processing"

    # Create a dedicated processor for this job
    proc = VideoProcessor(process_every_n=2)  # faster for offline
    proc.start_session()
    # Override session id to match
    proc.session_id = session_id

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        job["status"] = "error"
        job["error"] = "Could not open video file"
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    job["total_frames"] = total_frames
    job["processed_frames"] = 0

    # Output video — sanitize filename (remove emojis, spaces, special chars)
    import re
    base_name = os.path.splitext(os.path.basename(original_name))[0]
    safe_name = re.sub(r'[^a-zA-Z0-9]', '_', base_name)  # only keep alphanumeric
    safe_name = re.sub(r'_+', '_', safe_name).strip('_')[:50]  # collapse underscores, limit length
    output_filename = f"detected_{session_id}_{safe_name}.mp4"
    output_path = os.path.join(PROCESSED_DIR, output_filename)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, min(fps_in, 30), (w, h))

    frame_idx = 0
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            results = proc.process_frame(frame)

            # Draw annotations on frame
            annotated = draw_detections(
                frame.copy(),
                results.get("faces", []),
                results.get("objects", []),
                results.get("tracked_students", []),
                results.get("risk_scores", []),
                teachers=results.get("teachers", []),
            )
            annotated = draw_status_bar(
                annotated,
                results.get("fps", 0),
                results.get("frame_number", 0),
                session_id,
                len(results.get("tracked_students", [])),
            )

            writer.write(annotated)

            job["processed_frames"] = frame_idx
            if total_frames > 0:
                job["progress"] = round(frame_idx / total_frames * 100, 1)

    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        return
    finally:
        cap.release()
        writer.release()

    elapsed = time.time() - start_time
    avg_fps = frame_idx / elapsed if elapsed > 0 else 0

    # Apply post-processing cleanup (same as stop_session does for live)
    proc._merge_fragmented_ids()
    proc._remap_ids_to_sequential()

    # Generate report (with evidence files for PDF)
    report = proc.report_generator.generate_session_report(
        session_id=session_id,
        student_summaries=proc.risk_scorer.get_all_summaries(behavior_time=proc.behavior_time),
        total_frames=frame_idx,
        fps=avg_fps,
        exam_duration=elapsed,
        behavior_time=proc.behavior_time,
        evidence_files=proc.evidence_files,
    )

    # Save to database within app context
    with app.app_context():
        session = ExamSession.query.filter_by(session_id=session_id).first()
        if session:
            session.ended_at = datetime.now(timezone.utc)
            session.duration = round(elapsed, 2)
            session.total_frames = frame_idx
            session.avg_fps = round(avg_fps, 2)
            session.total_students = report["summary"]["total_students_tracked"]
            session.flagged_students = report["summary"]["students_flagged"]
            session.overall_risk = report["summary"]["overall_risk_level"]
            session.status = "completed"

            report_record = SessionReport(
                session_id=session_id,
                report_json=json.dumps(report, default=str),
                file_path=report.get("_saved_to"),
            )
            db.session.add(report_record)
            db.session.commit()

    job["status"] = "completed"
    job["output_video"] = output_filename
    job["output_path"] = output_path
    job["report_file"] = report.get("_saved_to")
    job["pdf_report"] = report.get("_pdf_report")
    job["progress"] = 100
    print(f"  ✅ Video processing complete: {output_filename}, {frame_idx} frames in {elapsed:.1f}s")
    if proc.evidence_files:
        print(f"  📸 {len(proc.evidence_files)} evidence screenshots captured")


# ═══════════════════════════════════════════════════════════════
# API ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@app.route("/")
def index():
    """Serve a simple status page."""
    return jsonify({
        "service": "AI Exam Cheating Detection System",
        "version": "3.0.0",
        "status": "running",
    })


# ─── JWT Helper ───────────────────────────────────────────────

def token_required(f):
    """Decorator for protected routes."""
    @wraps(f)
    def decorated(*args, **kwargs):
        token = None
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]

        if not token:
            return jsonify({"error": "Token is missing"}), 401

        try:
            data = jwt.decode(token, app.config["SECRET_KEY"], algorithms=["HS256"])
            current_user = User.query.get(data["user_id"])
            if not current_user:
                return jsonify({"error": "User not found"}), 401
        except jwt.ExpiredSignatureError:
            return jsonify({"error": "Token expired"}), 401
        except jwt.InvalidTokenError:
            return jsonify({"error": "Invalid token"}), 401

        return f(current_user, *args, **kwargs)
    return decorated


# ═══════════════════════════════════════════════════════════════
# AUTH ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@app.route("/api/auth/send-otp", methods=["POST"])
def send_otp():
    """Step 1: Validate signup data and send OTP to email."""
    data = request.get_json(silent=True) or {}

    username = data.get("username", "").strip()
    email = data.get("email", "").strip()
    password = data.get("password", "")
    name = data.get("name", "").strip()
    role = data.get("role", "teacher")

    if not username or not email or not password:
        return jsonify({"error": "Username, email, and password are required"}), 400

    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters"}), 400

    if role not in ("admin", "teacher"):
        role = "teacher"

    if User.query.filter_by(username=username).first():
        return jsonify({"error": "Username already exists"}), 409

    if User.query.filter_by(email=email).first():
        return jsonify({"error": "Email already registered"}), 409

    # Generate OTP and store signup data
    otp = generate_otp(email, {
        "username": username, "email": email,
        "password": password, "name": name or username, "role": role,
    })
    email_sent = send_otp_email(email, otp)

    # If email failed to send (e.g. SMTP blocked on Colab), return OTP as fallback
    if email_sent:
        response = {"message": f"OTP sent to {email}. Check your inbox!", "email": email}
    else:
        response = {
            "message": "Email could not be sent. Use the OTP shown below.",
            "email": email,
            "otp": otp,
        }

    return jsonify(response), 200


@app.route("/api/auth/verify-otp", methods=["POST"])
def verify_otp_endpoint():
    """Step 2: Verify OTP and create user account."""
    data = request.get_json(silent=True) or {}
    email = data.get("email", "").strip()
    otp = data.get("otp", "").strip()

    if not email or not otp:
        return jsonify({"error": "Email and OTP are required"}), 400

    signup_data = verify_otp(email, otp)
    if not signup_data:
        return jsonify({"error": "Invalid or expired OTP"}), 400

    # Create user
    user = User(
        username=signup_data["username"],
        email=signup_data["email"],
        role=signup_data["role"],
        name=signup_data["name"],
    )
    user.set_password(signup_data["password"])
    db.session.add(user)
    db.session.commit()

    # Generate token
    token = jwt.encode(
        {"user_id": user.id, "role": user.role, "exp": datetime.now(timezone.utc).timestamp() + 86400 * 7},
        app.config["SECRET_KEY"], algorithm="HS256",
    )

    return jsonify({"token": token, "user": user.to_dict()}), 201


@app.route("/api/auth/login", methods=["POST"])
def login():
    """Login and get JWT token."""
    data = request.get_json(silent=True) or {}
    username = data.get("username", "").strip()
    password = data.get("password", "")

    if not username or not password:
        return jsonify({"error": "Username and password are required"}), 400

    user = User.query.filter_by(username=username).first()
    if not user or not user.check_password(password):
        return jsonify({"error": "Invalid credentials"}), 401

    token = jwt.encode(
        {"user_id": user.id, "role": user.role, "exp": datetime.now(timezone.utc).timestamp() + 86400 * 7},
        app.config["SECRET_KEY"], algorithm="HS256",
    )

    return jsonify({"token": token, "user": user.to_dict()})


@app.route("/api/auth/me")
def get_me():
    """Get current user from token."""
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        return jsonify({"error": "Not authenticated"}), 401

    try:
        data = jwt.decode(auth_header[7:], app.config["SECRET_KEY"], algorithms=["HS256"])
        user = User.query.get(data["user_id"])
        if not user:
            return jsonify({"error": "User not found"}), 401
        return jsonify({"user": user.to_dict()})
    except (jwt.ExpiredSignatureError, jwt.InvalidTokenError):
        return jsonify({"error": "Invalid token"}), 401


@app.route("/api/start_exam", methods=["POST"])
def start_exam():
    """Start an exam proctoring session with all active cameras."""
    if cam_manager.is_running:
        return jsonify({"error": "Session already running"}), 400

    # Get all active cameras from database
    active_cameras = Camera.query.filter_by(is_active=True).all()

    if not active_cameras:
        # Fallback: if no cameras configured, use default webcam
        data = request.get_json(silent=True) or {}
        source = data.get("camera", VIDEO["default_camera"])
        source = int(source) if str(source).isdigit() else 0
        active_cameras_list = [{"id": 0, "name": "Default Camera", "source": source}]
    else:
        active_cameras_list = [
            {"id": cam.id, "name": cam.name, "source": cam.get_source()}
            for cam in active_cameras
        ]

    results = cam_manager.start_session(active_cameras_list)

    if not cam_manager.is_running:
        return jsonify({"error": "Could not open any camera", "details": results}), 400

    # Use the first camera's session_id for the exam session record
    first_stream = list(cam_manager.streams.values())[0]
    session_id = first_stream.processor.session_id

    session = ExamSession(session_id=session_id, status="running")
    db.session.add(session)
    db.session.commit()

    return jsonify({
        "status": "started",
        "session_id": session_id,
        "cameras": results,
        "active_camera_ids": cam_manager.get_active_camera_ids(),
    })


@app.route("/api/stop_exam", methods=["POST"])
def stop_exam():
    """Stop the current exam session and generate reports for all cameras."""
    if not cam_manager.is_running:
        return jsonify({"error": "No active session"}), 400

    result = cam_manager.stop_session()
    camera_reports = result.get("reports", {})
    camera_videos = result.get("videos", {})

    # Merge reports from all cameras into one session report
    # Use the first camera's report as the primary
    merged_report = {}
    session_id = None
    for cam_id, cam_report in camera_reports.items():
        report = cam_report.get("report", {})
        if not session_id:
            session_id = cam_report.get("session_id")
            merged_report = report
        else:
            # Merge students from additional cameras
            existing_students = merged_report.get("students", [])
            new_students = report.get("students", [])
            # Prefix student IDs with camera name to avoid collisions
            for student in new_students:
                student["student_id"] = f"{cam_report['name']}_S{student.get('student_id', '?')}"
            existing_students.extend(new_students)
            merged_report["students"] = existing_students

    # Update session in database
    session = ExamSession.query.filter_by(session_id=session_id).first()
    if session:
        exam_data = merged_report.get("exam_session", {})
        summary = merged_report.get("summary", {})

        session.ended_at = datetime.now(timezone.utc)
        session.duration = exam_data.get("duration_seconds", 0)
        session.total_frames = exam_data.get("total_frames_processed", 0)
        session.avg_fps = exam_data.get("average_fps", 0)
        session.total_students = summary.get("total_students_tracked", 0)
        session.flagged_students = summary.get("students_flagged", 0)
        session.overall_risk = summary.get("overall_risk_level", "normal")
        session.status = "completed"

        report_record = SessionReport(
            session_id=session.session_id,
            report_json=json.dumps(merged_report, default=str),
            file_path=merged_report.get("_saved_to"),
        )
        db.session.add(report_record)
        db.session.commit()

    # Collect all recorded video filenames
    recorded_videos = [
        {"camera_name": v["name"], "filename": v["filename"]}
        for v in camera_videos.values()
    ]

    return jsonify({
        "status": "stopped",
        "report": merged_report,
        "recorded_videos": recorded_videos,
    })


@app.route("/api/upload_video", methods=["POST"])
def upload_video():
    """
    Upload a video file for background processing.
    Returns session_id immediately. Use /api/upload_status/<session_id>
    to poll progress. Downloads available via /api/download_processed/<filename>.
    """
    if "video" not in request.files:
        return jsonify({"error": "No video file provided"}), 400

    file = request.files["video"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    ext = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in VIDEO["allowed_extensions"]:
        return jsonify({"error": f"Unsupported format: {ext}"}), 400

    # Save uploaded file
    filename = f"{uuid.uuid4().hex[:8]}_{file.filename}"
    filepath = os.path.join(UPLOADS_DIR, filename)
    file.save(filepath)

    session_id = str(uuid.uuid4())[:8]

    # Save session to database
    session = ExamSession(session_id=session_id, status="processing")
    db.session.add(session)

    video_record = SessionVideo(
        session_id=session_id,
        filename=filename,
        original_name=file.filename,
        file_path=filepath,
    )
    db.session.add(video_record)
    db.session.commit()

    # Start background processing
    _upload_jobs[session_id] = {
        "status": "queued",
        "progress": 0,
        "total_frames": 0,
        "processed_frames": 0,
        "input_file": file.filename,
    }

    thread = threading.Thread(
        target=_process_video_background,
        args=(session_id, filepath, file.filename),
        daemon=True,
    )
    thread.start()

    return jsonify({
        "status": "processing",
        "session_id": session_id,
        "filename": filename,
        "message": "Video uploaded. Processing in background. Poll /api/upload_status/" + session_id,
    })


@app.route("/api/upload_status/<session_id>")
def upload_status(session_id):
    """Get the processing status of an uploaded video."""
    job = _upload_jobs.get(session_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404

    result = {
        "session_id": session_id,
        "status": job["status"],
        "progress": job.get("progress", 0),
        "total_frames": job.get("total_frames", 0),
        "processed_frames": job.get("processed_frames", 0),
    }

    if job["status"] == "completed":
        result["output_video"] = job.get("output_video")
        result["download_video_url"] = f"/api/download_processed/{job.get('output_video', '')}"
        # PDF report
        pdf_path = job.get("pdf_report", "")
        if pdf_path and os.path.exists(pdf_path):
            result["pdf_report"] = os.path.basename(pdf_path)
            result["download_pdf_url"] = f"/api/reports/{os.path.basename(pdf_path)}"
    elif job["status"] == "error":
        result["error"] = job.get("error", "Unknown error")

    return jsonify(result)


@app.route("/api/download_processed/<filename>")
def download_processed(filename):
    """Download a processed (annotated) video file."""
    return send_from_directory(PROCESSED_DIR, filename, as_attachment=True)


@app.route("/api/video_feed")
@app.route("/api/video_feed/<int:camera_id>")
def video_feed(camera_id=None):
    """MJPEG video stream for a specific camera (or first camera if no ID)."""
    if not cam_manager.is_running:
        return jsonify({"error": "No active session. Start an exam first."}), 400

    if camera_id is not None:
        stream = cam_manager.get_stream(camera_id)
    else:
        # Default to first camera for backward compatibility
        active_ids = cam_manager.get_active_camera_ids()
        if not active_ids:
            return jsonify({"error": "No active cameras"}), 400
        stream = cam_manager.get_stream(active_ids[0])

    if stream is None:
        return jsonify({"error": f"Camera {camera_id} not found"}), 404

    return Response(
        _generate_camera_frames(stream),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/get_live_stats")
def get_live_stats():
    """Get real-time session statistics from all cameras."""
    stats = cam_manager.get_live_stats()
    return jsonify(stats)


# ═══════════════════════════════════════════════════════════════
# CAMERA MANAGEMENT (CRUD)
# ═══════════════════════════════════════════════════════════════

@app.route("/api/cameras", methods=["GET"])
def list_cameras():
    """List all configured cameras."""
    cameras = Camera.query.order_by(Camera.id).all()
    return jsonify([cam.to_dict() for cam in cameras])


@app.route("/api/cameras", methods=["POST"])
def add_camera():
    """Add a new camera configuration."""
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "No data provided"}), 400

    name = data.get("name", "").strip()
    source_type = data.get("source_type", "").strip()
    source_url = data.get("source_url", "").strip()

    if not name or not source_type or not source_url:
        return jsonify({"error": "name, source_type, and source_url are required"}), 400
    if source_type not in ("usb", "rtsp", "http"):
        return jsonify({"error": "source_type must be 'usb', 'rtsp', or 'http'"}), 400

    camera = Camera(
        name=name,
        source_type=source_type,
        source_url=source_url,
        is_active=data.get("is_active", True),
    )
    db.session.add(camera)
    db.session.commit()

    return jsonify(camera.to_dict()), 201


@app.route("/api/cameras/<int:camera_id>", methods=["PUT"])
def update_camera(camera_id):
    """Update an existing camera configuration."""
    camera = Camera.query.get(camera_id)
    if not camera:
        return jsonify({"error": "Camera not found"}), 404

    data = request.get_json(silent=True) or {}

    if "name" in data:
        camera.name = data["name"].strip()
    if "source_type" in data:
        if data["source_type"] not in ("usb", "rtsp", "http"):
            return jsonify({"error": "Invalid source_type"}), 400
        camera.source_type = data["source_type"]
    if "source_url" in data:
        camera.source_url = data["source_url"].strip()
    if "is_active" in data:
        camera.is_active = bool(data["is_active"])

    db.session.commit()
    return jsonify(camera.to_dict())


@app.route("/api/cameras/<int:camera_id>", methods=["DELETE"])
def delete_camera(camera_id):
    """Delete a camera configuration."""
    camera = Camera.query.get(camera_id)
    if not camera:
        return jsonify({"error": "Camera not found"}), 404

    db.session.delete(camera)
    db.session.commit()
    return jsonify({"status": "deleted", "id": camera_id})


@app.route("/api/cameras/<int:camera_id>/test", methods=["POST"])
def test_camera(camera_id):
    """Test if a camera source can be opened."""
    camera = Camera.query.get(camera_id)
    if not camera:
        return jsonify({"error": "Camera not found"}), 404

    source = camera.get_source()
    cap = cv2.VideoCapture(source)
    opened = cap.isOpened()
    if opened:
        ret, _ = cap.read()
        cap.release()
        if ret:
            return jsonify({"status": "ok", "message": f"Camera '{camera.name}' is working"})
        return jsonify({"status": "error", "message": "Camera opened but could not read frame"}), 400
    cap.release()
    return jsonify({"status": "error", "message": f"Could not open source: {source}"}), 400


@app.route("/api/active_cameras")
def active_cameras():
    """Get list of currently streaming camera IDs (during live session)."""
    return jsonify({
        "is_running": cam_manager.is_running,
        "camera_ids": cam_manager.get_active_camera_ids(),
    })


@app.route("/api/get_report")
def get_report():
    """
    Return session-grouped report entries.
    Each entry has: session_id, report_file, video_file, date, time, day.
    """
    session_id = request.args.get("session_id")

    if session_id:
        filepath = os.path.join(REPORTS_DIR, f"report_{session_id}.txt")
        if os.path.exists(filepath):
            with open(filepath) as f:
                return jsonify({"content": f.read()})
        return jsonify({"error": f"Report not found for session {session_id}"}), 404

    # Build session-grouped entries by scanning REPORTS_DIR directly
    reports = [
        os.path.join(REPORTS_DIR, f)
        for f in os.listdir(REPORTS_DIR)
        if f.startswith("report_") and f.endswith(".txt")
    ] if os.path.exists(REPORTS_DIR) else []
    sessions: dict[str, dict] = {}

    for rpath in reports:
        fname = os.path.basename(rpath)
        # Extract session_id from "report_{session_id}.txt"
        if fname.startswith("report_") and fname.endswith(".txt"):
            sid = fname[len("report_"):-len(".txt")]
        else:
            continue

        # Get file modification time for date/time/day
        mtime = os.path.getmtime(rpath)
        dt = datetime.fromtimestamp(mtime)

        sessions[sid] = {
            "session_id": sid,
            "report_file": fname,
            "video_file": None,
            "date": dt.strftime("%Y-%m-%d"),
            "time": dt.strftime("%I:%M %p"),
            "day": dt.strftime("%A"),
        }

    # Match videos to sessions
    if os.path.exists(PROCESSED_DIR):
        for vfile in os.listdir(PROCESSED_DIR):
            if not vfile.endswith(".mp4"):
                continue
            # Try to match "live_{session_id}.mp4" or "detected_{session_id}_*.mp4"
            for sid in sessions:
                if sid in vfile:
                    sessions[sid]["video_file"] = vfile
                    break

    # Sort by date descending
    entries = sorted(sessions.values(), key=lambda e: e["date"] + e["time"], reverse=True)

    return jsonify({"reports": entries})


@app.route("/api/reports/<filename>")
def download_report(filename):
    """Download a specific report file (JSON or TXT)."""
    return send_from_directory(REPORTS_DIR, filename, as_attachment=True)


@app.route("/api/reports/<filename>", methods=["DELETE"])
def delete_report(filename):
    """Delete a specific report file."""
    filepath = os.path.join(REPORTS_DIR, filename)
    if not os.path.exists(filepath):
        return jsonify({"error": "Report not found"}), 404

    os.remove(filepath)

    # Also delete the paired file (.json ↔ .txt)
    base, ext = os.path.splitext(filename)
    paired_ext = ".txt" if ext == ".json" else ".json"
    paired_path = os.path.join(REPORTS_DIR, base + paired_ext)
    if os.path.exists(paired_path):
        os.remove(paired_path)

    return jsonify({"status": "deleted", "filename": filename})


# ═══════════════════════════════════════════════════════════════
# HISTORY ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@app.route("/api/history")
def get_history():
    """List all past exam sessions with summary info."""
    sessions = ExamSession.query.order_by(ExamSession.started_at.desc()).all()
    return jsonify({
        "sessions": [s.to_dict() for s in sessions],
        "total": len(sessions),
    })


@app.route("/api/history/<session_id>")
def get_history_detail(session_id):
    """Get full detail for a specific session including report JSON."""
    session = ExamSession.query.filter_by(session_id=session_id).first()
    if not session:
        return jsonify({"error": f"Session {session_id} not found"}), 404

    result = session.to_dict()

    report = SessionReport.query.filter_by(session_id=session_id).first()
    if report:
        try:
            result["report_data"] = json.loads(report.report_json)
        except json.JSONDecodeError:
            result["report_data"] = None

    return jsonify(result)


@app.route("/api/history/<session_id>", methods=["DELETE"])
def delete_history(session_id):
    """Delete a session and its associated files."""
    session = ExamSession.query.filter_by(session_id=session_id).first()
    if not session:
        return jsonify({"error": f"Session {session_id} not found"}), 404

    for report in session.reports:
        if report.file_path and os.path.exists(report.file_path):
            try:
                os.remove(report.file_path)
            except OSError:
                pass

    for video in session.videos:
        if video.file_path and os.path.exists(video.file_path):
            try:
                os.remove(video.file_path)
            except OSError:
                pass

    db.session.delete(session)
    db.session.commit()

    return jsonify({"status": "deleted", "session_id": session_id})


# ═══════════════════════════════════════════════════════════════
# SOCKETIO EVENT HANDLERS
# ═══════════════════════════════════════════════════════════════

@socketio.on("connect")
def handle_connect():
    print("  📡 Client connected via WebSocket")

@socketio.on("disconnect")
def handle_disconnect():
    print("  📡 Client disconnected")


# ═══════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    port = FLASK["port"]
    print("=" * 60)
    print("  AI Exam Cheating Detection System v3.0")
    print(f"  Backend: http://localhost:{port}")
    print(f"  WebSocket: ws://localhost:{port}")
    print("  Frontend: cd frontend && npm run dev → http://localhost:3000")
    print("=" * 60)
    socketio.run(
        app,
        host=FLASK["host"],
        port=port,
        debug=FLASK["debug"],
        allow_unsafe_werkzeug=True,
    )
