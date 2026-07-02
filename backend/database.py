"""
Database Models for AI Exam Proctor
SQLAlchemy models for persisting exam sessions, reports, and videos.
"""

from datetime import datetime, timezone

from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


class User(db.Model):
    """User model for authentication."""

    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    username = db.Column(db.String(80), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(16), default="teacher")  # admin | teacher
    name = db.Column(db.String(120), nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    def set_password(self, password: str):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "username": self.username,
            "email": self.email,
            "role": self.role,
            "name": self.name,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ExamSession(db.Model):
    """Stores metadata for each exam proctoring session."""

    __tablename__ = "exam_sessions"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    session_id = db.Column(db.String(16), unique=True, nullable=False, index=True)
    started_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    ended_at = db.Column(db.DateTime, nullable=True)
    duration = db.Column(db.Float, default=0.0)
    total_frames = db.Column(db.Integer, default=0)
    avg_fps = db.Column(db.Float, default=0.0)
    total_students = db.Column(db.Integer, default=0)
    flagged_students = db.Column(db.Integer, default=0)
    overall_risk = db.Column(db.String(16), default="normal")
    status = db.Column(db.String(16), default="running")  # running | completed | error

    # Relationships
    reports = db.relationship("SessionReport", backref="session", cascade="all, delete-orphan")
    videos = db.relationship("SessionVideo", backref="session", cascade="all, delete-orphan")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "duration": round(self.duration, 2),
            "total_frames": self.total_frames,
            "avg_fps": round(self.avg_fps, 1),
            "total_students": self.total_students,
            "flagged_students": self.flagged_students,
            "overall_risk": self.overall_risk,
            "status": self.status,
            "reports": [r.to_dict() for r in self.reports],
            "videos": [v.to_dict() for v in self.videos],
        }


class SessionReport(db.Model):
    """Stores the JSON report for a session."""

    __tablename__ = "session_reports"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    session_id = db.Column(db.String(16), db.ForeignKey("exam_sessions.session_id"), nullable=False)
    report_json = db.Column(db.Text, nullable=False)
    file_path = db.Column(db.String(512), nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "file_path": self.file_path,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class SessionVideo(db.Model):
    """Stores references to uploaded video files."""

    __tablename__ = "session_videos"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    session_id = db.Column(db.String(16), db.ForeignKey("exam_sessions.session_id"), nullable=False)
    filename = db.Column(db.String(256), nullable=False)
    original_name = db.Column(db.String(256), nullable=True)
    file_path = db.Column(db.String(512), nullable=False)
    uploaded_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "filename": self.filename,
            "original_name": self.original_name,
            "file_path": self.file_path,
            "uploaded_at": self.uploaded_at.isoformat() if self.uploaded_at else None,
        }


class Camera(db.Model):
    """Stores camera configurations for multi-camera support."""

    __tablename__ = "cameras"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    name = db.Column(db.String(120), nullable=False)             # "Front Camera"
    source_type = db.Column(db.String(20), nullable=False)       # "usb" | "rtsp" | "http"
    source_url = db.Column(db.String(512), nullable=False)       # "0", "rtsp://..."
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    def get_source(self):
        """Return the OpenCV-compatible source (int for USB, str for network)."""
        if self.source_type == "usb":
            return int(self.source_url)
        return self.source_url

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "source_type": self.source_type,
            "source_url": self.source_url,
            "is_active": self.is_active,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

