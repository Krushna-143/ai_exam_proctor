"""
Camera Manager — Multi-Camera Stream Handler
=============================================
Manages multiple camera streams, each with its own:
  - cv2.VideoCapture
  - VideoProcessor (AI detection pipeline)
  - Threading lock
  - VideoWriter (recording)
"""

import os
import re
import threading
import time
import logging

import cv2

from backend.config import VIDEO, UPLOADS_DIR
from backend.utils.video_processor import VideoProcessor

logger = logging.getLogger(__name__)

PROCESSED_DIR = os.path.join(UPLOADS_DIR, "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)


class CameraStream:
    """Wraps a single camera: capture + processor + lock + writer."""

    def __init__(self, camera_id: int, camera_name: str, source):
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.source = source
        self.capture: cv2.VideoCapture | None = None
        self.processor = VideoProcessor()
        self.lock = threading.Lock()
        self.writer: cv2.VideoWriter | None = None
        self.video_path: str | None = None
        self._is_live = isinstance(source, int)

    def open(self) -> bool:
        """Open the video capture source."""
        with self.lock:
            if self.capture is not None:
                self.capture.release()
            self.capture = cv2.VideoCapture(self.source)
            if self._is_live and self.capture.isOpened():
                self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO["frame_width"])
                self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO["frame_height"])
                self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return self.capture.isOpened()

    def release(self):
        """Release capture and writer."""
        with self.lock:
            if self.capture is not None:
                self.capture.release()
                self.capture = None
            if self.writer is not None:
                self.writer.release()
                self.writer = None

    def start_recording(self, session_id: str):
        """Start recording annotated video to file."""
        safe_sid = re.sub(r"[^a-zA-Z0-9]", "_", session_id)
        safe_name = re.sub(r"[^a-zA-Z0-9]", "_", self.camera_name.lower())
        self.video_path = os.path.join(PROCESSED_DIR, f"live_{safe_sid}_{safe_name}.mp4")

        with self.lock:
            if self.capture and self.capture.isOpened():
                fw = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
                fh = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            else:
                fw, fh = 640, 480
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(self.video_path, fourcc, 15, (fw, fh))

    def stop_recording(self) -> str | None:
        """Stop recording and return the video filename."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.video_path and os.path.exists(self.video_path):
            return os.path.basename(self.video_path)
        return None

    def read_frame(self):
        """Read a frame from the camera, handling buffer flush for live cameras."""
        with self.lock:
            if self.capture is None or not self.capture.isOpened():
                return None
            # Flush buffer for live cameras to reduce latency
            if self._is_live:
                for _ in range(2):
                    self.capture.grab()
            ret, frame = self.capture.read()
            if not ret:
                return None
            return frame

    def is_opened(self) -> bool:
        with self.lock:
            return self.capture is not None and self.capture.isOpened()


class CameraManager:
    """
    Manages all active camera streams during an exam session.
    Replaces the old global camera/processor/lock variables in app.py.
    """

    def __init__(self):
        self.streams: dict[int, CameraStream] = {}  # camera_id → CameraStream
        self._session_id: str | None = None
        self._is_running = False

    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def session_id(self) -> str | None:
        return self._session_id

    def start_session(self, cameras: list[dict]) -> dict:
        """
        Start an exam session with multiple cameras.

        Args:
            cameras: List of camera dicts from the database
                     [{"id": 1, "name": "Front", "source": 0}, ...]

        Returns:
            dict with session_id and per-camera status
        """
        if self._is_running:
            self.stop_session()

        results = {}
        self.streams = {}

        for cam in cameras:
            cam_id = cam["id"]
            cam_name = cam["name"]
            source = cam["source"]

            stream = CameraStream(cam_id, cam_name, source)
            opened = stream.open()

            if opened:
                # Each camera gets its own session in processor
                stream.processor.start_session()
                self._session_id = stream.processor.session_id  # use last one
                stream.start_recording(stream.processor.session_id)
                self.streams[cam_id] = stream
                results[cam_id] = {"status": "ok", "name": cam_name}
                logger.info(f"Camera {cam_id} ({cam_name}) opened: {source}")
            else:
                stream.release()
                results[cam_id] = {"status": "error", "name": cam_name,
                                   "error": f"Could not open source: {source}"}
                logger.warning(f"Camera {cam_id} ({cam_name}) FAILED: {source}")

        if self.streams:
            self._is_running = True
        return results

    def stop_session(self) -> dict:
        """
        Stop all cameras and collect reports.

        Returns:
            dict with per-camera reports and recorded video filenames
        """
        camera_reports = {}
        camera_videos = {}

        for cam_id, stream in self.streams.items():
            # Stop processor and get report
            report = stream.processor.stop_session()
            camera_reports[cam_id] = {
                "name": stream.camera_name,
                "report": report,
                "session_id": stream.processor.session_id,
            }
            # Stop recording
            video_file = stream.stop_recording()
            if video_file:
                camera_videos[cam_id] = {
                    "name": stream.camera_name,
                    "filename": video_file,
                }
            # Release capture
            stream.release()

        self.streams = {}
        self._is_running = False

        return {
            "reports": camera_reports,
            "videos": camera_videos,
        }

    def get_stream(self, camera_id: int) -> CameraStream | None:
        """Get a specific camera stream."""
        return self.streams.get(camera_id)

    def get_live_stats(self) -> dict:
        """Get live stats from all cameras."""
        all_stats = {}
        for cam_id, stream in self.streams.items():
            stats = stream.processor.get_live_stats()
            stats["camera_name"] = stream.camera_name
            stats["camera_id"] = cam_id
            all_stats[cam_id] = stats
        return all_stats

    def get_active_camera_ids(self) -> list[int]:
        """Get list of active camera IDs."""
        return list(self.streams.keys())
