"""
Video Processor — Core Detection Pipeline
==========================================
Architecture (matching reference video style):

1. YOLOv8 → detect persons (full upper-body bounding boxes)
2. Deep SORT → track persons with stable IDs
3. MediaPipe Face Mesh → head pose on each person crop
4. YOLOv8 → phone/book detection (per-student spatial matching)
5. Behavior classification → "Normal Sitting", "Looking Around",
   "Leaning to Copy", "Phone Usage", "Examiner"
6. Color-coded overlays with behavior labels
"""

import os
import time
import cv2
import numpy as np
from collections import defaultdict

from backend.models.head_pose import HeadPoseDetector
from backend.models.object_detector import ObjectDetector
from backend.tracking.tracker import StudentTracker
from backend.scoring.risk_scorer import RiskScorer
from backend.reports.report_generator import ReportGenerator


# ─── Behavior states ─────────────────────────────────────────
BEHAVIOR_NORMAL = "Normal Sitting"
BEHAVIOR_LOOKING = "Looking Around"
BEHAVIOR_LEANING = "Leaning to Copy"
BEHAVIOR_PHONE = "Phone Usage"
BEHAVIOR_BOOK = "Book Usage"
BEHAVIOR_LOOKING_DOWN_EXTREME = "Looking Down Extreme"

# Maximum students the system will track (hard cap)
MAX_STUDENTS_CAP = 10


class VideoProcessor:
    """
    Orchestrates the full detection → tracking → behavior pipeline.
    Uses YOLOv8 person detection for stable tracking (not face mesh).
    """

    def __init__(self, process_every_n: int = 3):
        self.head_pose_detector = HeadPoseDetector()
        self.object_detector = ObjectDetector()
        self.tracker = StudentTracker()
        self.risk_scorer = RiskScorer()
        self.report_generator = ReportGenerator()

        # Person detector (pretrained YOLOv8n — fastest variant for real-time)
        from ultralytics import YOLO
        import torch
        self.person_detector = YOLO("yolov8n.pt")

        # Detect best available device (MPS for M1 Mac, CUDA for NVIDIA, else CPU)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self._device = "mps"
        elif torch.cuda.is_available():
            self._device = "cuda"
        else:
            self._device = "cpu"
        print(f"  ✅ Person detector device: {self._device}")

        # Frame skipping (only run heavy AI every N frames — higher = faster FPS)
        self.process_every_n = process_every_n

        # Session state
        self.is_running = False
        self.session_id = None
        self.frame_count = 0
        self._last_frame_time = None
        self._fps_alpha = 0.95
        self._fps = 0.0

        # Cached detections (reused between detection frames)
        self._last_persons = []
        self._last_objects = []
        self._last_head_data = {}  # track_id → {direction, yaw, pitch, score}

        # Behavioral time tracking (per student, cumulative seconds)
        self.behavior_time: dict[int, dict[str, float]] = {}

        # Per-student frame counter (how many frames each student was actively tracked)
        self._student_frame_counts: dict[int, int] = {}
        self._teacher_track_ids: set[int] = set()  # permanent — once teacher, always teacher
        self._no_face_count: dict[int, int] = {}  # consecutive frames with no face detected
        self._last_head_direction: dict[int, str] = {}  # last REAL direction (only from face detections)
        self._last_head_pitch: dict[int, float] = {}  # last REAL pitch angle (only from face detections)
        self._leaning_streak: dict[int, int] = {}  # consecutive leaning frames per student
        self.MIN_FRAMES_FOR_ACTIVE = 5  # minimum detection frames to consider a student "real" (~0.5s)

        # Teacher calibration: during first CALIBRATION_FRAMES, standing = teacher
        self.CALIBRATION_FRAMES = 30  # ~1s at 30fps
        self._calibration_done = False
        self._avg_student_height = 0.0  # average sitting student bbox height (set after calibration)

        # Evidence auto-capture
        self.evidence_dir = None
        self.evidence_files: list[dict] = []  # {path, student_id, risk, behavior, timestamp}
        self._evidence_cooldown: dict[int, float] = {}  # track_id → last capture time
        self.EVIDENCE_RISK_THRESHOLD = 0.50
        self.EVIDENCE_COOLDOWN_SECS = 5.0  # min seconds between captures per student

        # ─── Stable ID Re-identification ───
        # Maps Deep SORT's raw track IDs → our stable sequential IDs (1, 2, 3, ...)
        self._deepsort_to_stable: dict[int, int] = {}
        self._next_stable_id = 1  # next ID to assign
        # Graveyard: stores recently-disappeared students' positions
        # {stable_id: {"center": (cx, cy), "bbox_size": (w, h), "disappeared_frame": int}}
        self._graveyard: dict[int, dict] = {}
        self._graveyard_max_age = 300  # remember positions for ~10s at 30fps
        self._reidentify_max_dist_ratio = 0.5  # max distance as ratio of bbox diagonal
        self._active_stable_ids: set[int] = set()  # currently visible stable IDs

        # Current results (accessible for live stats)
        self.current_results = {}

    def start_session(self) -> str:
        """Start a new proctoring session."""
        import uuid
        self.session_id = str(uuid.uuid4())[:8]
        self.is_running = True
        self._session_start = time.time()
        self.frame_count = 0
        self._last_frame_time = None
        self._fps = 0.0
        self._last_persons = []
        self._last_objects = []
        self._last_head_data = {}
        self.behavior_time = {}
        self._student_frame_counts = {}
        self._teacher_track_ids = set()
        self._no_face_count = {}
        self.tracker.reset()
        self.risk_scorer.reset()
        self.current_results = {}

        # Reset stable ID state
        self._deepsort_to_stable = {}
        self._next_stable_id = 1
        self._graveyard = {}
        self._active_stable_ids = set()

        # Create evidence directory for this session
        evidence_base = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "uploads", "evidence"
        )
        self.evidence_dir = os.path.join(evidence_base, self.session_id)
        os.makedirs(self.evidence_dir, exist_ok=True)
        self.evidence_files = []
        self._evidence_cooldown = {}

        return self.session_id

    def stop_session(self) -> dict:
        """Stop session and generate report."""
        self.is_running = False

        # Apply Layer 2 ID stabilization: merge fragmented tracks
        self._merge_fragmented_ids()

        # Remap all IDs to sequential 1..N (no gaps, no random Deep SORT IDs)
        self._remap_ids_to_sequential()

        # Compute exam duration
        elapsed = time.time() - self._session_start if hasattr(self, '_session_start') else 0

        report = self.report_generator.generate_session_report(
            session_id=self.session_id,
            student_summaries=self.risk_scorer.get_all_summaries(behavior_time=self.behavior_time),
            total_frames=self.frame_count,
            fps=self._fps,
            exam_duration=elapsed,
            behavior_time=self.behavior_time,
            evidence_files=self.evidence_files,
        )

        # Attach evidence metadata to report
        report["_evidence_files"] = self.evidence_files

        return report

    def get_live_stats(self) -> dict:
        """Return current statistics for the frontend dashboard."""
        if not self.is_running:
            return {
                "session_id": None,
                "is_running": False,
                "students": [],
                "fps": 0,
                "frame_count": 0,
                "duration": 0,
            }

        results = self.current_results
        students = []

        # Collect active students (filtered by MIN_FRAMES_FOR_ACTIVE)
        active_tids = []
        for s in results.get("tracked_students", []):
            tid = s["track_id"]
            if self._student_frame_counts.get(tid, 0) >= self.MIN_FRAMES_FOR_ACTIVE:
                active_tids.append(tid)

        # Build sequential mapping: sorted track IDs -> 1, 2, 3, ...
        sorted_tids = sorted(active_tids)
        tid_to_num = {tid: i + 1 for i, tid in enumerate(sorted_tids)}
        seen_ids: set[int] = set()

        for s in results.get("tracked_students", []):
            tid = s["track_id"]
            if tid not in tid_to_num:
                continue

            student_num = tid_to_num[tid]

            # Deduplicate — if this student_num was already added, skip
            if student_num in seen_ids:
                continue
            seen_ids.add(student_num)

            risk = next((r for r in results.get("risk_scores", [])
                         if r["student_id"] == tid), {})
            students.append({
                "id": student_num,
                "risk_score": risk.get("smoothed_score", 0),
                "severity": risk.get("severity", "normal"),
                "behavior": s.get("behavior", BEHAVIOR_NORMAL),
                "components": {
                    "head_pose": risk.get("component_scores", {}).get("head_pose", 0),
                    "object": risk.get("component_scores", {}).get("object", 0),
                    "movement": risk.get("component_scores", {}).get("movement", 0),
                    "interaction": risk.get("component_scores", {}).get("interaction", 0),
                },
                "violations": risk.get("violations", {}),
                "behavior_time": self.behavior_time.get(tid, {}),
            })

        elapsed = time.time() - self._session_start if hasattr(self, '_session_start') else 0

        return {
            "session_id": self.session_id,
            "is_running": True,
            "students": students,
            "fps": round(self._fps, 1),
            "frame_count": self.frame_count,
            "duration": round(elapsed, 1),
        }

    def process_frame(self, frame: np.ndarray) -> dict:
        """
        Process a single video frame through the full pipeline.

        Pipeline:
          1. YOLOv8 person detection (every N frames)
          2. Deep SORT tracking (every frame for stability)
          3. Head pose estimation on each tracked person crop
          4. Object detection (every N frames)
          5. Per-student behavior classification
          6. Risk scoring

        FAST PATH: On non-detection frames (after calibration), all AI is
        skipped entirely. Cached results are returned in <1ms, giving the
        MJPEG stream near-native camera FPS.
        """
        self.frame_count += 1
        now = time.time()
        dt = now - self._last_frame_time if self._last_frame_time else 0.033

        if self.frame_count == 1:
            self._session_start = now

        self._last_frame_time = now
        frame_start = time.time()
        h, w = frame.shape[:2]

        # ── Determine if this is a detection frame ──
        run_detection = (self.frame_count % self.process_every_n == 1) or self.frame_count <= 1

        # ── NON-DETECTION FRAMES: reuse last tracked results ──
        # The tracker ONLY runs on detection frames (prevents stale detection feeding).
        # Between detection frames, we reuse the last tracked positions and update behavior time.
        if not run_detection and self.current_results:
            for student in self.current_results.get("tracked_students", []):
                self._update_behavior_time(
                    student["track_id"], dt,
                    student.get("behavior", BEHAVIOR_NORMAL),
                )
            inst_fps = min(1.0 / max(time.time() - frame_start, 0.001), 30.0)
            self._fps = self._fps * self._fps_alpha + inst_fps * (1 - self._fps_alpha)
            self.current_results["fps"] = round(self._fps, 1)
            self.current_results["frame_number"] = self.frame_count
            return self.current_results

        # ── FULL DETECTION PIPELINE (detection frames only) ──

        # ── 1. Person Detection ──
        person_dets = self._detect_persons(frame)
        self._last_persons = person_dets

        # Cap detections at MAX_STUDENTS_CAP (keep highest confidence)
        if len(person_dets) > MAX_STUDENTS_CAP:
            person_dets = sorted(person_dets, key=lambda p: p["confidence"], reverse=True)[:MAX_STUDENTS_CAP]

        # ── Object Detection ──
        object_dets, _ = self.object_detector.detect_with_scores(frame)

        # Book filtering is done per-student in _classify_behavior() — books that
        # overlap a student's bbox are suspicious; books on empty desks are ignored.
        self._last_objects = object_dets

        # ── 2. Deep SORT Tracking — track ALL persons (sitting + standing) ──
        # This ensures standing students keep their track IDs.
        track_input = []
        for p in person_dets:
            track_input.append({
                "bbox": p["bbox"],
                "score": p["confidence"],
            })
        tracked_persons = self.tracker.update(track_input, frame)

        tracked_persons = self._assign_stable_ids(tracked_persons)

        # ── 2b-2. NMS deduplication — merge overlapping tracked bboxes ──
        tracked_persons = self._nms_tracked_persons(tracked_persons)

        # ── 2c. Separate Teachers from Students ──
        # RELATIVE-COMPARISON approach:
        #   - A teacher is someone SIGNIFICANTLY taller than the majority (outlier)
        #   - In close-up shots where everyone is similar height → all students
        #   - In wide-angle shots with a standing person → correctly identified
        tracked_students = []
        teacher_dets = []
        fh, fw = frame.shape[:2]

        # First pass: classify already-known persons, collect new persons for analysis
        new_persons = []
        for person in tracked_persons:
            tid = person["track_id"]

            # Rule 1: Once classified as teacher, ALWAYS teacher
            if tid in self._teacher_track_ids:
                teacher_dets.append(person)
                continue

            # Rule 2: Previously tracked students ALWAYS stay as students
            if tid in self._student_frame_counts:
                tracked_students.append(person)
                continue

            # This person is new — needs classification
            new_persons.append(person)

        # Second pass: classify new persons using relative comparison
        if new_persons:
            if not self._calibration_done:
                # CALIBRATION PHASE: compare new persons against ALL persons in frame
                all_heights = [p["bbox"][3] for p in tracked_students]
                all_heights += [p["bbox"][3] for p in new_persons]

                if len(all_heights) >= 2:
                    sorted_h = sorted(all_heights)
                    median_h = sorted_h[len(sorted_h) // 2]

                    for person in new_persons:
                        x, y, bw, bh = person["bbox"]
                        aspect_ratio = bh / max(bw, 1)
                        tid = person["track_id"]

                        # ABSOLUTE SANITY: aspect_ratio < 1.5 = definitely sitting
                        # (sitting students have wide/square bboxes)
                        if aspect_ratio < 1.5:
                            tracked_students.append(person)
                            continue

                        # OUTLIER detection: teacher must be significantly
                        # taller than the median AND have tall/narrow bbox
                        is_height_outlier = bh > median_h * 1.4
                        is_tall_aspect = aspect_ratio > 1.8

                        if is_height_outlier and is_tall_aspect:
                            self._teacher_track_ids.add(tid)
                            teacher_dets.append(person)
                        else:
                            tracked_students.append(person)
                else:
                    # Only 1 person total — must be a student
                    for person in new_persons:
                        tracked_students.append(person)
            else:
                # POST-CALIBRATION: compare against established average student height
                for person in new_persons:
                    x, y, bw, bh = person["bbox"]
                    aspect_ratio = bh / max(bw, 1)
                    tid = person["track_id"]

                    # ABSOLUTE SANITY: aspect_ratio < 1.5 = definitely sitting
                    if aspect_ratio < 1.5:
                        tracked_students.append(person)
                        continue

                    is_much_taller = (
                        self._avg_student_height > 0
                        and bh > self._avg_student_height * 1.5
                    )
                    is_tall_aspect = aspect_ratio > 1.8

                    if is_much_taller and is_tall_aspect:
                        self._teacher_track_ids.add(tid)
                        teacher_dets.append(person)
                    else:
                        tracked_students.append(person)

        # End of calibration: compute average student height for future reference
        if not self._calibration_done and self.frame_count >= self.CALIBRATION_FRAMES:
            self._calibration_done = True
            student_heights = [p["bbox"][3] for p in tracked_students]
            if student_heights:
                self._avg_student_height = sum(student_heights) / len(student_heights)

        self._last_teachers = teacher_dets

        # ── 3. Head Pose — SINGLE PASS on full frame ──
        # Run MediaPipe once on the full frame, then match faces to students
        self._last_head_data = self._get_head_poses_single_pass(
            frame, tracked_students
        )

        # ── 4. Interaction Scores ──
        interaction_scores = self.tracker.get_interaction_score(tracked_students)

        # ── 5. Per-student object scores ──
        per_student_obj = self._compute_per_student_object_scores(
            tracked_students, object_dets
        )

        # ── 6. Behavior Classification + Risk Scoring ──
        risk_results = []
        for student in tracked_students:
            tid = student["track_id"]

            # Count frames per student for ghost filtering
            self._student_frame_counts[tid] = self._student_frame_counts.get(tid, 0) + 1


            head_info = self._last_head_data.get(tid, {})
            head_score = head_info.get("score", 0.0)
            direction = head_info.get("direction", "forward")
            # NOTE: _last_head_direction is updated in _match_head_to_students()
            # ONLY when face is actually detected — NOT here, to preserve
            # the real last direction across grace-period frames.
            student_obj_score = per_student_obj.get(tid, 0.0)
            student_objects = self._get_objects_for_student(student, object_dets, all_students=tracked_students)
            inter_score = interaction_scores.get(tid, 0.0)

            # Classify behavior
            behavior = self._classify_behavior(
                direction, student_objects, inter_score,
                student_bbox=student["bbox"],
                all_students=tracked_students,
                current_tid=tid,
                frame_shape=frame.shape,
                head_yaw=head_info.get("yaw", 0.0),
                head_pitch=head_info.get("pitch", 0.0),
            )
            student["behavior"] = behavior

            # Risk scoring
            risk = self.risk_scorer.compute_score(
                student_id=tid,
                head_pose_score=head_score,
                object_score=student_obj_score,
                movement_score=student.get("movement_score", 0.0),
                interaction_score=inter_score,
                frame_number=self.frame_count,
                behavior_time=self.behavior_time.get(tid, {}),
            )
            risk_results.append(risk)

            # Evidence auto-capture: screenshot when risk > threshold
            smoothed = risk.get("smoothed_score", 0)
            if smoothed >= self.EVIDENCE_RISK_THRESHOLD:
                try:
                    self._capture_evidence(frame, student, risk, behavior, now)
                except Exception:
                    pass  # evidence capture must never crash processing

            # Behavioral time tracking
            self._update_behavior_time(tid, dt, behavior)

        # FPS — cap at 30 to show realistic stream rate
        elapsed = time.time() - frame_start
        inst_fps = min(1.0 / elapsed if elapsed > 0 else 30, 30.0)
        self._fps = self._fps * self._fps_alpha + inst_fps * (1 - self._fps_alpha)

        self.current_results = {
            "faces": [],
            "objects": object_dets,
            "tracked_students": tracked_students,
            "teachers": teacher_dets,
            "risk_scores": risk_results,
            "fps": round(self._fps, 1),
            "frame_number": self.frame_count,
        }
        return self.current_results

    # ─── Evidence Auto-Capture ─────────────────────────────────

    def _capture_evidence(
        self, frame: np.ndarray, student: dict, risk: dict,
        behavior: str, now: float,
    ):
        """Save a timestamped screenshot when student risk exceeds threshold."""
        tid = student["track_id"]

        # Cooldown: don't capture more than once every N seconds per student
        last_capture = self._evidence_cooldown.get(tid, 0)
        if now - last_capture < self.EVIDENCE_COOLDOWN_SECS:
            return

        self._evidence_cooldown[tid] = now

        if not self.evidence_dir:
            return

        # Draw bounding box on evidence frame
        evidence_frame = frame.copy()
        x, y, w, h = student["bbox"]
        cv2.rectangle(evidence_frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
        label = f"Student {tid} | Risk: {risk.get('smoothed_score', 0):.0%} | {behavior}"
        cv2.putText(
            evidence_frame, label, (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA,
        )

        # Save screenshot
        elapsed = now - self._session_start if hasattr(self, '_session_start') else 0
        timestamp_str = time.strftime("%H-%M-%S", time.gmtime(elapsed))
        filename = f"evidence_student{tid}_{timestamp_str}_frame{self.frame_count}.jpg"
        filepath = os.path.join(self.evidence_dir, filename)
        cv2.imwrite(filepath, evidence_frame)

        # Record metadata
        self.evidence_files.append({
            "path": filepath,
            "filename": filename,
            "student_id": tid,
            "risk_score": round(risk.get("smoothed_score", 0), 4),
            "behavior": behavior,
            "frame": self.frame_count,
            "timestamp": round(elapsed, 2),
        })

    # ─── Person Detection ─────────────────────────────────────

    def _detect_persons(self, frame: np.ndarray) -> list[dict]:
        """Detect persons using YOLOv8 (COCO class 0 = person).

        Pipeline:
          1. Run YOLO → collect raw boxes
          2. Filter tiny noise boxes
          3. NMS on RAW boxes (before shrinking!) so overlaps merge properly
          4. Adaptive shrink on surviving boxes only
        """
        results = self.person_detector.predict(
            frame,
            classes=[0],  # only person class
            conf=0.35,    # catch distant/back-row students (false positives filtered by tracker)
            iou=0.5,      # YOLO internal NMS: merge >50% overlap
            imgsz=640,    # YOLOv8 default — needed for small/distant persons
            verbose=False,
            device=self._device,
        )

        fh, fw = frame.shape[:2]

        # ── Step 1: Collect RAW boxes from YOLO ──
        raw_persons = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                bw, bh = int(x2 - x1), int(y2 - y1)

                # Filter very small detections (noise/fragments)
                if bw < 30 or bh < 30:
                    continue

                raw_persons.append({
                    "bbox": (int(x1), int(y1), bw, bh),
                    "confidence": round(conf, 4),
                })

        # ── Step 2: NMS on RAW boxes (before shrinking!) ──
        merged = self._nms_persons(raw_persons, iou_threshold=0.40)

        # ── Step 3: Adaptive shrink on NMS survivors only ──
        persons = []
        for p in merged:
            x, y, bw, bh = p["bbox"]
            cx, cy = x + bw / 2, y + bh / 2
            size_ratio = max(bw / fw, bh / fh)

            if size_ratio > 0.40:
                shrink = 0.60   # very close-up
            elif size_ratio > 0.25:
                shrink = 0.75   # medium distance
            else:
                shrink = 0.90   # far away: gentle shrink

            new_w, new_h = bw * shrink, bh * shrink
            nx = int(cx - new_w / 2)
            ny = int(cy - new_h / 2)
            nw, nh = int(new_w), int(new_h)

            # Clamp to frame boundaries
            nx = max(0, nx)
            ny = max(0, ny)
            nw = min(nw, fw - nx)
            nh = min(nh, fh - ny)

            persons.append({
                "bbox": (nx, ny, nw, nh),
                "confidence": p["confidence"],
            })

        return persons

    @staticmethod
    def _nms_persons(persons: list[dict], iou_threshold: float = 0.40) -> list[dict]:
        """Non-Maximum Suppression for person boxes.

        Suppresses duplicates via:
          1. Center-distance check (close centers = same person)
          2. IoU overlap > threshold
          3. Containment > 45%
        """
        if len(persons) <= 1:
            return persons

        # Sort by confidence (highest first)
        persons = sorted(persons, key=lambda p: p["confidence"], reverse=True)
        keep = []

        for p in persons:
            is_duplicate = False
            px, py, pw, ph = p["bbox"]
            area_p = pw * ph
            pcx, pcy = px + pw / 2, py + ph / 2

            for k in keep:
                kx, ky, kw, kh = k["bbox"]
                area_k = kw * kh
                kcx, kcy = kx + kw / 2, ky + kh / 2

                # ── Center-distance check ──
                # If centers are very close relative to box size, same person
                # BUT only if they're in the same row (similar Y position)
                max_dim = max(pw, ph, kw, kh)
                center_dist = ((pcx - kcx)**2 + (pcy - kcy)**2)**0.5
                y_dist = abs(pcy - kcy)
                max_h = max(ph, kh)
                same_row = y_dist < max_h * 0.5  # same row = vertical gap < 50% of height
                if center_dist < max_dim * 0.4 and same_row:
                    is_duplicate = True
                    break

                # ── IoU check ──
                ix1 = max(px, kx)
                iy1 = max(py, ky)
                ix2 = min(px + pw, kx + kw)
                iy2 = min(py + ph, ky + kh)

                if ix1 < ix2 and iy1 < iy2:
                    inter = (ix2 - ix1) * (iy2 - iy1)

                    iou = inter / (area_p + area_k - inter + 1e-6)
                    if iou > iou_threshold and same_row:
                        is_duplicate = True
                        break

                    # Containment check — only for same-row boxes
                    # Back-row students partially overlap front-row due to
                    # camera perspective, but they're NOT duplicates
                    containment = max(
                        inter / max(area_p, 1),
                        inter / max(area_k, 1),
                    )
                    if containment > 0.65 and same_row:
                        is_duplicate = True
                        break

            if not is_duplicate:
                keep.append(p)

        return keep

    # ─── NMS Deduplication ──────────────────────────────────

    def _nms_tracked_persons(self, persons: list[dict]) -> list[dict]:
        """Remove duplicate tracked bboxes that overlap the same physical person.

        When DeepSORT creates two tracks for the same person, their bboxes
        overlap heavily.  We keep the track with the LOWER ID (more established)
        and discard the other.

        IMPORTANT: Only merge boxes in the SAME ROW. Students in different
        rows (front vs back) can have overlapping bboxes due to camera
        perspective but are NOT the same person.
        """
        if len(persons) <= 1:
            return persons

        IOU_THRESH = 0.40  # overlap threshold to consider "same person"

        def _iou(a, b):
            ax, ay, aw, ah = a
            bx, by, bw, bh = b
            x1 = max(ax, bx)
            y1 = max(ay, by)
            x2 = min(ax + aw, bx + bw)
            y2 = min(ay + ah, by + bh)
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            area_a = aw * ah
            area_b = bw * bh
            union = area_a + area_b - inter
            return inter / union if union > 0 else 0.0

        def _same_row(a, b):
            """Check if two bboxes are in the same row (similar Y center)."""
            _, ay, _, ah = a
            _, by, _, bh = b
            acy = ay + ah / 2
            bcy = by + bh / 2
            max_h = max(ah, bh)
            return abs(acy - bcy) < max_h * 0.5

        # Sort by track_id ascending so we prefer lower (older) IDs
        sorted_persons = sorted(persons, key=lambda p: p.get("track_id", 999))
        keep = []
        suppressed = set()

        for i, pi in enumerate(sorted_persons):
            if i in suppressed:
                continue
            keep.append(pi)
            for j in range(i + 1, len(sorted_persons)):
                if j in suppressed:
                    continue
                # Only merge if in the SAME row
                if (_same_row(pi["bbox"], sorted_persons[j]["bbox"])
                        and _iou(pi["bbox"], sorted_persons[j]["bbox"]) > IOU_THRESH):
                    suppressed.add(j)  # remove the higher-ID duplicate

        return keep

    # ─── Stable ID Re-identification ──────────────────────────

    def _assign_stable_ids(self, tracked_students: list[dict]) -> list[dict]:
        """
        Map Deep SORT's raw track IDs → stable sequential IDs (1, 2, 3, ...).

        When a student disappears and reappears nearby, Deep SORT assigns a NEW ID.
        This method detects that and reuses the OLD stable ID instead.

        How it works:
        1. For each tracked student, check if their Deep SORT ID already has a stable mapping
        2. If it's a NEW Deep SORT ID:
           - Check the graveyard for a recently-disappeared student at a similar position
           - If found → reuse that student's stable ID (they're the same person)
           - If not found → assign the next sequential stable ID
        3. Students that disappeared are added to the graveyard with their last position
        """
        current_deepsort_ids = set()
        current_stable_ids = set()

        for student in tracked_students:
            ds_id = student["track_id"]
            current_deepsort_ids.add(ds_id)

            if ds_id in self._deepsort_to_stable:
                # Already mapped — use existing stable ID
                stable_id = self._deepsort_to_stable[ds_id]
            else:
                # NEW Deep SORT ID — try to match with graveyard
                x, y, w, h = student["bbox"]
                cx, cy = x + w / 2, y + h / 2
                diag = (w ** 2 + h ** 2) ** 0.5

                best_graveyard_id = None
                best_dist = float("inf")

                for gid, gdata in self._graveyard.items():
                    # Skip if too old
                    age = self.frame_count - gdata["disappeared_frame"]
                    if age > self._graveyard_max_age:
                        continue

                    gcx, gcy = gdata["center"]
                    dist = ((cx - gcx) ** 2 + (cy - gcy) ** 2) ** 0.5

                    # Match if close enough (within half the bbox diagonal)
                    gw, gh = gdata["bbox_size"]
                    g_diag = (gw ** 2 + gh ** 2) ** 0.5
                    max_dist = max(diag, g_diag) * self._reidentify_max_dist_ratio

                    if dist < max_dist and dist < best_dist:
                        best_dist = dist
                        best_graveyard_id = gid

                if best_graveyard_id is not None:
                    # Resurrect from graveyard — reuse old stable ID
                    stable_id = best_graveyard_id
                    del self._graveyard[best_graveyard_id]
                else:
                    # Genuinely new student — assign next sequential ID
                    stable_id = self._next_stable_id
                    self._next_stable_id += 1

                self._deepsort_to_stable[ds_id] = stable_id

            # Replace the Deep SORT ID with our stable ID
            student["track_id"] = stable_id
            current_stable_ids.add(stable_id)

        # Move disappeared students to graveyard
        for ds_id, stable_id in list(self._deepsort_to_stable.items()):
            if ds_id not in current_deepsort_ids:
                # This Deep SORT track is gone — save position to graveyard
                # Find last known position from behavior_time or recent data
                if stable_id in self._active_stable_ids and stable_id not in current_stable_ids:
                    # Student just disappeared — we need their last position
                    # Use the stored position from previous frame if available
                    pass  # Position will be set from the last frame they were visible

                # Clean up the Deep SORT mapping for dead tracks
                del self._deepsort_to_stable[ds_id]

        # Update positions for currently visible students (for graveyard on disappearance)
        for student in tracked_students:
            sid = student["track_id"]
            x, y, w, h = student["bbox"]
            cx, cy = x + w / 2, y + h / 2
            # Store current position — if this student disappears next frame,
            # this becomes their graveyard entry
            self._graveyard[sid] = {
                "center": (cx, cy),
                "bbox_size": (w, h),
                "disappeared_frame": self.frame_count,
            }

        # Remove graveyard entries for students who are currently visible
        # (they're alive, not in the graveyard)
        for sid in current_stable_ids:
            # Don't remove — we actually keep updating their position above
            # so if they disappear, we have their latest position
            pass

        # Clean up stale graveyard entries
        stale = [gid for gid, gdata in self._graveyard.items()
                 if (self.frame_count - gdata["disappeared_frame"]) > self._graveyard_max_age
                 and gid not in current_stable_ids]
        for gid in stale:
            del self._graveyard[gid]

        self._active_stable_ids = current_stable_ids

        return tracked_students

    # ─── Head Pose on Person Crop ─────────────────────────────

    def _get_head_poses_single_pass(
        self, frame: np.ndarray, tracked_students: list[dict]
    ) -> dict:
        """
        Run head pose estimation ONCE on the full frame and match each
        detected face to the nearest tracked student.

        This is much faster than running MediaPipe per-student:
          - 1 student:  1 call  (same speed)
          - 8 students: 1 call  (8× faster!)
          - 10 students: 1 call (10× faster!)

        Returns: {track_id: {direction, yaw, pitch, score}}
        """
        head_data = {}

        if not tracked_students:
            return head_data

        # Run MediaPipe once on the full frame
        faces = self.head_pose_detector.detect(frame)

        if not faces:
            # No faces detected — all students get default "forward"
            for student in tracked_students:
                head_data[student["track_id"]] = {
                    "direction": "forward", "yaw": 0, "pitch": 0, "score": 0.0
                }
            return head_data

        # Match each face to the nearest tracked student by bbox center distance
        # Each face can only be assigned to ONE student (greedy nearest match)
        used_faces = set()

        for student in tracked_students:
            tid = student["track_id"]
            sx, sy, sw, sh = student["bbox"]
            scx, scy = sx + sw / 2, sy + sh / 2

            best_face = None
            best_dist = float("inf")
            best_idx = -1

            for idx, face in enumerate(faces):
                if idx in used_faces:
                    continue
                fx, fy, fw, fh = face["bbox"]
                fcx, fcy = fx + fw / 2, fy + fh / 2
                dist = ((scx - fcx) ** 2 + (scy - fcy) ** 2) ** 0.5

                # Face must be reasonably close to the student's bbox
                # (within the student's bbox diagonal)
                max_match_dist = ((sw ** 2 + sh ** 2) ** 0.5) * 0.8
                if dist < best_dist and dist < max_match_dist:
                    best_dist = dist
                    best_face = face
                    best_idx = idx

            if best_face is not None:
                used_faces.add(best_idx)
                self._no_face_count[tid] = 0  # reset counter
                det_dir = best_face.get("direction", "forward")
                det_pitch = best_face.get("pitch", 0)
                head_data[tid] = {
                    "direction": det_dir,
                    "yaw": best_face.get("yaw", 0),
                    "pitch": det_pitch,
                    "score": best_face.get("score", 0.0),
                }

                # LOOKING DOWN EXTREME: only downgrade if pitch is
                # NOT genuinely extreme. MediaPipe CAN reliably detect
                # faces at steep angles (up to ~60°). If the measured
                # pitch is < -35° the student IS tilted to an extreme
                # angle (hidden notes, phone in lap) — keep the label.
                # Only downgrade gentler angles that were mis-classified.
                if det_dir == "looking_down_extreme":
                    if det_pitch > -35:
                        # Moderate angle with face visible = writing posture
                        head_data[tid]["direction"] = "looking_down"
                        head_data[tid]["score"] = 0.0
                        det_dir = "looking_down"
                    # else: genuinely extreme pitch — keep looking_down_extreme
                # Store REAL detected direction & pitch (NOT overwritten by
                # grace-period "forward" or no-face fallback). This is used
                # by the no-face fallback to determine if head went DOWN.
                self._last_head_direction[tid] = det_dir
                self._last_head_pitch[tid] = det_pitch
            else:
                # No face found — head turned too far for MediaPipe.
                # Use grace period, then smart fallback.
                self._no_face_count[tid] = self._no_face_count.get(tid, 0) + 1
                if self._no_face_count[tid] >= 5:
                    # Face not detected for 5+ detection frames.
                    # Use REAL last direction AND pitch to decide:
                    #   - Previous pitch was genuinely extreme (< -55°)
                    #     → looking_down_extreme
                    #   - Previous direction was looking_down
                    #     → keep as looking_down (writing posture)
                    #   - Otherwise → head turned sideways → looking_around
                    prev_dir = self._last_head_direction.get(tid, "forward")
                    prev_pitch = self._last_head_pitch.get(tid, 0.0)
                    head_was_extreme_down = (
                        prev_dir == "looking_down_extreme"
                        or prev_pitch < -40  # match extreme_pitch_threshold
                    )
                    head_was_looking_down = (
                        prev_dir == "looking_down"
                        or (-45 <= prev_pitch < -15)
                    )
                    if head_was_extreme_down:
                        # Maintain extreme — face gone means head tilted further
                        fallback_dir = "looking_down_extreme"
                        fallback_pitch = -60.0
                        fallback_score = 0.9
                    elif head_was_looking_down:
                        # Normal writing posture — do NOT escalate to extreme
                        fallback_dir = "looking_down"
                        fallback_pitch = -30.0
                        fallback_score = 0.2
                    else:
                        fallback_dir = "looking_around"
                        fallback_pitch = 0.0
                        fallback_score = 0.7
                    head_data[tid] = {
                        "direction": fallback_dir,
                        "yaw": 0, "pitch": fallback_pitch,
                        "score": fallback_score,
                    }
                else:
                    head_data[tid] = {
                        "direction": "forward", "yaw": 0, "pitch": 0, "score": 0.0
                    }

        return head_data

    # ─── Behavior Classification ──────────────────────────────

    def _classify_behavior(
        self,
        direction: str,
        objects: list[dict],
        interaction_score: float,
        student_bbox: tuple = None,
        all_students: list[dict] = None,
        current_tid: int = None,
        frame_shape: tuple = None,
        head_yaw: float = 0.0,
        head_pitch: float = 0.0,
    ) -> str:
        """
        Classify student behavior using multiple signals:
        1. Phone detection (highest priority)
        2. Leaning to copy (body proximity + head direction)
        3. Book held up (suspicious)
        4. Looking around (head turned sideways)
        5. Normal sitting (default)
        """
        has_phone = any(o.get("label") == "phone" for o in objects)

        # ── Close-up face guard ──
        # When a SINGLE student fills most of the frame, head pose ANGLES
        # from MediaPipe can be noisy for small deviations. But LARGE
        # deviations (clearly looking down, left, right) are still reliable.
        # Only override UNCERTAIN directions (small lateral/up), NOT:
        #   - looking_down / looking_down_extreme (genuine downward tilt)
        #   - looking_around (face not detected = head genuinely turned)
        if student_bbox and frame_shape:
            _, _, sw, sh = student_bbox
            fh, fw = frame_shape[:2]
            area_ratio = (sw * sh) / (fw * fh)
            if area_ratio > 0.60:
                # Preserve genuine directions — only override uncertain ones
                preserve_directions = (
                    "looking_down", "looking_down_extreme",
                    "looking_around",
                )
                if direction not in preserve_directions:
                    direction = "forward"

        # ── Phone Usage (highest priority) ──
        if has_phone:
            return BEHAVIOR_PHONE

        # ── Leaning to Copy detection ──
        # Three independent triggers (ANY one is enough):
        # 1. Close proximity + head turned TOWARD specific neighbor
        # 2. Significant body overlap (>25%) + head turned TOWARD neighbor
        # 3. Very close centers (<1× avg width) + head toward neighbor
        # KEY PRINCIPLE: ALL checks require head to be turned TOWARD
        # a specific neighbor. Looking down at own paper is NOT copying.
        is_leaning = False
        if student_bbox and all_students and current_tid is not None:
            sx, sy, sw, sh = student_bbox
            scx = sx + sw / 2
            scy = sy + sh / 2

            for other in all_students:
                if other["track_id"] == current_tid:
                    continue
                ox, oy, ow, oh = other["bbox"]
                ocx = ox + ow / 2
                ocy = oy + oh / 2

                neighbor_is_left = ocx < scx

                # ── Same-row validation ──
                # Skip this neighbor if they're in a DIFFERENT row.
                # In classroom videos, back-row students' bboxes overlap
                # with front-row due to camera perspective, causing false
                # "Leaning to Copy" between students in different rows.
                # Two students are in the same row if their vertical
                # center distance is small relative to their heights.
                max_h = max(sh, oh)
                dist_y = abs(scy - ocy)
                if dist_y > max_h * 0.6:
                    continue  # different row — skip


                # ── Measure proximity ──
                # Use MODERATE expansion (20%) — 40% was too aggressive
                expand = 0.20
                ex_sw = sw * (1 + expand)
                ex_sh = sh * (1 + expand)
                ex_ow = ow * (1 + expand)
                ex_oh = oh * (1 + expand)

                dist_x = abs(scx - ocx)

                # Check 1: Proximity + head turned TOWARD neighbor
                close_enough = (
                    dist_x < (ex_sw + ex_ow) * 0.5
                    and dist_y < max(ex_sh, ex_oh) * 0.8
                )

                if close_enough:
                    # Head toward neighbor: strict direction check OR
                    # yaw-based check (catches looking_down + sideways lean,
                    # i.e. student looking down at neighbor's paper)
                    head_toward = (
                        (neighbor_is_left and direction in (
                            "looking_left", "left",
                        ))
                        or (not neighbor_is_left and direction in (
                            "looking_right", "right",
                        ))
                        # Soft: looking down but yaw shows lateral lean
                        # toward neighbor (copying from their paper)
                        or (direction in ("looking_down", "looking_down_extreme")
                            and (
                                (neighbor_is_left and head_yaw < -5)
                                or (not neighbor_is_left and head_yaw > 5)
                            ))
                    )
                    if head_toward:
                        is_leaning = True
                        break

                # ── Compute body bbox overlap ──
                ex_sx = scx - ex_sw / 2
                ex_sy = scy - ex_sh / 2
                ex_ox = ocx - ex_ow / 2
                ex_oy = ocy - ex_oh / 2

                overlap_x1 = max(ex_sx, ex_ox)
                overlap_y1 = max(ex_sy, ex_oy)
                overlap_x2 = min(ex_sx + ex_sw, ex_ox + ex_ow)
                overlap_y2 = min(ex_sy + ex_sh, ex_oy + ex_oh)

                has_overlap = overlap_x2 > overlap_x1 and overlap_y2 > overlap_y1
                overlap_ratio = 0.0
                if has_overlap:
                    overlap_area = (overlap_x2 - overlap_x1) * (overlap_y2 - overlap_y1)
                    student_area = ex_sw * ex_sh
                    overlap_ratio = overlap_area / max(student_area, 1)

                # ── Check 2: Significant body overlap + head toward neighbor ──
                if overlap_ratio > 0.25:
                    head_toward = (
                        (neighbor_is_left and direction in (
                            "looking_left", "left",
                        ))
                        or (not neighbor_is_left and direction in (
                            "looking_right", "right",
                        ))
                        or (direction in ("looking_down", "looking_down_extreme")
                            and (
                                (neighbor_is_left and head_yaw < -5)
                                or (not neighbor_is_left and head_yaw > 5)
                            ))
                    )
                    if head_toward:
                        is_leaning = True
                        break

                # ── Check 3: Very close center distance + head toward ──
                avg_w = (sw + ow) / 2
                center_dist = (dist_x ** 2 + dist_y ** 2) ** 0.5
                if center_dist < avg_w * 1.0:
                    head_toward = (
                        (neighbor_is_left and direction in (
                            "looking_left", "left",
                        ))
                        or (not neighbor_is_left and direction in (
                            "looking_right", "right",
                        ))
                        or (direction in ("looking_down", "looking_down_extreme")
                            and (
                                (neighbor_is_left and head_yaw < -5)
                                or (not neighbor_is_left and head_yaw > 5)
                            ))
                    )
                    if head_toward:
                        is_leaning = True
                        break

                # ── Check 4: Very high body overlap — body physically
                # shifted into neighbor's space. Any non-forward direction
                # (including looking_down) means looking at THEIR paper. ──
                if overlap_ratio > 0.40 and direction != "forward":
                    is_leaning = True
                    break

        if is_leaning and current_tid is not None:
            self._leaning_streak[current_tid] = self._leaning_streak.get(current_tid, 0) + 1
            if self._leaning_streak[current_tid] >= 2:
                return BEHAVIOR_LEANING
            # Not enough consecutive frames yet — don't label as leaning
        elif current_tid is not None:
            self._leaning_streak[current_tid] = 0

        # ── Book Usage ──
        # Multi-factor verification to distinguish REAL books from exam copies:
        #   Books: compact, portrait/square shape, held up or open on desk
        #   Exam copies: thin, wide/long, flat on desk
        BOOK_MIN_CONFIDENCE = 0.22   # match global YOLO threshold — if detected, trust it
        BOOK_MAX_ASPECT = 2.2        # w/h — open books can be slightly wider
        BOOK_MIN_HEIGHT_RATIO = 0.05 # book height must be ≥ 5% of student height
        if student_bbox:
            sx, sy, sw, sh = student_bbox
            sx2, sy2 = sx + sw, sy + sh
            for obj in objects:
                if obj.get("label") != "book":
                    continue
                ox1, oy1, ox2, oy2 = obj["xyxy"]
                book_conf = obj.get("confidence", 0.0)

                # Check 1: Confidence must be high enough
                if book_conf < BOOK_MIN_CONFIDENCE:
                    continue

                # Check 2: Book aspect ratio (width / height)
                bw = ox2 - ox1
                bh = oy2 - oy1
                book_aspect = bw / max(bh, 1)
                if book_aspect > BOOK_MAX_ASPECT:
                    continue  # too wide/flat — likely an exam copy

                # Check 3: Book must be thick enough (not a thin paper)
                if bh < sh * BOOK_MIN_HEIGHT_RATIO:
                    continue  # too thin — exam copy lying flat

                # Removed Check 4: Book area must be small relative to student.
                # A book held close to the webcam can have a larger bounding box 
                # than the student's face/torso. YOLO confidence and shape checks
                # are enough to verify it.

                # Passed ALL checks → real book
                # (Note: proximity/overlap to student is already verified by
                # _get_objects_for_student which uses a 30%-expanded bbox
                # and closest-student matching. No need to re-check here.)
                return BEHAVIOR_BOOK

        # ── Looking Down Extreme ──
        # When student's head is tilted >45° down, they are likely:
        #   - Reading hidden notes/cheat sheet under the desk
        #   - Looking at a phone in their lap
        #   - Reading material stashed below the desk
        # This is DISTINCT from normal "looking_down" (writing) and
        # more suspicious than generic "looking_around" (glancing sideways).
        if direction == "looking_down_extreme":
            return BEHAVIOR_LOOKING_DOWN_EXTREME

        # ── Looking Around ──
        # looking_down is NOT included — students look down at their paper to write.
        if direction in ("looking_left", "looking_right",
                         "looking_up",
                         "looking_around",
                         "left", "right", "up"):
            return BEHAVIOR_LOOKING

        return BEHAVIOR_NORMAL



    # ─── Per-Student Object Scoring ───────────────────────────

    @staticmethod
    def _bbox_overlap(bbox1: tuple, xyxy: tuple) -> float:
        """Compute overlap ratio between person bbox (x,y,w,h) and object (x1,y1,x2,y2)."""
        sx, sy, sw, sh = bbox1
        ox1, oy1, ox2, oy2 = xyxy

        sx1, sy1, sx2, sy2 = sx, sy, sx + sw, sy + sh

        # Expand person bbox by 30%
        ew, eh = sw * 0.3, sh * 0.3
        sx1 -= ew
        sy1 -= eh
        sx2 += ew
        sy2 += eh

        ix1 = max(sx1, ox1)
        iy1 = max(sy1, oy1)
        ix2 = min(sx2, ox2)
        iy2 = min(sy2, oy2)

        if ix1 >= ix2 or iy1 >= iy2:
            return 0.0

        intersection = (ix2 - ix1) * (iy2 - iy1)
        obj_area = max((ox2 - ox1) * (oy2 - oy1), 1)
        return intersection / obj_area

    def _compute_per_student_object_scores(
        self, students: list[dict], objects: list[dict]
    ) -> dict[int, float]:
        """Assign each object to ONLY the closest student (prevents bleeding)."""
        scores: dict[int, float] = {tid: 0.0 for tid in [s["track_id"] for s in students]}

        for obj in objects:
            ox1, oy1, ox2, oy2 = obj["xyxy"]
            obj_cx, obj_cy = (ox1 + ox2) / 2, (oy1 + oy2) / 2

            best_tid = None
            best_dist = float("inf")

            for student in students:
                overlap = self._bbox_overlap(student["bbox"], obj["xyxy"])
                if overlap > 0.1:
                    sx, sy, sw, sh = student["bbox"]
                    scx, scy = sx + sw / 2, sy + sh / 2
                    dist = ((scx - obj_cx) ** 2 + (scy - obj_cy) ** 2) ** 0.5
                    if dist < best_dist:
                        best_dist = dist
                        best_tid = student["track_id"]

            if best_tid is not None:
                scores[best_tid] = max(scores[best_tid], round(obj["confidence"], 4))

        return scores

    def _get_objects_for_student(
        self, student: dict, objects: list[dict], all_students: list[dict] = None
    ) -> list[dict]:
        """Return objects assigned to this student (closest match only)."""
        result = []
        sx, sy, sw, sh = student["bbox"]
        scx, scy = sx + sw / 2, sy + sh / 2

        for obj in objects:
            overlap = self._bbox_overlap(student["bbox"], obj["xyxy"])
            if overlap <= 0.0:
                continue

            # Check if THIS student is the closest to the object
            if all_students:
                ox1, oy1, ox2, oy2 = obj["xyxy"]
                obj_cx, obj_cy = (ox1 + ox2) / 2, (oy1 + oy2) / 2
                my_dist = ((scx - obj_cx) ** 2 + (scy - obj_cy) ** 2) ** 0.5

                is_closest = True
                for other in all_students:
                    if other["track_id"] == student.get("track_id"):
                        continue
                    other_overlap = self._bbox_overlap(other["bbox"], obj["xyxy"])
                    if other_overlap > 0.1:
                        osx, osy, osw, osh = other["bbox"]
                        other_dist = ((osx + osw/2 - obj_cx)**2 + (osy + osh/2 - obj_cy)**2)**0.5
                        if other_dist < my_dist:
                            is_closest = False
                            break
                if not is_closest:
                    continue

            result.append(obj)
        return result

    # ─── Behavioral Time Tracking ─────────────────────────────

    def _update_behavior_time(self, tid: int, dt: float, behavior: str):
        """Accumulate per-student time in each behavior state."""
        if tid not in self.behavior_time:
            self.behavior_time[tid] = {
                "normal_sitting": 0.0,
                "phone_usage": 0.0,
                "book_usage": 0.0,
                "looking_around": 0.0,
                "leaning_to_copy": 0.0,
                "looking_down_extreme": 0.0,
            }

        bt = self.behavior_time[tid]
        if behavior == BEHAVIOR_PHONE:
            bt["phone_usage"] += dt
        elif behavior == BEHAVIOR_BOOK:
            bt["book_usage"] += dt
        elif behavior == BEHAVIOR_LEANING:
            bt["leaning_to_copy"] += dt
        elif behavior == BEHAVIOR_LOOKING:
            bt["looking_around"] += dt
        elif behavior == BEHAVIOR_LOOKING_DOWN_EXTREME:
            bt["looking_down_extreme"] += dt
        else:
            bt["normal_sitting"] += dt

    def _merge_fragmented_ids(self):
        """
        Post-processing cleanup: remove ghost students that were tracked
        for too few frames to be considered real.
        """
        # Find valid IDs: students tracked for enough frames
        valid_ids = set(
            tid for tid, count in self._student_frame_counts.items()
            if count >= self.MIN_FRAMES_FOR_ACTIVE
        )

        if not valid_ids:
            return

        scorer = self.risk_scorer

        # Remove scorer entries for ghost IDs
        for tid in list(scorer.score_history.keys()):
            if tid not in valid_ids:
                del scorer.score_history[tid]

        # Remove behavior_time entries for ghost IDs
        for tid in list(self.behavior_time.keys()):
            if tid not in valid_ids:
                del self.behavior_time[tid]

        # Remove evidence entries for ghost IDs
        self.evidence_files = [
            ev for ev in self.evidence_files
            if ev.get("student_id") in valid_ids
        ]

    def _remap_ids_to_sequential(self):
        """
        Remap all remaining student IDs to sequential 1..N.

        After ghost filtering, valid IDs might be e.g. {3, 7, 12}.
        This remaps them to {1, 2, 3} so reports always show
        Student 1, Student 2, Student 3, ... with no gaps.

        Remaps: behavior_time, risk_scorer data, evidence_files.
        """
        # Get all remaining valid IDs from behavior_time
        remaining_ids = sorted(self.behavior_time.keys())
        if not remaining_ids:
            return

        # Build mapping: old_id -> new_sequential_id
        id_map = {old: new for new, old in enumerate(remaining_ids, 1)}

        # 1. Remap behavior_time
        new_behavior_time: dict[int, dict] = {}
        for old_id, bt in self.behavior_time.items():
            new_behavior_time[id_map[old_id]] = bt
        self.behavior_time = new_behavior_time

        # 2. Remap risk_scorer internals
        scorer = self.risk_scorer

        new_history: dict = {}
        for old_id in list(scorer.score_history.keys()):
            if old_id in id_map:
                new_history[id_map[old_id]] = scorer.score_history[old_id]
        scorer.score_history = new_history

        new_violations: dict = {}
        for old_id in list(scorer.violation_counts.keys()):
            if old_id in id_map:
                new_violations[id_map[old_id]] = scorer.violation_counts[old_id]
        scorer.violation_counts = new_violations

        new_events: dict = {}
        for old_id in list(scorer.violation_events.keys()):
            if old_id in id_map:
                new_events[id_map[old_id]] = scorer.violation_events[old_id]
        scorer.violation_events = new_events

        # 3. Remap evidence files
        for ev in self.evidence_files:
            old_sid = ev.get("student_id")
            if old_sid in id_map:
                ev["student_id"] = id_map[old_sid]

        # 4. Remap student frame counts
        new_counts: dict[int, int] = {}
        for old_id, count in self._student_frame_counts.items():
            if old_id in id_map:
                new_counts[id_map[old_id]] = count
        self._student_frame_counts = new_counts

        print(f"  ✅ Remapped {len(remaining_ids)} student IDs to 1..{len(remaining_ids)}")
