"""
Multi-Student Tracker
Uses Deep SORT for detection-to-track matching with direct ID assignment.

No calibration or slot system — tracks all visible students dynamically.
Deep SORT's own track IDs are used directly, giving stable tracking
while allowing the camera to pan and detect new students at any time.
"""

import numpy as np
from collections import defaultdict


# Maximum students the system will track simultaneously
MAX_STUDENTS_CAP = 10


class StudentTracker:
    """
    Wraps Deep SORT for stable multi-student tracking.

    - Detects and tracks up to MAX_STUDENTS_CAP students at once
    - IDs are assigned by Deep SORT and stay stable as long as the
      student remains visible
    - Camera can freely pan/rotate — new students are picked up
      automatically
    """

    def __init__(self, config: dict | None = None):
        if config is None:
            from backend.config import TRACKING
            config = TRACKING

        from deep_sort_realtime.deepsort_tracker import DeepSort

        self.tracker = DeepSort(
            max_age=config.get("max_age", 30),
            n_init=config.get("n_init", 5),
            max_iou_distance=config.get("max_iou_distance", 0.5),
            max_cosine_distance=config.get("max_cosine_distance", 0.3),
            nn_budget=config.get("nn_budget", 100),
        )

        # Tracking state per student track ID
        self.student_positions: dict[int, list[tuple]] = defaultdict(list)
        self.student_zones: dict[int, list[str]] = defaultdict(list)
        self.movement_scores: dict[int, float] = defaultdict(float)

        self.current_frame = 0

    def update(self, detections: list[dict], frame: np.ndarray) -> list[dict]:
        """
        Update tracker with person detections.

        Returns list of dicts with Deep SORT track IDs:
            {
                "track_id": int,
                "bbox": (x, y, w, h),
                "center": (cx, cy),
                "movement_score": float,
                "zone": str,
            }
        """
        # Prepare detections for Deep SORT
        if not detections:
            raw_dets = []
        else:
            raw_dets = []
            for det in detections:
                x, y, w, h = det["bbox"]
                conf = det.get("confidence", det.get("score", 0.9))
                raw_dets.append(([x, y, w, h], conf, "student"))

        # Deep SORT matching
        tracks = self.tracker.update_tracks(raw_dets, frame=frame)
        self.current_frame += 1

        # Collect confirmed tracks
        confirmed = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = [int(v) for v in ltrb]
            w, h = x2 - x1, y2 - y1
            cx, cy = x1 + w // 2, y1 + h // 2
            tid = track.track_id

            confirmed.append({
                "track_id": tid,
                "bbox": (x1, y1, w, h),
                "center": (cx, cy),
            })

        # Cap to MAX_STUDENTS_CAP (keep the ones with largest bboxes = most visible)
        if len(confirmed) > MAX_STUDENTS_CAP:
            confirmed.sort(key=lambda c: c["bbox"][2] * c["bbox"][3], reverse=True)
            confirmed = confirmed[:MAX_STUDENTS_CAP]

        # Build output with movement and zone info
        tracked_students: list[dict] = []
        for data in confirmed:
            tid = data["track_id"]
            cx, cy = data["center"]

            # Record position history
            self.student_positions[tid].append((cx, cy))
            if len(self.student_positions[tid]) > 300:
                self.student_positions[tid] = self.student_positions[tid][-300:]

            # Compute movement score
            movement = self._compute_movement(tid)
            self.movement_scores[tid] = movement

            # Determine zone
            zone = self._determine_zone(cx, cy, frame.shape[1], frame.shape[0])
            self.student_zones[tid].append(zone)
            if len(self.student_zones[tid]) > 300:
                self.student_zones[tid] = self.student_zones[tid][-300:]

            tracked_students.append({
                "track_id": tid,
                "bbox": data["bbox"],
                "center": (cx, cy),
                "movement_score": round(movement, 4),
                "zone": zone,
            })

        return tracked_students

    # ─── Movement Scoring ─────────────────────────────────────────

    def _compute_movement(self, track_id: int) -> float:
        """Compute normalised movement score based on recent position variance."""
        positions = self.student_positions[track_id]
        if len(positions) < 5:
            return 0.0

        recent = positions[-30:]  # last ~1 second
        if len(recent) < 2:
            return 0.0

        pts = np.array(recent, dtype=np.float32)
        displacements = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        avg_disp = float(np.mean(displacements))

        # Dead zone: ignore tiny tracker jitter (< 3 pixels/frame)
        if avg_disp < 3.0:
            return 0.0

        # Normalise: 3 pixels/frame → ~0.0, ≥ 60 pixels/frame → 1.0
        return min((avg_disp - 3.0) / 57.0, 1.0)

    @staticmethod
    def _determine_zone(cx: int, cy: int, frame_w: int, frame_h: int) -> str:
        """Classify position into one of 9 grid zones."""
        col = "left" if cx < frame_w / 3 else ("center" if cx < 2 * frame_w / 3 else "right")
        row = "top" if cy < frame_h / 3 else ("middle" if cy < 2 * frame_h / 3 else "bottom")
        return f"{row}_{col}"

    def get_interaction_score(self, tracked: list[dict]) -> dict[int, float]:
        """
        Compute pairwise interaction score for each student.
        Only very close proximity (whispering distance) is suspicious.
        """
        scores: dict[int, float] = {}
        for i, s1 in enumerate(tracked):
            max_score = 0.0
            for j, s2 in enumerate(tracked):
                if i == j:
                    continue
                dist = np.linalg.norm(
                    np.array(s1["center"]) - np.array(s2["center"])
                )
                if dist < 200:
                    proximity_score = max(0.0, 1.0 - dist / 200.0)
                    max_score = max(max_score, proximity_score)
            scores[s1["track_id"]] = round(max_score, 4)
        return scores

    def reset(self):
        """Reset all tracking state, including Deep SORT's internal memory."""
        # Re-create Deep SORT so internal track memory is fully cleared
        from backend.config import TRACKING
        from deep_sort_realtime.deepsort_tracker import DeepSort
        config = TRACKING

        self.tracker = DeepSort(
            max_age=config.get("max_age", 30),
            n_init=config.get("n_init", 5),
            max_iou_distance=config.get("max_iou_distance", 0.5),
            max_cosine_distance=config.get("max_cosine_distance", 0.3),
            nn_budget=config.get("nn_budget", 100),
        )

        self.student_positions.clear()
        self.student_zones.clear()
        self.movement_scores.clear()
        self.current_frame = 0
