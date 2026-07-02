"""
Risk Scoring Engine
Computes per-student cheating risk scores from multiple signals.
"""

import time
from collections import defaultdict


class RiskScorer:
    """
    Computes a composite risk score for each tracked student:

        Risk = w1*head_pose + w2*object + w3*movement + w4*interaction + w5*behavior_time

    Maintains temporal history for smoothing and generates severity labels.
    """

    SEVERITY_COLORS = {
        "normal":  (0, 200, 0),       # green
        "low":     (0, 200, 200),      # yellow
        "medium":  (0, 140, 255),      # orange
        "high":    (0, 0, 255),        # red
    }

    def __init__(self, config: dict | None = None):
        if config is None:
            from backend.config import SCORING
            config = SCORING

        self.weights = config.get("weights", {
            "head_pose": 0.30,
            "object": 0.35,
            "movement": 0.10,
            "interaction": 0.10,
            "behavior_time": 0.15,
        })
        self.severity_levels = config.get("severity_levels", {
            "normal":  (0.0, 0.3),
            "low":     (0.3, 0.5),
            "medium":  (0.5, 0.7),
            "high":    (0.7, 1.0),
        })
        self.temporal_window = config.get("temporal_window", 60)
        self.decay_factor = config.get("decay_factor", 0.92)
        self.violation_threshold = config.get("violation_threshold", 0.55)

        # Per-student state
        self.score_history: dict[int, list[float]] = defaultdict(list)
        self.violation_counts: dict[int, dict[str, int]] = defaultdict(
            lambda: {"head_pose": 0, "object": 0, "movement": 0, "interaction": 0}
        )
        self.violation_events: dict[int, list[dict]] = defaultdict(list)
        self.exam_start_time: float = time.time()

    def compute_score(
        self,
        student_id: int,
        head_pose_score: float = 0.0,
        object_score: float = 0.0,
        movement_score: float = 0.0,
        interaction_score: float = 0.0,
        frame_number: int = 0,
        behavior_time: dict = None,
    ) -> dict:
        """
        Compute composite risk score for a student.

        Returns:
            {
                "student_id": int,
                "risk_score": float,           # 0.0 – 1.0
                "severity": str,               # normal / low / medium / high
                "severity_color": (B, G, R),
                "component_scores": dict,
                "smoothed_score": float,
                "violations": dict,
            }
        """
        w = self.weights
        bt_score = self._compute_behavior_time_score(behavior_time)
        raw_score = (
            w.get("head_pose", 0.30)    * head_pose_score +
            w.get("object", 0.35)       * object_score +
            w.get("movement", 0.10)     * movement_score +
            w.get("interaction", 0.10)  * interaction_score +
            w.get("behavior_time", 0.15) * bt_score
        )
        raw_score = min(max(raw_score, 0.0), 1.0)

        # Record score in history
        self.score_history[student_id].append(raw_score)
        if len(self.score_history[student_id]) > self.temporal_window:
            self.score_history[student_id] = (
                self.score_history[student_id][-self.temporal_window:]
            )

        # Temporal smoothing with exponential weighting
        smoothed = self._smooth_score(student_id)

        # Track violations
        self._track_violations(
            student_id, head_pose_score, object_score,
            movement_score, interaction_score, frame_number,
        )

        severity = self._get_severity(smoothed)

        return {
            "student_id": student_id,
            "risk_score": round(raw_score, 4),
            "severity": severity,
            "severity_color": self.SEVERITY_COLORS.get(severity, (200, 200, 200)),
            "component_scores": {
                "head_pose":      round(head_pose_score, 4),
                "object":         round(object_score, 4),
                "movement":       round(movement_score, 4),
                "interaction":    round(interaction_score, 4),
                "behavior_time":  round(bt_score, 4),
            },
            "smoothed_score": round(smoothed, 4),
            "violations": dict(self.violation_counts[student_id]),
        }

    @staticmethod
    def _compute_behavior_time_score(behavior_time: dict | None) -> float:
        """
        Convert accumulated behavior time into a risk score (0.0 – 1.0).

        Logic (aggressive — risk rises fast for clear cheating):
        - phone_usage:            1s grace → ramps over 3s → caps at 1.0
        - book_usage:             1s grace → ramps over 4s → caps at 1.0
        - leaning_to_copy:        1s grace → ramps over 4s → caps at 1.0
        - looking_down_extreme:   1s grace → ramps over 3s → caps at 0.9
          (>45° head tilt = reading hidden notes/phone in lap)
        - looking_around:         2s grace → ramps over 5s → caps at 0.6

        Returns the MAX of all scores (worst behavior dominates).
        """
        if not behavior_time:
            return 0.0

        # ── Phone Usage ──
        phone_time = behavior_time.get("phone_usage", 0.0)
        phone_score = min(max(0, phone_time - 1.0) / 3.0, 1.0)

        # ── Book Usage ──
        book_time = behavior_time.get("book_usage", 0.0)
        book_score = min(max(0, book_time - 1.0) / 4.0, 1.0)

        # ── Leaning to Copy ──
        leaning_time = behavior_time.get("leaning_to_copy", 0.0)
        leaning_score = min(max(0, leaning_time - 1.0) / 4.0, 1.0)

        # ── Looking Down Extreme ──
        # Grace: first 1s free (might glance down briefly)
        # Ramp:  1s → 4s  maps to  0.0 → 0.9
        # Rationale: >45° downward = reading hidden notes, phone in lap,
        #            or cheat sheet under desk. Very suspicious.
        down_extreme_time = behavior_time.get("looking_down_extreme", 0.0)
        down_extreme_score = min(max(0, down_extreme_time - 1.0) / 3.0, 1.0) * 0.9

        # ── Looking Around ──
        looking_time = behavior_time.get("looking_around", 0.0)
        looking_score = min(max(0, looking_time - 2.0) / 5.0, 1.0) * 0.6

        return max(phone_score, book_score, leaning_score, down_extreme_score, looking_score)

    def _smooth_score(self, student_id: int) -> float:
        """Exponentially weighted moving average of recent scores."""
        history = self.score_history[student_id]
        if not history:
            return 0.0

        weights = [self.decay_factor ** i for i in range(len(history) - 1, -1, -1)]
        total_weight = sum(weights)
        if total_weight == 0:
            return 0.0
        return sum(s * w for s, w in zip(history, weights)) / total_weight

    def _track_violations(
        self, student_id: int,
        head_pose: float, obj: float, movement: float, interaction: float,
        frame_number: int,
    ):
        """Count violations when component scores exceed thresholds."""
        threshold = self.violation_threshold
        elapsed = time.time() - self.exam_start_time

        for component, score in [
            ("head_pose", head_pose),
            ("object", obj),
            ("movement", movement),
            ("interaction", interaction),
        ]:
            if score > threshold:
                self.violation_counts[student_id][component] += 1
                self.violation_events[student_id].append({
                    "type": component,
                    "score": round(score, 4),
                    "frame": frame_number,
                    "timestamp": round(elapsed, 2),
                })

    def _get_severity(self, score: float) -> str:
        for level, (lo, hi) in self.severity_levels.items():
            if lo <= score < hi:
                return level
        return "high" if score >= 0.7 else "normal"

    def get_student_summary(self, student_id: int) -> dict:
        """Return full summary for a student."""
        history = self.score_history.get(student_id, [])
        return {
            "student_id": student_id,
            "avg_risk": round(sum(history) / len(history), 4) if history else 0.0,
            "max_risk": round(max(history), 4) if history else 0.0,
            "total_frames": len(history),
            "violations": dict(self.violation_counts.get(student_id, {})),
            "events": self.violation_events.get(student_id, []),
        }

    def get_all_summaries(self, behavior_time: dict = None) -> list[dict]:
        """Return summaries for all *active* tracked students.
        Filters out ghost tracks (too few frames or too little time).
        """
        all_ids = set(self.score_history.keys())
        summaries = []
        for sid in sorted(all_ids):
            history = self.score_history.get(sid, [])
            # Must be tracked for at least 30 frames (~1 second at 30fps)
            if len(history) < 30:
                continue
            # Must have at least 2 seconds of behavior time
            if behavior_time:
                bt = behavior_time.get(sid, {})
                total_time = sum(bt.values()) if bt else 0
                if total_time < 2.0:
                    continue
            summaries.append(self.get_student_summary(sid))
        return summaries

    def compute_behavior_time_risk(
        self, behavior_time: dict, exam_duration: float
    ) -> dict[int, float]:
        """
        Compute final risk scores based on BEHAVIOR TIME durations.

        Formula:
            risk = (phone_time×3.0 + book_time×2.0 + leaning_time×2.5 + looking_time×1.0) / exam_duration
            Capped at 1.0

        This is used for the final report — not for real-time display.
        """
        results: dict[int, float] = {}
        if exam_duration <= 0:
            return results

        for sid, bt in behavior_time.items():
            phone = bt.get("phone_usage", 0.0)
            book = bt.get("book_usage", 0.0)
            leaning = bt.get("leaning_to_copy", 0.0)
            looking = bt.get("looking_around", 0.0)
            down_extreme = bt.get("looking_down_extreme", 0.0)

            weighted = (
                phone * 3.0
                + book * 2.0
                + leaning * 2.5
                + down_extreme * 2.5
                + looking * 1.0
            )
            risk = min(weighted / exam_duration, 1.0)
            results[sid] = round(risk, 4)

        return results

    def reset(self):
        """Reset all scoring state."""
        self.score_history.clear()
        self.violation_counts.clear()
        self.violation_events.clear()
        self.exam_start_time = time.time()
