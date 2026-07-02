"""
Head Pose Detector
Uses MediaPipe Face Mesh to extract head pose angles and a trained
classifier to determine gaze direction.
"""

import os
import math
import numpy as np
import joblib
import cv2
import mediapipe as mp


class HeadPoseDetector:
    """
    Detects faces in a video frame, estimates yaw/pitch/roll via
    MediaPipe Face Mesh solvePnP, and classifies the gaze direction
    using the trained XGBoost model.
    """

    # 3D model points for a generic face (nose tip, chin, eye corners, mouth corners)
    _MODEL_POINTS = np.array([
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -330.0, -65.0),      # Chin
        (-225.0, 170.0, -135.0),   # Left eye left corner
        (225.0, 170.0, -135.0),    # Right eye right corner
        (-150.0, -150.0, -125.0),  # Left mouth corner
        (150.0, -150.0, -125.0),   # Right mouth corner
    ], dtype=np.float64)

    # Corresponding MediaPipe Face Mesh landmark indices
    _LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

    # Iris landmarks (available when refine_landmarks=True)
    # Right iris: 468-472, Left iris: 473-477
    # Eye corner landmarks for reference
    _RIGHT_EYE_CORNERS = (33, 133)    # inner, outer
    _LEFT_EYE_CORNERS = (362, 263)     # inner, outer
    _RIGHT_IRIS_CENTER = 468
    _LEFT_IRIS_CENTER = 473

    def __init__(self):
        from backend.config import HEAD_POSE, OBJECT_DETECTION
        self.config = HEAD_POSE

        # MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=10,      # match MAX_STUDENTS_CAP
            refine_landmarks=True,
            min_detection_confidence=self.config.get("min_detection_confidence", 0.5),
            min_tracking_confidence=self.config.get("min_tracking_confidence", 0.5),
        )

        # Load trained classifier, scaler, label encoder
        models_dir = os.path.dirname(os.path.abspath(__file__))

        clf_path = os.path.join(models_dir, "head_pose_classifier.pkl")
        scaler_path = os.path.join(models_dir, "head_pose_scaler.pkl")
        encoder_path = os.path.join(models_dir, "head_pose_label_encoder.pkl")

        if os.path.exists(clf_path):
            try:
                self.classifier = joblib.load(clf_path)
                self.scaler = joblib.load(scaler_path)
                self.label_encoder = joblib.load(encoder_path)
                # Validate classifier works with a quick test prediction
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    test_features = np.zeros((1, 8))
                    if hasattr(self.scaler, 'transform'):
                        scaled = self.scaler.transform(test_features)
                        pred = self.classifier.predict(scaled)
                        label = self.label_encoder.inverse_transform([pred[0]])[0]
                        # DummyClassifier always predicts same class — unreliable
                        if hasattr(self.classifier, 'strategy'):
                            raise ValueError("DummyClassifier detected — using rule-based")
                    self._has_classifier = True
                    print("  ✅ Head pose classifier loaded")
            except Exception:
                self.classifier = None
                self.scaler = None
                self.label_encoder = None
                self._has_classifier = False
                print("  ⚠️  Head pose classifier incompatible — using rule-based detection")
        else:
            self.classifier = None
            self.scaler = None
            self.label_encoder = None
            self._has_classifier = False
            print("  ⚠️  Head pose classifier not found — using rule-based fallback")

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Detect faces and estimate head pose for each.

        Args:
            frame: BGR image (numpy array)

        Returns:
            List of dicts, one per detected face:
            {
                "bbox": (x, y, w, h),
                "yaw": float,
                "pitch": float,
                "roll": float,
                "direction": str,     # forward, looking_left, etc.
                "score": float,       # 0.0 (normal) – 1.0 (suspicious)
            }
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        detections: list[dict] = []

        if not results.multi_face_landmarks:
            return detections

        for face_landmarks in results.multi_face_landmarks:
            # Extract key landmark pixel coordinates
            landmarks_2d = []
            all_x, all_y = [], []

            for idx in self._LANDMARK_IDS:
                lm = face_landmarks.landmark[idx]
                px, py = int(lm.x * w), int(lm.y * h)
                landmarks_2d.append((px, py))

            # Gather all landmarks for bounding box
            for lm in face_landmarks.landmark:
                all_x.append(int(lm.x * w))
                all_y.append(int(lm.y * h))

            # Bounding box
            x_min, x_max = max(0, min(all_x)), min(w, max(all_x))
            y_min, y_max = max(0, min(all_y)), min(h, max(all_y))
            bw, bh = x_max - x_min, y_max - y_min

            # Skip tiny detections (noise)
            if bw < 30 or bh < 30:
                continue

            bbox = (x_min, y_min, bw, bh)

            # Estimate yaw / pitch / roll via solvePnP
            yaw, pitch, roll = self._estimate_pose(
                np.array(landmarks_2d, dtype=np.float64), w, h
            )

            # Classify direction
            direction = self._classify_direction(yaw, pitch, roll)

            # Compute suspicion score (head pose + gaze)
            head_score = self._compute_score(yaw, pitch, direction)
            gaze_score = self._compute_gaze_score(face_landmarks, w, h)

            # Combined score: max of head pose and gaze
            # This catches students who look with eyes without turning head
            combined_score = max(head_score, gaze_score * 0.8) if gaze_score > 0.3 else head_score

            detections.append({
                "bbox": bbox,
                "yaw": round(float(yaw), 2),
                "pitch": round(float(pitch), 2),
                "roll": round(float(roll), 2),
                "direction": direction,
                "score": round(float(combined_score), 4),
                "gaze_score": round(float(gaze_score), 4),
            })

        # Apply NMS to merge overlapping face detections
        detections = self._non_max_suppression(detections, iou_threshold=0.4)

        return detections

    # ─── Internals ───────────────────────────────────────────────

    def _estimate_pose(
        self, image_points: np.ndarray, frame_w: int, frame_h: int
    ) -> tuple[float, float, float]:
        """Estimate yaw, pitch, roll via PnP solve."""
        focal_length = frame_w
        center = (frame_w / 2, frame_h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rotation_vec, translation_vec = cv2.solvePnP(
            self._MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return 0.0, 0.0, 0.0

        rotation_mat, _ = cv2.Rodrigues(rotation_vec)

        # ── Extract Euler angles directly from rotation matrix ──
        # This avoids the 180° ambiguity issues with cv2.RQDecomp3x3.
        # Using ZYX (Tait-Bryan) convention:
        #   yaw   = rotation around Y axis (left/right turn)
        #   pitch = rotation around X axis (up/down nod)
        #   roll  = rotation around Z axis (head tilt)

        sy = math.sqrt(rotation_mat[0, 0] ** 2 + rotation_mat[1, 0] ** 2)
        singular = sy < 1e-6

        if not singular:
            pitch = math.atan2(-rotation_mat[2, 0], sy)
            yaw = math.atan2(rotation_mat[1, 0], rotation_mat[0, 0])
            roll = math.atan2(rotation_mat[2, 1], rotation_mat[2, 2])
        else:
            pitch = math.atan2(-rotation_mat[2, 0], sy)
            yaw = math.atan2(-rotation_mat[1, 2], rotation_mat[1, 1])
            roll = 0.0

        # Convert radians to degrees
        yaw = math.degrees(yaw)
        pitch = math.degrees(pitch)
        roll = math.degrees(roll)

        return yaw, pitch, roll

    def _classify_direction(self, yaw: float, pitch: float, roll: float) -> str:
        """Classify head direction using the trained model or rule-based fallback."""
        if self._has_classifier:
            abs_yaw = abs(yaw)
            abs_pitch = abs(pitch)
            head_deviation = math.sqrt(yaw ** 2 + pitch ** 2)
            yaw_pitch_ratio = abs_yaw / (abs_pitch + 1e-6)
            is_lateral = 1.0 if abs_yaw > abs_pitch else 0.0

            features = np.array([[
                yaw, pitch, roll, abs_yaw, abs_pitch,
                head_deviation, yaw_pitch_ratio, is_lateral,
            ]])

            features_scaled = self.scaler.transform(features)
            prediction = self.classifier.predict(features_scaled)[0]
            direction = self.label_encoder.inverse_transform([prediction])[0]

            # Safety override: if yaw clearly exceeds the threshold,
            # FORCE lateral direction regardless of what the model predicts.
            # This catches cases where the model says "looking_down" or "forward"
            # but the head is clearly turned sideways (e.g., looking right+down).
            yaw_thresh = self.config.get("yaw_threshold", 20)
            if abs_yaw > yaw_thresh and direction not in ("looking_left", "looking_right"):
                if yaw < 0:
                    direction = "looking_left"
                else:
                    direction = "looking_right"

            # Safety override: extreme downward pitch (>45°).
            # The classifier only outputs "looking_down" (not "_extreme"),
            # so we force it when pitch clearly indicates extreme tilt.
            # 45° is high enough to avoid flagging normal writing posture
            # (which is typically 30-40°).
            extreme_pitch = self.config.get("extreme_pitch_threshold", 45)
            if pitch < -extreme_pitch:
                direction = "looking_down_extreme"

            return direction

        # Rule-based fallback
        yaw_thresh = self.config.get("yaw_threshold", 20)
        pitch_thresh = self.config.get("pitch_threshold", 30)
        extreme_pitch = self.config.get("extreme_pitch_threshold", 45)

        if yaw < -yaw_thresh:
            return "looking_left"
        elif yaw > yaw_thresh:
            return "looking_right"
        elif pitch < -extreme_pitch:
            return "looking_down_extreme"
        elif pitch < -pitch_thresh:
            return "looking_down"
        elif pitch > pitch_thresh:
            return "looking_up"
        return "forward"

    def _compute_score(self, yaw: float, pitch: float, direction: str) -> float:
        """
        Compute a head-pose suspicion score (0.0 – 1.0).
        0.0 = looking straight ahead, 1.0 = extreme look-away.

        Uses a dead zone + non-linear curve to reduce false positives:
        - Angles below dead_zone degrees → 0.0 (natural head movement)
        - Angles above dead_zone → non-linear ramp to 1.0
        """
        # Forward or normal looking_down (writing posture) → no risk
        if direction in ("forward", "looking_down"):
            return 0.0

        yaw_thresh = self.config.get("yaw_threshold", 40)
        pitch_thresh = self.config.get("pitch_threshold", 35)
        dead_zone = self.config.get("score_dead_zone", 15)

        # Apply dead zone — small natural head turns produce zero score
        effective_yaw = max(0, abs(yaw) - dead_zone)
        effective_pitch = max(0, abs(pitch) - dead_zone)

        # Compute ratio after dead zone removal
        effective_yaw_range = max(yaw_thresh - dead_zone, 1)
        effective_pitch_range = max(pitch_thresh - dead_zone, 1)

        yaw_ratio = min(effective_yaw / effective_yaw_range, 1.0)
        pitch_ratio = min(effective_pitch / effective_pitch_range, 1.0)

        # Non-linear curve (squared) — only truly suspicious looks get high scores
        score = max(yaw_ratio, pitch_ratio) ** 2
        return min(max(score, 0.0), 1.0)

    def _compute_gaze_score(self, face_landmarks, frame_w: int, frame_h: int) -> float:
        """
        Compute gaze deviation score using iris landmarks.
        Measures how far the iris center is from the eye center.
        Returns 0.0 (looking straight) to 1.0 (looking fully sideways).
        """
        try:
            lm = face_landmarks.landmark

            # Get iris centers
            r_iris = lm[self._RIGHT_IRIS_CENTER]
            l_iris = lm[self._LEFT_IRIS_CENTER]

            # Get eye corners
            r_inner, r_outer = lm[self._RIGHT_EYE_CORNERS[0]], lm[self._RIGHT_EYE_CORNERS[1]]
            l_inner, l_outer = lm[self._LEFT_EYE_CORNERS[0]], lm[self._LEFT_EYE_CORNERS[1]]

            # Compute iris ratio for each eye (0=outer, 0.5=center, 1=inner)
            # Right eye
            r_eye_width = abs(r_inner.x - r_outer.x) + 1e-6
            r_iris_ratio = (r_iris.x - r_outer.x) / r_eye_width

            # Left eye
            l_eye_width = abs(l_outer.x - l_inner.x) + 1e-6
            l_iris_ratio = (l_iris.x - l_inner.x) / l_eye_width

            # Average deviation from center (0.5)
            r_deviation = abs(r_iris_ratio - 0.5) * 2  # normalize to 0-1
            l_deviation = abs(l_iris_ratio - 0.5) * 2

            avg_deviation = (r_deviation + l_deviation) / 2

            # Apply dead zone: small deviations (< 0.2) are normal
            if avg_deviation < 0.2:
                return 0.0

            # Scale: 0.2-0.8 → 0.0-1.0
            gaze_score = min((avg_deviation - 0.2) / 0.6, 1.0) ** 1.5

            return min(max(gaze_score, 0.0), 1.0)

        except (IndexError, AttributeError):
            return 0.0

    @staticmethod
    def _non_max_suppression(
        detections: list[dict], iou_threshold: float = 0.4
    ) -> list[dict]:
        """
        Merge overlapping face detections. If two face bboxes overlap
        more than iou_threshold, keep only the one with the higher score.
        """
        if len(detections) <= 1:
            return detections

        # Sort by score descending — keep best detections first
        detections = sorted(detections, key=lambda d: d["score"], reverse=True)

        keep: list[dict] = []

        for det in detections:
            x1, y1, w1, h1 = det["bbox"]

            is_duplicate = False
            for kept in keep:
                x2, y2, w2, h2 = kept["bbox"]

                # Compute IoU
                xa = max(x1, x2)
                ya = max(y1, y2)
                xb = min(x1 + w1, x2 + w2)
                yb = min(y1 + h1, y2 + h2)

                inter = max(0, xb - xa) * max(0, yb - ya)
                area1 = w1 * h1
                area2 = w2 * h2
                union = area1 + area2 - inter

                if union > 0 and inter / union > iou_threshold:
                    is_duplicate = True
                    break

            if not is_duplicate:
                keep.append(det)

        return keep
