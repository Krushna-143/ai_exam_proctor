"""
Object Detector
Wraps YOLOv8 to detect prohibited objects (phones, books) in exam frames.

Strategy:
  - Uses pretrained YOLOv8s by default (trained on COCO, excellent phone/book detection)
  - If a fine-tuned model exists at backend/models/phone_book_best.pt, uses that instead
  - Includes aspect ratio heuristics to reduce phone/book confusion
"""

import os
import numpy as np


class ObjectDetector:
    """
    Detects prohibited objects (phones and books) in video frames.
    Uses YOLOv8s pretrained model for robust detection.
    """

    def __init__(self):
        from backend.config import OBJECT_DETECTION
        self.config = OBJECT_DETECTION

        from ultralytics import YOLO

        models_dir = os.path.dirname(os.path.abspath(__file__))

        # Priority: fine-tuned model > pretrained yolov8s
        fine_tuned = os.path.join(models_dir, "phone_book_best.pt")

        if os.path.exists(fine_tuned):
            chosen = fine_tuned
            self._is_custom = True
            print(f"  ✅ Object detector: fine-tuned model ({os.path.basename(chosen)})")
        else:
            # Use pretrained YOLOv8s — already knows 80 COCO classes including
            # 'cell phone' (class 67) and 'book' (class 73)
            chosen = "yolov8s.pt"
            self._is_custom = False
            print(f"  ✅ Object detector: pretrained YOLOv8s (cell phone + book)")

        self.model = YOLO(chosen)
        self.conf_threshold = self.config.get("confidence_threshold", 0.45)
        self.iou_threshold = self.config.get("iou_threshold", 0.5)
        self.img_size = self.config.get("img_size", 640)

        # Target classes we care about
        # For pretrained COCO model: "cell phone" → phone, "book" → book
        # For custom model: "phone" → phone, "book" → book
        self.target_classes = self.config.get("target_classes", {
            "cell phone": "phone",
            "book": "book",
        })

        # For pretrained model, only run inference on target class IDs
        # to speed up detection and avoid false positives from other classes
        if not self._is_custom:
            self._target_class_ids = self._get_coco_class_ids()
        else:
            self._target_class_ids = None

        # Detect best available device (MPS for M1 Mac, CUDA for NVIDIA, else CPU)
        import torch
        if torch.backends.mps.is_available():
            self._device = "mps"
        elif torch.cuda.is_available():
            self._device = "cuda"
        else:
            self._device = "cpu"
        print(f"    Object detector device: {self._device}")

    def _get_coco_class_ids(self) -> list[int]:
        """Get COCO class IDs for our target objects."""
        ids = []
        for cls_id, cls_name in self.model.names.items():
            if cls_name.lower() in self.target_classes:
                ids.append(cls_id)
        if ids:
            names = [self.model.names[i] for i in ids]
            print(f"    Filtering to classes: {names} (IDs: {ids})")
        return ids

    def detect_with_scores(self, frame: np.ndarray) -> tuple[list[dict], float]:
        """
        Detect prohibited objects in the frame.

        Returns:
            (detections, object_score)
            - detections: list of dicts with xyxy, label, confidence
            - object_score: 0.0–1.0 (max confidence of prohibited objects)
        """
        predict_kwargs = dict(
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            verbose=False,
            device=self._device,
        )

        # For pretrained model, filter to only target classes
        if self._target_class_ids:
            predict_kwargs["classes"] = self._target_class_ids

        results = self.model.predict(frame, **predict_kwargs)

        detections: list[dict] = []
        max_score = 0.0

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                cls_name = result.names.get(cls_id, "")

                mapped_label = self._map_class(cls_name)
                if mapped_label is None:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                w = abs(x2 - x1)
                h = abs(y2 - y1)

                # Aspect ratio correction for custom models
                if self._is_custom and w > 0 and h > 0:
                    aspect_ratio = h / w
                    mapped_label = self._correct_label_by_shape(
                        mapped_label, aspect_ratio, w, h
                    )

                # ── Exam copy filter (ALL models) ──
                # Exam copies are WIDE and FLAT (w/h > 1.8, thin height).
                # Real books are COMPACT (w/h < 1.8, thicker).
                # Filter out wide/flat "book" detections = exam papers.
                if mapped_label == "book" and w > 0 and h > 0:
                    book_wh_ratio = w / max(h, 1)
                    # Exam copy: wide and flat
                    if book_wh_ratio > 1.8:
                        continue  # skip — this is an exam copy, not a book
                    # Exam copy: very thin (height < 30px = flat paper)
                    if h < 30:
                        continue  # skip — too thin to be a real book

                detections.append({
                    "xyxy": (int(x1), int(y1), int(x2), int(y2)),
                    "label": mapped_label,
                    "confidence": round(conf, 4),
                })

                max_score = max(max_score, conf)

        return detections, round(max_score, 4)

    def _correct_label_by_shape(
        self, label: str, aspect_ratio: float, w: float, h: float
    ) -> str:
        """Use aspect ratio to correct phone/book misclassification."""
        area = w * h

        if label == "book":
            if aspect_ratio > 1.4:
                return "phone"
            if aspect_ratio > 1.1 and area < 40000:
                return "phone"

        elif label == "phone":
            if aspect_ratio < 0.5 and area > 50000:
                return "book"

        return label

    def _map_class(self, cls_name: str) -> str | None:
        """Map a YOLO class name to our target label."""
        cls_lower = cls_name.lower().strip()

        if cls_lower in self.target_classes:
            return self.target_classes[cls_lower]

        target_values = set(self.target_classes.values())
        if cls_lower in target_values:
            return cls_lower

        return None
