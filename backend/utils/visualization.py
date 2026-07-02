"""
Visualization — Detection Overlays
====================================
Draws bounding boxes color-coded by behavior, with:
  - Behavior label (e.g., "Normal Sitting", "Looking Around")
  - Risk percentage
  - Student number

Color scheme:
  Cyan    → Normal Sitting
  Purple  → Looking Around
  Red     → Leaning to Copy / Phone Usage / Book Usage
  Green   → FPS counter
"""

import cv2
import numpy as np


# ─── Behavior → Color mapping (BGR) ──────────────────────────
BEHAVIOR_COLORS = {
    "Normal Sitting":  (255, 255, 0),    # Cyan
    "Looking Around":  (255, 0, 255),    # Magenta/Purple
    "Leaning to Copy": (0, 0, 255),      # Red
    "Phone Usage":     (0, 0, 255),      # Red
    "Book Usage":      (0, 0, 255),      # Red
    "Looking Down Extreme": (0, 0, 200), # Dark Red
}

# For text label colors
BEHAVIOR_TEXT_COLORS = {
    "Normal Sitting":  (255, 255, 0),    # Cyan
    "Looking Around":  (0, 255, 0),      # Green
    "Leaning to Copy": (0, 0, 255),      # Red
    "Phone Usage":     (0, 0, 255),      # Red
    "Book Usage":      (0, 0, 255),      # Red
    "Looking Down Extreme": (0, 0, 200), # Dark Red
}

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (0, 255, 0)


def draw_detections(
    frame: np.ndarray,
    faces: list[dict],
    objects: list[dict],
    tracked: list[dict],
    risk_scores: list[dict],
    teachers: list[dict] = None,
) -> np.ndarray:
    """
    Draw all detection overlays on the frame.
    Shows: behavior label + risk% + student number on each box.
    Teachers get a distinct green box with "Teacher" label.
    """
    annotated = frame.copy()

    # ── Draw Teachers (standing persons) ──
    TEACHER_COLOR = (50, 205, 50)  # Lime green (BGR)
    if teachers:
        for i, teacher in enumerate(teachers, 1):
            x, y, w, h = teacher["bbox"]
            cv2.rectangle(annotated, (x, y), (x + w, y + h), TEACHER_COLOR, 3)
            label_y = y - 10 if y > 25 else y + h + 20
            _draw_label_with_bg(annotated, "Teacher", (x, label_y), TEACHER_COLOR)

    # Build risk lookup
    risk_map = {r["student_id"]: r for r in risk_scores}

    # Assign sequential student numbers (sorted by track_id for stability)
    sorted_students = sorted(tracked, key=lambda s: s["track_id"])
    student_numbers = {}
    for i, s in enumerate(sorted_students, 1):
        student_numbers[s["track_id"]] = i

    for student in tracked:
        tid = student["track_id"]
        behavior = student.get("behavior", "Normal Sitting")
        risk = risk_map.get(tid, {})
        risk_pct = risk.get("smoothed_score", 0)

        box_color = BEHAVIOR_COLORS.get(behavior, (255, 255, 0))
        text_color = BEHAVIOR_TEXT_COLORS.get(behavior, GREEN)

        x, y, w, h = student["bbox"]
        student_num = student_numbers.get(tid, tid)

        # Draw bounding box
        cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, 2)

        # Clamp label positions to stay within the frame
        label_y_top = y - 30 if y > 45 else y + h + 22
        label_y_bot = y - 8 if y > 25 else y + h + 40

        # Label: "Student 1 | Risk: 42%"
        label = f"Student {student_num} | Risk: {risk_pct:.0%}"
        _draw_label_with_bg(annotated, label, (x, label_y_top), box_color)

        # Behavior label
        _draw_behavior_label(annotated, behavior, (x, label_y_bot), text_color)

    # Draw object detections (phones/books)
    for obj in objects:
        _draw_object(annotated, obj)

    return annotated


def draw_status_bar(
    frame: np.ndarray,
    fps: float,
    frame_count: int,
    session_id: str,
    num_students: int,
) -> np.ndarray:
    """Draw FPS in top-left corner (green text, matching reference)."""
    fps_text = f"FPS: {int(fps)}"
    cv2.putText(
        frame, fps_text, (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, GREEN, 2, cv2.LINE_AA,
    )
    return frame


def _draw_label_with_bg(frame, text, position, color):
    """Draw text label with a semi-transparent dark background."""
    x, y = position
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1

    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    # Dark background rectangle
    pad = 4
    cv2.rectangle(
        frame,
        (x - pad, y - th - pad),
        (x + tw + pad, y + pad),
        (30, 30, 30), -1,
    )

    # Text
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def _draw_behavior_label(frame, text, position, color):
    """Draw behavior label with dark shadow for readability."""
    x, y = position
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2

    # Shadow
    cv2.putText(frame, text, (x + 1, y + 1), font, font_scale, BLACK, thickness + 2, cv2.LINE_AA)
    # Text
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def _draw_object(frame, obj):
    """Draw prohibited object detection (phones, books)."""
    x1, y1, x2, y2 = obj["xyxy"]
    label = obj["label"]
    conf = obj["confidence"]

    obj_color = (0, 200, 255)  # Orange-yellow
    cv2.rectangle(frame, (x1, y1), (x2, y2), obj_color, 2)
    text = f"{label.upper()} {conf:.0%}"
    _draw_behavior_label(frame, text, (x1, y1 - 5), obj_color)
