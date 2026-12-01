"""Draw detections on a frame for the dashboard and reports."""

from __future__ import annotations

import cv2
import numpy as np

COLORS = {  # BGR
    "pothole": (40, 80, 235),
    "crack": (235, 150, 30),
}
REVIEW_COLOR = (0, 200, 255)


def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _dashed_rect(img, p1, p2, color, thickness, dash=10):
    (x1, y1), (x2, y2) = p1, p2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thickness)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thickness)


def draw_detections(image: np.ndarray, detections) -> np.ndarray:
    """Return a copy of `image` with labeled boxes.

    Accepts Detection objects or dicts with label, confidence, bbox, status
    and optionally severity. Boxes waiting for review are dashed.
    """
    out = image.copy()
    h, w = out.shape[:2]
    scale = max(0.45, w / 1800)
    thickness = max(2, round(w / 700))
    font = cv2.FONT_HERSHEY_SIMPLEX

    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in _get(det, "bbox"))
        label = _get(det, "label", "?")
        status = _get(det, "status", "accepted")
        color = COLORS.get(label, (200, 200, 200))
        if status == "review":
            _dashed_rect(out, (x1, y1), (x2, y2), REVIEW_COLOR, thickness)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

        text = f"{label} {_get(det, 'confidence', 0):.2f}"
        severity = _get(det, "severity")
        if severity:
            text += f" {severity}"
        if status == "review":
            text += " ?"
        (tw, th), base = cv2.getTextSize(text, font, scale, 1)
        ty = y1 - 6 if y1 - th - 10 > 0 else y2 + th + 6
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 6, ty + base), color if status != "review" else REVIEW_COLOR, -1)
        cv2.putText(out, text, (x1 + 3, ty - 2), font, scale, (255, 255, 255) if status != "review" else (0, 0, 0), 1, cv2.LINE_AA)
    return out
