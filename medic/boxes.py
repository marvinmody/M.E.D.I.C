"""Small bounding box helpers shared by the detectors and the evaluation."""

from __future__ import annotations


def iou(a, b) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def nms(detections, threshold: float = 0.5):
    """Greedy non-maximum suppression, done separately for each class.

    Two overlapping boxes of the same class are treated as one defect and
    only the more confident one is kept (SG-05).
    """
    kept = []
    for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
        if all(k.label != det.label or iou(k.bbox, det.bbox) <= threshold for k in kept):
            kept.append(det)
    return kept


def valid_box(box, width: int | None = None, height: int | None = None) -> bool:
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return False
    if not (x2 > x1 and y2 > y1):
        return False
    if width is not None and (x1 < 0 or x2 > width + 1):
        return False
    if height is not None and (y1 < 0 or y2 > height + 1):
        return False
    return True
