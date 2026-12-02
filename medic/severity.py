"""Physical measurement and severity grading (SG-07, SG-08).

Severity is kept separate from detection confidence on purpose: a detector
can be very sure about a small pothole. Anything that cannot be measured
(no altitude, outside the validated envelope, cut off by the frame edge)
is flagged rather than guessed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from medic import config
from medic.camera import CameraModel
from medic.detectors.base import Detection

LEVELS = ("low", "moderate", "high")


@dataclass
class Measurement:
    length_m: float | None = None
    width_m: float | None = None
    area_m2: float | None = None
    method: str = "unavailable"          # "mask", "box" or "unavailable"
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        def r(v, n=3):
            return None if v is None else round(v, n)
        return {"length_m": r(self.length_m), "width_m": r(self.width_m, 4),
                "area_m2": r(self.area_m2, 4), "method": self.method, "flags": self.flags}


@dataclass
class Severity:
    level: str                 # low, moderate, high or uncertain
    reason: str
    needs_review: bool = False

    def to_dict(self) -> dict:
        return {"level": self.level, "reason": self.reason, "needs_review": self.needs_review}


def measure(det: Detection, camera: CameraModel | None, altitude_m: float | None,
            tilt_deg: float = 0.0) -> Measurement:
    if camera is None or altitude_m is None:
        return Measurement(flags=["missing_calibration"])

    flags = []
    lo, hi = config.VALIDATED_ALTITUDE_M
    if not lo <= altitude_m <= hi or abs(tilt_deg) > config.MAX_CAMERA_TILT_DEG:
        flags.append("outside_validated_range")

    x1, y1, x2, y2 = det.bbox
    if x1 <= 1 or y1 <= 1 or x2 >= camera.width - 1 or y2 >= camera.height - 1:
        flags.append("partially_visible")

    cx, cy = det.center
    scale = camera.local_scale(cx, cy, altitude_m, tilt_deg)
    if scale is None:
        return Measurement(flags=flags + ["unsupported_geometry"])
    sx, sy = scale
    s = math.sqrt(sx * sy)  # orientation of the defect is unknown, use the mean

    if det.length_px is not None:
        length = det.length_px * s
        width = det.width_px * s if det.width_px is not None else None
        area = det.area_px * sx * sy if det.area_px is not None else None
        return Measurement(length, width, area, "mask", flags)

    # box only (typical for a plain YOLO detector)
    bw, bh = (x2 - x1) * sx, (y2 - y1) * sy
    flags.append("approx_from_box")
    if det.label == "pothole":
        length, width = max(bw, bh), min(bw, bh)
        return Measurement(length, width, math.pi / 4 * length * width, "box", flags)
    return Measurement(math.hypot(bw, bh), None, None, "box", flags)


def grade(label: str, length_m: float) -> str:
    low, high = config.POTHOLE_SEVERITY_M if label == "pothole" else config.CRACK_SEVERITY_M
    if length_m < low:
        return "low"
    if length_m < high:
        return "moderate"
    return "high"


def estimate_severity(label: str, m: Measurement) -> Severity:
    if m.length_m is None:
        why = ("no flying height was recorded, so its size in meters is unknown"
               if "missing_calibration" in m.flags else "its size could not be measured")
        return Severity("uncertain", why, needs_review=True)

    level = grade(label, m.length_m)
    what = "largest dimension" if label == "pothole" else "visible length"
    reason = f"{what} {m.length_m:.2f} m"
    review = False
    if "outside_validated_range" in m.flags:
        reason += ", outside validated altitude/tilt"
        review = True
    if "partially_visible" in m.flags and level != "high":
        reason += ", cut off by frame edge so it may be larger"
        review = True
    return Severity(level, reason, review)
