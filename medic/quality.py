"""Input validation and image quality checks (SG-01, SG-02).

decode_image() decides whether some bytes are an image we can process at
all and raises InvalidImage if not. assess_quality() decides whether a valid
image is good enough for detection. Blurry, very dark or overexposed frames
are flagged instead of being passed silently to the detector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from medic import config

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MIN_SIDE = 64
MAX_BYTES = 25 * 1024 * 1024


class InvalidImage(ValueError):
    """The input is empty, corrupt, too small or not a supported image."""


def decode_image(data: bytes, filename: str | None = None) -> np.ndarray:
    if filename:
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise InvalidImage(f"unsupported file type '{ext or filename}'")
    if not data:
        raise InvalidImage("empty file")
    if len(data) > MAX_BYTES:
        raise InvalidImage(f"file is larger than {MAX_BYTES // (1024 * 1024)} MB")

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise InvalidImage("could not decode image, file is corrupt or not an image")
    return check_array(image)


def load_image(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise InvalidImage(f"no such file: {path}")
    return decode_image(path.read_bytes(), path.name)


def check_array(image: np.ndarray) -> np.ndarray:
    """Make sure an in-memory frame is a usable 3 channel uint8 image."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise InvalidImage("empty frame")
    if image.dtype != np.uint8:
        raise InvalidImage(f"expected uint8 pixels, got {image.dtype}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.ndim != 3 or image.shape[2] != 3:
        raise InvalidImage(f"unexpected frame shape {image.shape}")
    h, w = image.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise InvalidImage(f"image is too small ({w}x{h}), minimum side is {MIN_SIDE} px")
    return image


@dataclass
class QualityReport:
    width: int
    height: int
    sharpness: float
    brightness: float
    saturated_fraction: float
    issues: list[str] = field(default_factory=list)    # reasons to skip detection
    warnings: list[str] = field(default_factory=list)  # worth noting, still processed

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "width": self.width,
            "height": self.height,
            "sharpness": round(self.sharpness, 1),
            "brightness": round(self.brightness, 1),
            "saturated_fraction": round(self.saturated_fraction, 4),
            "issues": self.issues,
            "warnings": self.warnings,
        }


def _working_gray(image: np.ndarray, width: int = 1024) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if gray.shape[1] > width:
        height = round(gray.shape[0] * width / gray.shape[1])
        gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
    return gray


def _sharpness(gray: np.ndarray) -> float:
    """Smaller of the x and y second-derivative variances.

    A plain Laplacian misses motion blur, because blur along one direction
    leaves the other direction sharp. Taking the weaker axis catches it.
    """
    g = gray.astype(np.float64)
    dxx = cv2.Sobel(g, cv2.CV_64F, 2, 0, ksize=3).var()
    dyy = cv2.Sobel(g, cv2.CV_64F, 0, 2, ksize=3).var()
    return float(min(dxx, dyy))


def sharpness_score(image: np.ndarray) -> float:
    """Low values mean the frame has few edges in at least one direction (blur)."""
    return _sharpness(_working_gray(image))


def assess_quality(image: np.ndarray) -> QualityReport:
    image = check_array(image)
    h, w = image.shape[:2]
    gray = _working_gray(image)
    report = QualityReport(
        width=w,
        height=h,
        sharpness=_sharpness(gray),
        brightness=float(gray.mean()),
        saturated_fraction=float(np.mean(gray >= 250)),
    )

    if report.sharpness < config.MIN_SHARPNESS:
        report.issues.append("blurry")
    if report.brightness < config.MIN_BRIGHTNESS:
        report.issues.append("too_dark")
    if report.brightness > config.MAX_BRIGHTNESS or report.saturated_fraction > config.MAX_SATURATED_FRACTION:
        report.issues.append("overexposed")

    min_w, min_h = config.MIN_RESOLUTION
    if w < min_w or h < min_h:
        report.warnings.append("below_camera_resolution")
    return report
