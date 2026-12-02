"""Common detection types and the confidence policy (SG-05, SG-06)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from medic import config
from medic.boxes import nms, valid_box

log = logging.getLogger(__name__)


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in original frame pixels
    status: str = "accepted"                 # "accepted" or "review"
    # Size hints in pixels when the detector can measure the defect itself
    # (mask based). Box-only detectors leave these empty and the severity
    # step falls back to the box.
    length_px: float | None = None
    width_px: float | None = None
    area_px: float | None = None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2, (y1 + y2) / 2

    def scaled(self, factor: float) -> "Detection":
        def s(v, power=1):
            return None if v is None else v * factor ** power
        return Detection(self.label, self.confidence, tuple(v * factor for v in self.bbox),
                         self.status, s(self.length_px), s(self.width_px), s(self.area_px, 2))

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "bbox": [round(v, 1) for v in self.bbox],
            "status": self.status,
            "length_px": None if self.length_px is None else round(self.length_px, 1),
            "width_px": None if self.width_px is None else round(self.width_px, 1),
            "area_px": None if self.area_px is None else round(self.area_px, 1),
        }


class Detector:
    """Interface every detector backend follows.

    Swapping backends (or model files) must not need any other code change,
    which is what SW-NFR-3 and MM-05 ask for.
    """

    name = "detector"
    version = "0"
    # Confidence cut-offs for this detector. None means the defaults in
    # medic.config. A model can carry its own, chosen on validation data.
    accept: float | None = None
    review: float | None = None

    def thresholds(self) -> dict:
        return {"accept": config.CONFIDENCE_ACCEPT if self.accept is None else self.accept,
                "review": config.CONFIDENCE_REVIEW if self.review is None else self.review}

    def detect(self, image) -> list[Detection]:
        raise NotImplementedError

    def info(self) -> dict:
        return {"name": self.name, "version": self.version}


def apply_confidence_policy(detections, width: int, height: int,
                            accept: float | None = None,
                            review: float | None = None) -> list[Detection]:
    """Keep, flag or drop raw detections.

    confidence >= accept          -> accepted
    review <= confidence < accept -> kept with status "review"
    below review, unknown class, bad box or bad confidence -> dropped
    """
    accept = config.CONFIDENCE_ACCEPT if accept is None else accept
    review = config.CONFIDENCE_REVIEW if review is None else review
    kept = []
    for det in detections:
        conf = det.confidence
        if det.label not in config.CLASSES:
            log.info("dropped detection with unsupported class %r", det.label)
            continue
        if not isinstance(conf, (int, float)) or math.isnan(conf) or not 0.0 <= conf <= 1.0:
            log.info("dropped detection with invalid confidence %r", conf)
            continue
        if not valid_box(det.bbox, width, height):
            log.info("dropped detection with invalid box %r", det.bbox)
            continue
        if conf >= accept:
            det.status = "accepted"
        elif conf >= review:
            det.status = "review"
        else:
            continue
        kept.append(det)
    return nms(kept)
