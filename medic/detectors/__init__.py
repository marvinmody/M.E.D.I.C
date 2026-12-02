"""Detector backends and model loading (SG-04, SG-16, MM-05).

load_detector("baseline")                  OpenCV baseline, always available
load_detector("models/medic-v1.pt")        any compatible YOLO checkpoint
load_detector()                            uses MEDIC_DETECTOR, else baseline

If a model cannot be loaded the system falls back to the baseline instead of
stopping. DetectorManager adds switching with rollback for the backend.
"""

from __future__ import annotations

import logging
import os
import threading

import numpy as np

from medic.detectors.base import Detection, Detector, apply_confidence_policy
from medic.detectors.baseline import BaselineDetector
from medic.detectors.yolo import ModelLoadError, YoloDetector

log = logging.getLogger(__name__)

__all__ = ["Detection", "Detector", "BaselineDetector", "YoloDetector", "ModelLoadError",
           "DetectorManager", "apply_confidence_policy", "load_detector"]


def _load_strict(spec: str) -> Detector:
    if spec in ("", "baseline"):
        return BaselineDetector()
    return YoloDetector(spec)


def smoke_test(detector: Detector) -> None:
    """Run the detector once on a plain frame to prove it executes."""
    frame = np.full((360, 640, 3), 110, np.uint8)
    result = detector.detect(frame)
    if not isinstance(result, list):
        raise ModelLoadError(f"{detector.name} returned {type(result).__name__}, expected a list")


def load_detector(spec: str | None = None) -> Detector:
    spec = spec if spec is not None else os.environ.get("MEDIC_DETECTOR", "baseline")
    try:
        return _load_strict(spec)
    except ModelLoadError as exc:
        log.error("%s; falling back to the baseline detector", exc)
        return BaselineDetector()


class DetectorManager:
    """Holds the active detector and lets the backend swap it safely.

    A new model is only activated after it loads and passes a smoke test.
    Otherwise the current one stays active (MM-05: invalid model detected,
    previous model recoverable).
    """

    def __init__(self, spec: str | None = None):
        self._lock = threading.Lock()
        self.current: Detector = load_detector(spec)
        self.previous: list[Detector] = []

    def detect(self, image):
        with self._lock:
            detector = self.current
        return detector.detect(image)

    def switch(self, spec: str) -> Detector:
        candidate = _load_strict(spec)
        smoke_test(candidate)
        with self._lock:
            self.previous.append(self.current)
            self.current = candidate
        log.info("detector switched to %s", candidate.info())
        return candidate

    def rollback(self) -> Detector:
        with self._lock:
            if not self.previous:
                raise ModelLoadError("no previous detector to roll back to")
            self.current = self.previous.pop()
            log.info("detector rolled back to %s", self.current.info())
            return self.current

    def info(self) -> dict:
        return self.current.info()

    def thresholds(self) -> dict:
        return self.current.thresholds()
