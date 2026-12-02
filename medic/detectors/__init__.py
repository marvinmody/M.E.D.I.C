"""Detector backends and model loading (SG-04, SG-16, MM-05).

load_detector("baseline")                  OpenCV baseline, always available
load_detector("models/medic-v1.pt")        any compatible YOLO checkpoint
load_detector("auto")                      the best model we trained, else baseline
load_detector()                            uses MEDIC_DETECTOR, else baseline

If a model cannot be loaded the system falls back to the baseline instead of
stopping. DetectorManager adds switching with rollback for the backend.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

import numpy as np

from medic import config
from medic.detectors.base import Detection, Detector, apply_confidence_policy
from medic.detectors.baseline import BaselineDetector
from medic.detectors.yolo import ModelLoadError, YoloDetector

log = logging.getLogger(__name__)

__all__ = ["Detection", "Detector", "BaselineDetector", "YoloDetector", "ModelLoadError",
           "DetectorManager", "apply_confidence_policy", "best_trained_model", "load_detector"]

VALIDATION_SCORE = "metrics/mAP50-95(B)"


def best_trained_model(models_dir: str | Path | None = None) -> Path | None:
    """The model we trained that scored best on its validation photos, if any.

    train_yolo.py writes a JSON record next to every model it saves. Weights
    without a record (a downloaded base model, a run that never finished) are
    never picked, and neither is a record whose weights are missing.
    """
    best, best_score = None, -1.0
    for record in sorted(Path(models_dir or config.MODELS_DIR).glob("*.json")):
        weights = record.with_suffix(".pt")
        if not weights.is_file():
            continue
        try:
            score = (json.loads(record.read_text()).get("final_validation") or {}).get(VALIDATION_SCORE)
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(score, (int, float)) and not isinstance(score, bool) and score > best_score:
            best, best_score = weights, float(score)
    return best


def _load_strict(spec: str) -> Detector:
    if spec == "auto":
        found = best_trained_model()
        if found is None:
            log.info("no trained model in %s, using the baseline detector", config.MODELS_DIR)
            return BaselineDetector()
        log.info("using trained model %s", found.name)
        spec = str(found)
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
