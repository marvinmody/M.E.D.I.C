"""YOLO backend using Ultralytics (optional dependency).

    pip install -r requirements-yolo.txt

Any Ultralytics detection or segmentation checkpoint works as long as its
class names include "pothole" or "crack" (case and plural do not matter,
"alligator crack" or "longitudinal_crack" also map to crack). Classes the
model knows but MEDIC does not are dropped by the confidence policy.

Frames go through our own letterbox step (SG-03) so the reverse box mapping
is the same code that is unit tested.

A model can come with its own confidence cut-offs. scripts/calibrate_thresholds.py
picks them on validation photos and writes them to the JSON file next to the
weights, and they are used unless MEDIC_CONF_ACCEPT or MEDIC_CONF_REVIEW is set.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from pathlib import Path

import cv2
import numpy as np

from medic import config
from medic.detectors.base import Detection, Detector, apply_confidence_policy
from medic.preprocess import letterbox

log = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """A model file is missing, unreadable or not compatible with MEDIC."""


def map_class(name: str) -> str | None:
    lowered = name.lower()
    if "pothole" in lowered:
        return "pothole"
    if "crack" in lowered:
        return "crack"
    return None


def model_thresholds(weights: Path) -> dict:
    """Cut-offs stored for this model, or {} if there are none we can use."""
    try:
        chosen = json.loads(weights.with_suffix(".json").read_text())["thresholds"]
        accept, review = float(chosen["accept"]), float(chosen["review"])
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    if not 0.0 < review <= accept < 1.0:
        return {}
    return {"accept": accept, "review": review}


def pick_device(device: str | None = None) -> str:
    """An explicit choice, then MEDIC_DEVICE, then the GPU if there is one."""
    device = device or os.environ.get("MEDIC_DEVICE")
    if device:
        return device
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class YoloDetector(Detector):
    name = "yolo"

    def __init__(self, weights: str | Path, imgsz: int = config.MODEL_INPUT_SIZE,
                 device: str | None = None, model=None):
        self.weights = Path(weights)
        self.imgsz = imgsz
        self.calibrated = False
        self._lock = threading.Lock()  # one frame at a time, the model is not thread safe
        if model is None:
            self.device = pick_device(device)
            model = self._load(self.weights)
            self.sha256 = file_sha256(self.weights)
            own = model_thresholds(self.weights)
            if own and not (os.environ.get("MEDIC_CONF_ACCEPT") or os.environ.get("MEDIC_CONF_REVIEW")):
                self.accept, self.review = own["accept"], own["review"]
                self.calibrated = True
        else:
            self.device = device or "cpu"
            self.sha256 = None  # injected model, used by the tests
        self.model = model
        self.version = self.weights.stem

        names = getattr(model, "names", {}) or {}
        self.class_map = {int(i): map_class(str(n)) for i, n in dict(names).items()}
        self.classes = sorted({c for c in self.class_map.values() if c})
        if not self.classes:
            raise ModelLoadError(f"{self.weights.name} has no pothole or crack classes "
                                 f"(model classes: {list(dict(names).values())})")

    @staticmethod
    def _load(weights: Path):
        if not weights.is_file():
            raise ModelLoadError(f"model file not found: {weights}")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelLoadError("ultralytics is not installed, see requirements-yolo.txt") from exc
        try:
            return YOLO(str(weights))
        except Exception as exc:  # corrupt file, wrong format, version mismatch
            raise ModelLoadError(f"could not load {weights.name}: {exc}") from exc

    def detect(self, image: np.ndarray) -> list[Detection]:
        h, w = image.shape[:2]
        cut = self.thresholds()
        return apply_confidence_policy(self.candidates(image), w, h, cut["accept"], cut["review"])

    def candidates(self, image: np.ndarray, floor: float | None = None) -> list[Detection]:
        """Everything the model returns down to `floor` confidence, before the
        accept/review policy. The default floor is the review cut-off."""
        lb = letterbox(image, self.imgsz)
        conf = self.thresholds()["review"] if floor is None else floor
        with self._lock:
            result = self.model.predict(lb.image, imgsz=self.imgsz, conf=conf,
                                        device=self.device, verbose=False)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = np.asarray(boxes.xyxy.cpu())
        confs = np.asarray(boxes.conf.cpu())
        classes = np.asarray(boxes.cls.cpu()).astype(int)
        polygons = result.masks.xy if getattr(result, "masks", None) is not None else None

        scale = (lb.scale_x + lb.scale_y) / 2
        found = []
        for i in range(len(xyxy)):
            label = self.class_map.get(int(classes[i])) or f"class_{classes[i]}"
            det = Detection(label, float(confs[i]), lb.to_original(tuple(float(v) for v in xyxy[i])))
            if polygons is not None and len(polygons[i]) >= 3:
                poly = np.asarray(polygons[i], np.float32)
                (_, _), (rw, rh), _ = cv2.minAreaRect(poly)
                det.length_px = max(rw, rh) / scale
                det.width_px = min(rw, rh) / scale
                det.area_px = float(cv2.contourArea(poly)) / scale ** 2
            found.append(det)
        return found

    def info(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "weights": self.weights.name,
            "sha256": self.sha256,
            "classes": self.classes,
            "input_size": self.imgsz,
            "device": self.device,
            "thresholds": {**self.thresholds(), "calibrated": self.calibrated},
        }
