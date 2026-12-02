"""SG-04 (model deployment), SG-16 (configuration) and MM-05 (update and rollback).

The YOLO tests inject a stand-in model so they run without ultralytics or
any weights file. scripts/train_yolo.py was used to check the real path.
"""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from medic.detectors import (BaselineDetector, DetectorManager, ModelLoadError, YoloDetector,
                             load_detector)
from medic.detectors.yolo import file_sha256, map_class, model_thresholds


class _Tensor:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def cpu(self):
        return self.values


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = _Tensor(xyxy), _Tensor(conf), _Tensor(cls)

    def __len__(self):
        return len(self.xyxy.values)


class FakeYolo:
    names = {0: "Pothole", 1: "alligator crack", 2: "car"}

    def __init__(self, xyxy, conf, cls, polygons=None):
        self.output = SimpleNamespace(
            boxes=_Boxes(xyxy, conf, cls),
            masks=None if polygons is None else SimpleNamespace(xy=polygons))
        self.seen_shape = None

    def predict(self, image, **kwargs):
        self.seen_shape = image.shape
        return [self.output]


def test_sg04_class_names_mapped():
    assert map_class("Pothole") == "pothole"
    assert map_class("potholes") == "pothole"
    assert map_class("longitudinal_crack") == "crack"
    assert map_class("Alligator Crack") == "crack"
    assert map_class("car") is None


def test_sg04_boxes_mapped_back_to_original_frame():
    # 1280x720 letterboxed to 640: scale 0.5, 140 px of padding top and bottom
    model = FakeYolo(xyxy=[[100, 200, 200, 300], [300, 300, 400, 400], [10, 150, 50, 190]],
                     conf=[0.9, 0.8, 0.2], cls=[0, 2, 1])
    det = YoloDetector("fake.pt", model=model)
    out = det.detect(np.zeros((720, 1280, 3), np.uint8))
    assert model.seen_shape == (640, 640, 3)
    assert len(out) == 1  # "car" dropped as unsupported, 0.2 dropped as low confidence
    assert out[0].label == "pothole"
    assert out[0].bbox == pytest.approx((200, 120, 400, 320), abs=0.5)


def test_sg04_mask_measurements_scaled_to_original():
    square = np.array([[100, 200], [200, 200], [200, 300], [100, 300]], np.float32)
    model = FakeYolo(xyxy=[[100, 200, 200, 300]], conf=[0.9], cls=[0], polygons=[square])
    out = YoloDetector("fake.pt", model=model).detect(np.zeros((720, 1280, 3), np.uint8))
    assert out[0].length_px == pytest.approx(200, abs=1)
    assert out[0].area_px == pytest.approx(200 * 200, rel=0.02)


def test_sg04_model_without_defect_classes_rejected():
    model = FakeYolo([], [], [])
    model.names = {0: "car", 1: "person"}
    with pytest.raises(ModelLoadError, match="no pothole or crack"):
        YoloDetector("fake.pt", model=model)


def test_mm05_missing_model_falls_back_to_baseline():
    assert isinstance(load_detector("models/does-not-exist.pt"), BaselineDetector)


def test_mm05_corrupt_model_rejected_and_previous_kept(tmp_path):
    bad = tmp_path / "broken.pt"
    bad.write_bytes(b"this is not a model")
    manager = DetectorManager("baseline")
    before = manager.current
    with pytest.raises(ModelLoadError):
        manager.switch(str(bad))
    assert manager.current is before


def test_mm05_switch_then_rollback():
    manager = DetectorManager("baseline")
    original = manager.current
    replacement = manager.switch("baseline")
    assert manager.current is replacement and replacement is not original
    assert manager.rollback() is original
    with pytest.raises(ModelLoadError):
        manager.rollback()


def test_sg16_model_checksum_matches_file(tmp_path):
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"\x00\x01" * 5000)
    assert file_sha256(weights) == hashlib.sha256(weights.read_bytes()).hexdigest()


def test_sg16_detector_reports_identity():
    info = BaselineDetector().info()
    assert info["name"] == "baseline-opencv" and info["version"]


def test_sg06_model_carries_its_own_cutoffs(tmp_path):
    weights = tmp_path / "model.pt"
    assert model_thresholds(weights) == {}  # no record next to the weights
    weights.with_suffix(".json").write_text('{"thresholds": {"accept": 0.42, "review": 0.27}}')
    assert model_thresholds(weights) == {"accept": 0.42, "review": 0.27}
    weights.with_suffix(".json").write_text('{"thresholds": {"accept": 0.2, "review": 0.6}}')
    assert model_thresholds(weights) == {}  # review above accept makes no sense, ignored


def test_sg06_detector_applies_its_cutoffs():
    model = FakeYolo(xyxy=[[100, 200, 200, 300], [300, 300, 400, 400]], conf=[0.45, 0.25], cls=[0, 0])
    det = YoloDetector("fake.pt", model=model)
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert [d.status for d in det.detect(frame)] == ["review"]  # defaults 0.50 / 0.30
    det.accept, det.review = 0.40, 0.20
    assert sorted(d.status for d in det.detect(frame)) == ["accepted", "review"]
    assert det.info()["thresholds"]["accept"] == 0.40
