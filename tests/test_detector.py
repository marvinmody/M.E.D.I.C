"""SG-05 (detection output) and SG-06 (classification and confidence policy)."""

import math

import numpy as np
import pytest

from medic.boxes import iou, nms
from medic.config import CLASSES
from medic.detectors import BaselineDetector, Detection, apply_confidence_policy
from medic.synthetic import (asphalt, draw_crack, draw_pothole, finish, generate_sample,
                             grass, gray_to_bgr)


@pytest.fixture(scope="module")
def detector():
    return BaselineDetector()


def accepted(dets):
    return [d for d in dets if d.status == "accepted"]


def best_match(det_list, ann):
    same = [d for d in det_list if d.label == ann.label]
    return max((iou(d.bbox, ann.bbox) for d in same), default=0.0)


def test_sg05_defect_free_frame_has_no_detections(detector):
    for seed in range(5):
        scene = generate_sample(np.random.default_rng(seed), (640, 360),
                                potholes=0, cracks=0, shadow=False, paint=False)
        assert accepted(detector.detect(scene.image)) == []


def test_sg05_single_pothole_found(detector):
    scene = generate_sample(np.random.default_rng(11), (640, 360),
                            potholes=1, cracks=0, shadow=False, paint=False)
    dets = accepted(detector.detect(scene.image))
    assert len(dets) == 1
    assert best_match(dets, scene.annotations[0]) >= 0.5


def test_sg05_multiple_defects_stay_separate(detector):
    # place the defects by hand so they cannot overlap
    rng = np.random.default_rng(4)
    img = gray_to_bgr(asphalt((540, 960), rng))
    anns = [
        draw_pothole(img, (180, 150), 55, rng),
        draw_pothole(img, (330, 390), 45, rng),   # second pothole nearby
        draw_crack(img, (620, 80), math.pi / 2, 380, rng),
    ]
    dets = accepted(detector.detect(finish(img)))
    for ann in anns:
        assert best_match(dets, ann) >= 0.5, ann
    assert sum(d.label == "pothole" for d in dets) == 2


def test_sg05_outputs_are_valid(detector):
    for seed in range(8):
        scene = generate_sample(np.random.default_rng(50 + seed), (640, 360))
        h, w = scene.image.shape[:2]
        for d in detector.detect(scene.image):
            x1, y1, x2, y2 = d.bbox
            assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
            assert d.label in CLASSES
            assert 0.0 <= d.confidence <= 1.0
            assert d.status in ("accepted", "review")


def test_sg05_paint_and_grass_are_not_defects(detector):
    rng = np.random.default_rng(3)
    painted = generate_sample(rng, (640, 360), potholes=0, cracks=0, shadow=False, paint=True)
    assert accepted(detector.detect(painted.image)) == []
    lawn = np.clip(grass((360, 640), rng), 0, 255).astype(np.uint8)
    assert detector.detect(lawn) == []


def test_sg05_nms_merges_same_class_overlaps_only():
    a = Detection("pothole", 0.9, (10, 10, 60, 60))
    b = Detection("pothole", 0.7, (12, 12, 62, 62))      # same defect
    c = Detection("crack", 0.8, (12, 12, 62, 62))        # different class
    d = Detection("pothole", 0.6, (200, 200, 240, 240))  # separate defect
    kept = nms([a, b, c, d])
    assert a in kept and c in kept and d in kept
    assert b not in kept


@pytest.mark.parametrize("conf,expected", [
    (0.10, None),        # below review threshold, dropped
    (0.30, "review"),    # equal to review threshold
    (0.45, "review"),
    (0.50, "accepted"),  # equal to accept threshold
    (0.95, "accepted"),
])
def test_sg06_confidence_policy(conf, expected):
    out = apply_confidence_policy([Detection("pothole", conf, (0, 0, 10, 10))], 100, 100,
                                  accept=0.5, review=0.3)
    if expected is None:
        assert out == []
    else:
        assert len(out) == 1 and out[0].status == expected


@pytest.mark.parametrize("det", [
    Detection("manhole", 0.9, (0, 0, 10, 10)),        # unsupported class
    Detection("pothole", math.nan, (0, 0, 10, 10)),   # invalid confidence
    Detection("pothole", 1.4, (0, 0, 10, 10)),
    Detection("crack", 0.9, (10, 10, 5, 5)),          # inverted box
    Detection("crack", 0.9, (0, 0, 500, 10)),         # outside the frame
])
def test_sg06_invalid_outputs_rejected(det):
    assert apply_confidence_policy([det], 100, 100) == []


def test_scaled_detection_keeps_units():
    d = Detection("crack", 0.8, (10, 20, 30, 40), length_px=50, width_px=3, area_px=150)
    s = d.scaled(2.0)
    assert s.bbox == (20, 40, 60, 80)
    assert s.length_px == 100 and s.width_px == 6 and s.area_px == 600
