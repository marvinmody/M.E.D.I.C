"""SG-07 (physical measurement) and SG-08 (severity logic)."""

import math

import numpy as np
import pytest

from medic.boxes import iou
from medic.camera import CameraModel
from medic.detectors import BaselineDetector, Detection
from medic.severity import Measurement, estimate_severity, grade, measure
from medic.synthetic import asphalt, draw_pothole, finish, generate_sample, gray_to_bgr

W, H = 640, 360
CAM = CameraModel(W, H)
GSD = 0.006
ALT = GSD * CAM.focal_x  # altitude that gives 6 mm per pixel straight down


def test_camera_nadir_gsd_matches_formula():
    cam = CameraModel(1920, 1080, hfov_deg=81.0)
    expected = 2 * 10 * math.tan(math.radians(40.5)) / 1920
    assert cam.gsd(10.0) == pytest.approx(expected, rel=1e-6)
    assert cam.local_scale(960, 540, 10.0) == pytest.approx((expected, expected), rel=1e-3)


def test_camera_tilt_offset_matches_test_plan_example():
    """Section X.E: 30 m altitude, 10 degrees off nadir gives 5.29 m."""
    cam = CameraModel(1920, 1080)
    forward, right = cam.ground_offset(960, 540, 30.0, tilt_deg=10.0)
    assert forward == pytest.approx(5.29, abs=0.01)
    assert right == pytest.approx(0.0, abs=1e-9)


def test_camera_ray_above_horizon_is_rejected():
    cam = CameraModel(1920, 1080)
    assert cam.ground_offset(960, 0, 30.0, tilt_deg=85.0) is None
    assert cam.ground_offset(960, 540, 0.0) is None


def test_sg07_pothole_measurement_within_15_percent():
    """At least 30 references with known size, proposed limit 15 %."""
    detector = BaselineDetector()
    errors = []
    for seed in range(40):
        scene = generate_sample(np.random.default_rng(300 + seed), (W, H),
                                potholes=1, cracks=0, shadow=False, paint=False)
        if not scene.annotations:
            continue
        ann = scene.annotations[0]
        dets = [d for d in detector.detect(scene.image)
                if d.label == "pothole" and iou(d.bbox, ann.bbox) >= 0.5]
        if not dets:
            continue
        m = measure(dets[0], CAM, ALT)
        reference = ann.length_px * GSD
        errors.append(abs(m.length_m - reference) / reference)
    assert len(errors) >= 30
    assert np.mean(errors) <= 0.15
    assert np.mean(np.array(errors) <= 0.15) >= 0.9


def test_sg07_missing_calibration_flagged():
    det = Detection("pothole", 0.9, (100, 100, 150, 140), length_px=50, width_px=40, area_px=1500)
    m = measure(det, CAM, altitude_m=None)
    assert m.length_m is None and "missing_calibration" in m.flags


def test_sg07_outside_validated_envelope_flagged():
    det = Detection("pothole", 0.9, (100, 100, 150, 140), length_px=50, width_px=40, area_px=1500)
    assert "outside_validated_range" in measure(det, CAM, 80.0).flags
    assert "outside_validated_range" in measure(det, CAM, 10.0, tilt_deg=45).flags
    assert "outside_validated_range" not in measure(det, CAM, 10.0).flags


def test_sg07_box_only_detection_is_approximated_and_flagged():
    det = Detection("pothole", 0.9, (100, 100, 200, 150))
    m = measure(det, CAM, ALT)
    assert m.method == "box" and "approx_from_box" in m.flags
    assert m.length_m == pytest.approx(100 * GSD, rel=0.01)
    crack = measure(Detection("crack", 0.9, (100, 100, 400, 140)), CAM, ALT)
    assert crack.width_m is None


@pytest.mark.parametrize("label,length,level", [
    ("pothole", 0.3499, "low"), ("pothole", 0.35, "moderate"),
    ("pothole", 0.6999, "moderate"), ("pothole", 0.70, "high"),
    ("crack", 0.99, "low"), ("crack", 1.0, "moderate"),
    ("crack", 2.49, "moderate"), ("crack", 2.5, "high"),
])
def test_sg08_threshold_boundaries(label, length, level):
    assert grade(label, length) == level


def test_sg08_severity_agreement_on_90_examples():
    """30 references per level, proposed agreement target 80 %."""
    detector = BaselineDetector()
    bands = {"low": (0.16, 0.34), "moderate": (0.36, 0.68), "high": (0.72, 1.0)}
    rng = np.random.default_rng(8)
    agree = total = 0
    for level, (lo, hi) in bands.items():
        for _ in range(30):
            img = gray_to_bgr(asphalt((H, W), rng))
            radius = rng.uniform(lo, hi) / GSD / 2
            ann = draw_pothole(img, (W / 2, H / 2), radius, rng)
            reference = grade("pothole", ann.length_px * GSD)
            dets = [d for d in detector.detect(finish(img)) if d.label == "pothole"]
            total += 1
            if dets:
                sev = estimate_severity("pothole", measure(dets[0], CAM, ALT))
                agree += sev.level == reference
    assert total == 90
    assert agree / total >= 0.8


def test_sg08_missing_measurement_is_uncertain():
    sev = estimate_severity("pothole", Measurement(flags=["missing_calibration"]))
    assert sev.level == "uncertain" and sev.needs_review


def test_sg08_partially_visible_defect_needs_review():
    det = Detection("pothole", 0.9, (0, 100, 40, 140), length_px=40, width_px=40, area_px=1200)
    sev = estimate_severity("pothole", measure(det, CAM, ALT))
    assert sev.needs_review


def test_sg08_severity_does_not_depend_on_confidence():
    a = Detection("pothole", 0.31, (100, 100, 200, 180), length_px=100, width_px=80, area_px=6000)
    b = Detection("pothole", 0.99, (100, 100, 200, 180), length_px=100, width_px=80, area_px=6000)
    assert estimate_severity("pothole", measure(a, CAM, ALT)) == \
        estimate_severity("pothole", measure(b, CAM, ALT))
