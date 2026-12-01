"""SG-12 (record generation) and SG-13 (pipeline integration)."""

import cv2
import numpy as np
import pytest

from medic.camera import CameraModel
from medic.detectors import BaselineDetector
from medic.geo import TelemetryLog, TelemetrySample, to_local
from medic.pipeline import InspectionPipeline
from medic.quality import InvalidImage

LAT0, LON0 = 40.7449, -74.0256
REQUIRED = {"uuid", "category", "confidence", "bbox", "severity", "measurement",
            "latitude", "longitude", "location_quality", "needs_review"}


@pytest.fixture(scope="module")
def pipeline():
    return InspectionPipeline(BaselineDetector())


def test_sg12_records_have_required_fields(pipeline, make_scene):
    telemetry = TelemetrySample(100.0, LAT0, LON0, 6.0, 0.0, 0.0)
    seen = 0
    for seed in range(10):
        result = pipeline.process(make_scene(seed).image, 100.0, telemetry)
        frame = result.to_dict()
        assert frame["detector"]["name"] == "baseline-opencv"
        for rec in frame["defects"]:
            assert REQUIRED <= rec.keys()
            assert rec["location_quality"] == "good"
            assert rec["severity"] in ("low", "moderate", "high")
            seen += 1
    assert seen > 0


def test_sg12_ids_are_unique(pipeline, make_scene):
    image = make_scene(1).image
    ids = []
    for _ in range(20):
        result = pipeline.process(image)
        ids.append(result.frame_uuid)
        ids.extend(r.uuid for r in result.defects)
    assert len(ids) > 20  # the frame has defects, so records were created too
    assert len(ids) == len(set(ids))


def test_sg12_bad_frames_skipped_with_reason(pipeline, make_scene):
    blurred = cv2.GaussianBlur(make_scene(2).image, (0, 0), 4)
    result = pipeline.process(blurred)
    assert result.skipped_reason == "blurry"
    assert result.defects == []
    forced = pipeline.process(blurred, force=True)
    assert forced.skipped_reason is None


def test_sg12_invalid_input_rejected(pipeline):
    with pytest.raises(InvalidImage):
        pipeline.process(np.zeros((10, 10, 3), np.uint8))


def test_sg12_no_telemetry_means_uncertain_not_zero(pipeline, make_scene):
    result = pipeline.process(make_scene(5, potholes=1, cracks=0, shadow=False).image)
    assert result.defects
    for rec in result.defects:
        d = rec.to_dict()
        assert d["latitude"] is None and d["longitude"] is None
        assert d["severity"] == "uncertain"
        assert d["needs_review"]


def test_sg13_locations_consistent_with_pixels(pipeline, make_scene):
    """Same frame, same telemetry: record position matches the camera math."""
    scene = make_scene(7, potholes=2, cracks=0, shadow=False, paint=False)
    log = TelemetryLog([TelemetrySample(t, LAT0, LON0, 6.0, 90.0, 0.0) for t in (99.9, 100.0, 100.1)])
    result = pipeline.process(scene.image, 100.02, log)
    cam = CameraModel(*scene.image.shape[1::-1])
    for rec in result.defects:
        forward, right = cam.ground_offset(*rec.detection.center, 6.0)
        north, east = to_local(LAT0, LON0, rec.location.lat, rec.location.lon)
        # heading 90: forward is east, right is south
        assert east == pytest.approx(forward, abs=0.01)
        assert north == pytest.approx(-right, abs=0.01)
    assert result.fix.delta_ms == pytest.approx(20, abs=1)


def test_sg13_annotated_output_matches_records(pipeline, make_scene):
    scene = make_scene(3)
    result = pipeline.process(scene.image)
    annotated = result.annotated(scene.image)
    assert annotated.shape == scene.image.shape
    changed = np.any(annotated != scene.image)
    assert changed == bool(result.defects)
