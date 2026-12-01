"""SG-09 (telemetry and timestamps), SG-10 (uncertainty) and SG-11 (multi-frame association)."""

import math

import numpy as np
import pytest

from medic.camera import CameraModel
from medic.geo import (Fix, TelemetryLog, TelemetrySample, associate, find_match, haversine_m,
                       locate_defect, offset_position, same_defect, to_local)

LAT0, LON0 = 40.7449, -74.0256  # Castle Point, Hoboken
CAM = CameraModel(1920, 1080)


def flight_log(start=1_800_000_000.0, seconds=30, hz=10, speed=5.0, heading=0.0):
    """Straight flight at constant speed, telemetry at `hz`."""
    samples = []
    for i in range(int(seconds * hz)):
        t = start + i / hz
        north = speed * (i / hz) * math.cos(math.radians(heading))
        east = speed * (i / hz) * math.sin(math.radians(heading))
        lat, lon = offset_position(LAT0, LON0, north, east)
        samples.append(TelemetrySample(t, lat, lon, 12.0, heading, 0.0))
    return TelemetryLog(samples)


def test_geo_helpers_round_trip():
    lat, lon = offset_position(LAT0, LON0, 120.0, -45.0)
    north, east = to_local(LAT0, LON0, lat, lon)
    assert north == pytest.approx(120.0, abs=0.01)
    assert east == pytest.approx(-45.0, abs=0.01)
    assert haversine_m(LAT0, LON0, lat, lon) == pytest.approx(math.hypot(120, 45), rel=1e-3)


def test_sg09_frames_matched_to_nearest_telemetry():
    log = flight_log()
    rng = np.random.default_rng(1)
    for k in range(120):  # at least 100 frames
        frame_t = log.samples[2 * k].timestamp + rng.uniform(-0.045, 0.045)
        fix = associate(log, frame_t)
        assert fix.quality == "good"
        assert fix.delta_ms <= 50 + 1e-6
        assert fix.delta_ms <= 200


def test_sg09_sample_fields_parsed():
    s = TelemetrySample.from_dict({"timestamp": "1800000000.25", "latitude": "40.7449",
                                   "longitude": -74.0256, "altitude_m": 12, "heading_deg": 90,
                                   "tilt_deg": 5})
    assert (s.timestamp, s.lat, s.lon, s.alt_m, s.heading_deg, s.tilt_deg) == \
        (1800000000.25, 40.7449, -74.0256, 12.0, 90.0, 5.0)


@pytest.mark.parametrize("heading,pixel,expected_north,expected_east", [
    (0.0, (960, 440), 1, 0),     # forward of center while flying north -> north
    (90.0, (960, 440), 0, 1),    # forward while flying east -> east
    (90.0, (1060, 540), -1, 0),  # right of center while flying east -> south
])
def test_sg09_defect_offset_follows_heading(heading, pixel, expected_north, expected_east):
    sample = TelemetrySample(0.0, LAT0, LON0, 10.0, heading, 0.0)
    est = locate_defect(pixel, CAM, Fix(sample, 0.0, "good"))
    north, east = to_local(LAT0, LON0, est.lat, est.lon)
    dist = 100 * CAM.gsd(10.0)
    assert north == pytest.approx(expected_north * dist, abs=0.01)
    assert east == pytest.approx(expected_east * dist, abs=0.01)


def test_sg09_tilt_is_corrected():
    """The Section X.E example would be 5.29 m off if the tilt were ignored."""
    sample = TelemetrySample(0.0, LAT0, LON0, 30.0, 0.0, 10.0)
    est = locate_defect((960, 540), CAM, Fix(sample, 0.0, "good"))
    north, _ = to_local(LAT0, LON0, est.lat, est.lon)
    assert north == pytest.approx(5.29, abs=0.01)


@pytest.mark.parametrize("sample,quality", [
    (TelemetrySample(0.0, LAT0, LON0, 10.0, fix=False), "unavailable"),  # no GPS fix
    (TelemetrySample(0.0, 95.0, LON0, 10.0), "unavailable"),             # invalid latitude
    (TelemetrySample(0.0, 0.0, 0.0, 10.0), "unavailable"),               # 0,0 placeholder
    (TelemetrySample(0.0, None, None, 10.0), "unavailable"),
])
def test_sg10_missing_or_invalid_position_flagged(sample, quality):
    for _ in range(5):
        fix = associate(sample, 0.0)
        est = locate_defect((960, 540), CAM, fix)
        assert est.quality == quality
        assert est.lat is None and est.lon is None  # never replaced with zeros


def test_sg10_stale_telemetry_flagged():
    log = flight_log(seconds=5)
    for _ in range(5):
        fix = associate(log, log.samples[-1].timestamp + 0.6)
        assert fix.quality == "stale"
        assert "ms" in fix.reason
        assert locate_defect((960, 540), CAM, fix).quality == "stale"


def test_sg10_missing_orientation_or_altitude_is_approximate():
    no_tilt = TelemetrySample(0.0, LAT0, LON0, 10.0, 0.0, None)
    est = locate_defect((960, 540), CAM, associate(no_tilt, 0.0))
    assert est.quality == "approximate" and "assumed" in est.reason
    no_alt = TelemetrySample(0.0, LAT0, LON0, None)
    est = locate_defect((100, 100), CAM, associate(no_alt, 0.0))
    assert est.quality == "approximate" and (est.lat, est.lon) == (LAT0, LON0)


def test_sg10_frame_without_timestamp_or_log():
    assert associate(None, 0.0).quality == "unavailable"
    assert associate(flight_log(seconds=1), None).quality == "unavailable"
    assert associate(TelemetryLog(), 5.0).quality == "unavailable"


def _observations(rng, lat, lon, n, noise_m=0.5, category="pothole", length=0.5):
    out = []
    for _ in range(n):
        la, lo = offset_position(lat, lon, rng.normal(0, noise_m), rng.normal(0, noise_m))
        out.append({"category": category, "latitude": la, "longitude": lo, "length_m": length})
    return out


def _cluster(observations):
    records = []
    for obs in observations:
        match = find_match(obs, records)
        if match is None:
            records.append(dict(obs, observations=1))
        else:
            match["observations"] += 1
    return records


def test_sg11_repeated_observations_suppressed():
    """20 sequences of one defect seen 3-5 times, proposed >= 95 % suppression."""
    rng = np.random.default_rng(5)
    expected_redundant = remaining = 0
    for k in range(20):
        lat, lon = offset_position(LAT0, LON0, 30.0 * k, 0.0)
        n = int(rng.integers(3, 6))
        records = _cluster(_observations(rng, lat, lon, n))
        expected_redundant += n - 1
        remaining += len(records) - 1
    assert 1 - remaining / expected_redundant >= 0.95


def test_sg11_nearby_distinct_defects_not_merged():
    """20 pairs of separate potholes 3 m apart, proposed <= 5 % incorrect merging."""
    rng = np.random.default_rng(6)
    merged = 0
    for k in range(20):
        lat, lon = offset_position(LAT0, LON0, 30.0 * k, 0.0)
        lat2, lon2 = offset_position(lat, lon, 0.0, 3.0)
        obs = _observations(rng, lat, lon, 3, noise_m=0.3) + _observations(rng, lat2, lon2, 3, noise_m=0.3)
        merged += len(_cluster(obs)) < 2
    assert merged / 20 <= 0.05


def test_sg11_different_classes_or_missing_location_never_merge():
    a = {"category": "pothole", "latitude": LAT0, "longitude": LON0}
    assert not same_defect(a, dict(a, category="crack"))
    assert not same_defect(a, dict(a, latitude=None))
