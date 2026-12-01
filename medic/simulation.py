"""Simulated inspection flight for demos and integration testing.

Builds a synthetic aerial road strip, flies a straight route over it and
yields camera frames with the telemetry the aircraft would report. Because
the simulator placed every defect itself, the true coordinates are known
and geolocation error can be measured without a drone (same idea as JY-09,
but on synthetic data).

A few faults are injected on purpose so the demo shows how they are
handled: one motion-blurred frame (SG-02), one frame during a GPS dropout
and one with stale telemetry (SG-10).

The default route follows Hudson Street along the west side of the Stevens
campus (start point and 13.1 degree heading taken from OpenStreetMap). Only
the coordinates are real, the imagery is generated.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from medic.camera import CameraModel
from medic.geo import TelemetrySample, haversine_m, offset_position
from medic.synthetic import generate_road_strip

HUDSON_ST_START = (40.74329, -74.02797)
HUDSON_ST_HEADING = 13.1


@dataclass
class SimFrame:
    index: int
    image: np.ndarray
    captured_at: float
    telemetry: TelemetrySample
    true_lat: float
    true_lon: float
    note: str = ""
    crop_origin: tuple[int, int] = (0, 0)  # top-left of the frame in strip pixels

    def form_fields(self) -> dict:
        """Telemetry as upload form fields for POST /inspections/<id>/images."""
        t = self.telemetry
        fields = {
            "captured_at": f"{self.captured_at:.3f}",
            "telemetry_timestamp": f"{t.timestamp:.3f}",
            "altitude_m": f"{t.alt_m:.2f}",
            "heading_deg": f"{t.heading_deg:.1f}",
            "tilt_deg": f"{t.tilt_deg:.1f}",
            "gps_fix": "1" if t.fix else "0",
        }
        if t.lat is not None:
            fields["latitude"] = f"{t.lat:.8f}"
            fields["longitude"] = f"{t.lon:.8f}"
        return fields


@dataclass
class TruthDefect:
    label: str
    lat: float
    lon: float
    length_m: float


class MissionSimulator:
    def __init__(self, start=HUDSON_ST_START, heading_deg: float = HUDSON_ST_HEADING,
                 length_m: float = 80.0, altitude_m: float = 10.0,
                 frame_size: tuple[int, int] = (1920, 1080), overlap: float = 0.3,
                 speed_mps: float = 3.0, gps_noise_m: float = 0.3, potholes: int = 6,
                 cracks: int = 5, faults: bool = True, seed: int = 7):
        self.start = start
        self.heading = heading_deg
        self.length_m = length_m
        self.altitude = altitude_m
        self.w, self.h = frame_size
        self.speed = speed_mps
        self.gps_noise = gps_noise_m
        self.faults = faults
        self.rng = np.random.default_rng(seed)

        self.camera = CameraModel(self.w, self.h)
        self.gsd = self.camera.gsd(altitude_m)
        self.footprint_along = self.h * self.gsd
        self.step = self.footprint_along * (1 - overlap)
        self.count = int(length_m // self.step) + 1
        self.margin_px = 40

        strip_w = (self.w + 2 * self.margin_px) * self.gsd
        strip_len = length_m + self.footprint_along
        self.scene = generate_road_strip(self.rng, strip_len, strip_w, self.gsd,
                                         potholes=potholes, cracks=cracks)
        self.strip_h, self.strip_w = self.scene.image.shape[:2]

        # spread the injected faults over the flight
        n = self.count
        self.fault_at = {} if not faults else {
            max(1, n // 4): "motion blur",
            max(2, n // 2): "gps dropout",
            max(3, (3 * n) // 4): "stale telemetry",
        }

    # strip pixel <-> route coordinates -------------------------------------

    def _along(self, y: float) -> float:
        """Distance along the route (m) of a strip row."""
        return self.length_m + self.footprint_along / 2 - y * self.gsd

    def _row(self, along: float) -> float:
        return (self.length_m + self.footprint_along / 2 - along) / self.gsd

    def route_point(self, along: float, right: float = 0.0) -> tuple[float, float]:
        h = math.radians(self.heading)
        north = along * math.cos(h) - right * math.sin(h)
        east = along * math.sin(h) + right * math.cos(h)
        return offset_position(self.start[0], self.start[1], north, east)

    def ground_truth(self) -> list[TruthDefect]:
        truth = []
        for ann in self.scene.annotations:
            x1, y1, x2, y2 = ann.bbox
            along = self._along((y1 + y2) / 2)
            right = ((x1 + x2) / 2 - self.strip_w / 2) * self.gsd
            lat, lon = self.route_point(along, right)
            truth.append(TruthDefect(ann.label, lat, lon, ann.length_px * self.gsd))
        return truth

    # frames ------------------------------------------------------------

    def frames(self, t0: float | None = None):
        t0 = time.time() if t0 is None else t0
        for k in range(self.count):
            along = k * self.step
            yc = int(round(self._row(along)))
            y1 = min(max(0, yc - self.h // 2), self.strip_h - self.h)
            x1 = (self.strip_w - self.w) // 2
            image = self.scene.image[y1:y1 + self.h, x1:x1 + self.w].copy()
            true_lat, true_lon = self.route_point(along)

            noise_n, noise_e = self.rng.normal(0, self.gps_noise, 2) if self.gps_noise else (0.0, 0.0)
            lat, lon = offset_position(true_lat, true_lon, noise_n, noise_e)
            captured_at = t0 + along / self.speed
            sample = TelemetrySample(captured_at + self.rng.uniform(-0.04, 0.04), lat, lon,
                                     self.altitude + self.rng.normal(0, 0.05), self.heading, 0.0)

            note = self.fault_at.get(k, "")
            if note == "motion blur":
                kernel = np.zeros((31, 31), np.float32)
                kernel[:, 15] = 1 / 31  # streaks along the flight direction
                image = cv2.filter2D(image, -1, kernel)
            elif note == "gps dropout":
                sample.lat = sample.lon = None
                sample.fix = False
            elif note == "stale telemetry":
                sample.timestamp = captured_at - 0.8

            yield SimFrame(k, image, captured_at, sample, true_lat, true_lon, note, (x1, y1))


def compare_with_truth(truth: list[TruthDefect], hazards: list[dict], max_match_m: float = 5.0) -> dict:
    """Match each true defect to the nearest stored hazard of the same class.

    Errors are horizontal distances in meters. A defect with no hazard of its
    class within `max_match_m` counts as missed.
    """
    errors, missed = [], 0
    for t in truth:
        dists = [haversine_m(t.lat, t.lon, h["latitude"], h["longitude"])
                 for h in hazards if h["category"] == t.label and h.get("latitude") is not None]
        best = min(dists, default=None)
        if best is None or best > max_match_m:
            missed += 1
        else:
            errors.append(best)
    return {
        "true_defects": len(truth),
        "matched": len(errors),
        "missed": missed,
        "mean_error_m": round(sum(errors) / len(errors), 2) if errors else None,
        "max_error_m": round(max(errors), 2) if errors else None,
    }
