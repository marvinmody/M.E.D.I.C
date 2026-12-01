"""GPS association, defect geolocation and repeated observation matching.

Covers SG-09 (telemetry and timestamps), SG-10 (uncertainty handling),
SG-11 (multi-frame association) and the software side of JY-09/JY-10.

The aircraft position is not the defect position. A defect is placed at the
aircraft position plus the ground offset of its pixel, rotated by heading.
When something needed for that is missing the location is flagged, and a
missing coordinate is stored as missing, never as 0, 0.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

from medic import config
from medic.camera import CameraModel

EARTH_RADIUS_M = 6378137.0


@dataclass
class TelemetrySample:
    timestamp: float               # unix time in seconds
    lat: float | None
    lon: float | None
    alt_m: float | None = None     # height above the road
    heading_deg: float = 0.0       # 0 is north, clockwise
    tilt_deg: float | None = 0.0   # gimbal angle away from straight down
    fix: bool = True               # receiver reports a valid fix

    def has_position(self) -> bool:
        if not self.fix or self.lat is None or self.lon is None:
            return False
        if not (math.isfinite(self.lat) and math.isfinite(self.lon)):
            return False
        if not (-90 <= self.lat <= 90 and -180 <= self.lon <= 180):
            return False
        return not (self.lat == 0 and self.lon == 0)  # a classic "no fix" value

    @classmethod
    def from_dict(cls, d: dict) -> "TelemetrySample":
        def num(key, default=None):
            value = d.get(key, default)
            if value in (None, ""):
                return default
            return float(value)
        return cls(timestamp=num("timestamp"), lat=num("lat", num("latitude")),
                   lon=num("lon", num("longitude")), alt_m=num("alt_m", num("altitude_m")),
                   heading_deg=num("heading_deg", 0.0), tilt_deg=num("tilt_deg", None),
                   fix=bool(d.get("fix", True)))


class TelemetryLog:
    """Time-sorted telemetry with nearest-sample lookup."""

    def __init__(self, samples=()):
        self.samples: list[TelemetrySample] = sorted(samples, key=lambda s: s.timestamp)
        self._times = [s.timestamp for s in self.samples]

    def add(self, sample: TelemetrySample) -> None:
        i = bisect.bisect(self._times, sample.timestamp)
        self._times.insert(i, sample.timestamp)
        self.samples.insert(i, sample)

    def nearest(self, t: float):
        if not self.samples:
            return None, None
        i = bisect.bisect_left(self._times, t)
        options = [j for j in (i - 1, i) if 0 <= j < len(self.samples)]
        j = min(options, key=lambda k: abs(self._times[k] - t))
        return self.samples[j], abs(self._times[j] - t)


@dataclass
class Fix:
    sample: TelemetrySample | None
    delta_ms: float | None
    quality: str      # good, stale or unavailable
    reason: str = ""


def associate(telemetry, frame_time: float | None,
              tolerance_s: float = config.TIMESTAMP_TOLERANCE_S) -> Fix:
    """Pick the telemetry sample for a frame and judge how much to trust it.

    `telemetry` can be a TelemetryLog or a single TelemetrySample (when the
    frame arrived with its own position attached).
    """
    if telemetry is None:
        return Fix(None, None, "unavailable", "no telemetry")
    if isinstance(telemetry, TelemetrySample):
        sample = telemetry
        delta = 0.0 if frame_time is None else abs(sample.timestamp - frame_time)
    else:
        if frame_time is None:
            return Fix(None, None, "unavailable", "frame has no timestamp")
        sample, delta = telemetry.nearest(frame_time)
        if sample is None:
            return Fix(None, None, "unavailable", "no telemetry")

    delta_ms = delta * 1000
    if not sample.has_position():
        return Fix(sample, delta_ms, "unavailable", "no valid GPS fix")
    if delta > tolerance_s:
        return Fix(sample, delta_ms, "stale", f"nearest telemetry is {delta_ms:.0f} ms from the frame")
    return Fix(sample, delta_ms, "good")


def offset_position(lat: float, lon: float, north_m: float, east_m: float) -> tuple[float, float]:
    """Move a coordinate by a small metric offset (local tangent plane)."""
    dlat = math.degrees(north_m / EARTH_RADIUS_M)
    dlon = math.degrees(east_m / (EARTH_RADIUS_M * math.cos(math.radians(lat))))
    return lat + dlat, lon + dlon


def to_local(lat0: float, lon0: float, lat: float, lon: float) -> tuple[float, float]:
    """(north_m, east_m) of a point relative to a reference coordinate."""
    north = math.radians(lat - lat0) * EARTH_RADIUS_M
    east = math.radians(lon - lon0) * EARTH_RADIUS_M * math.cos(math.radians(lat0))
    return north, east


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


@dataclass
class GeoEstimate:
    lat: float | None
    lon: float | None
    quality: str        # good, stale, approximate or unavailable
    reason: str = ""

    def to_dict(self) -> dict:
        return {"latitude": self.lat, "longitude": self.lon,
                "quality": self.quality, "reason": self.reason}


def locate_defect(pixel: tuple[float, float], camera: CameraModel, fix: Fix) -> GeoEstimate:
    if fix.quality == "unavailable":
        return GeoEstimate(None, None, "unavailable", fix.reason)
    s = fix.sample
    notes = [fix.reason] if fix.reason else []
    quality = fix.quality

    if s.alt_m is None or s.alt_m <= 0:
        # Without altitude the pixel offset can't be scaled. The aircraft
        # position is still within one footprint of the defect.
        notes.append("no altitude, used aircraft position")
        return GeoEstimate(s.lat, s.lon, "approximate", "; ".join(notes))

    tilt = s.tilt_deg
    if tilt is None:
        tilt = 0.0
        notes.append("no gimbal angle, assumed straight down")
        quality = "approximate"
    elif abs(tilt) > config.MAX_CAMERA_TILT_DEG:
        notes.append(f"gimbal tilt {tilt:.0f} deg is outside the validated range")
        quality = "approximate"

    offset = camera.ground_offset(pixel[0], pixel[1], s.alt_m, tilt)
    if offset is None:
        return GeoEstimate(None, None, "unavailable", "pixel does not project onto the ground")
    forward, right = offset
    h = math.radians(s.heading_deg)
    north = forward * math.cos(h) - right * math.sin(h)
    east = forward * math.sin(h) + right * math.cos(h)
    lat, lon = offset_position(s.lat, s.lon, north, east)
    return GeoEstimate(lat, lon, quality, "; ".join(notes))


def same_defect(a: dict, b: dict, radius_m: float = config.DUPLICATE_RADIUS_M) -> bool:
    """Whether two records are probably the same physical defect.

    Records are dicts with category, latitude, longitude and optionally
    length_m. Records without a location are never merged.
    """
    if a.get("category") != b.get("category"):
        return False
    if None in (a.get("latitude"), a.get("longitude"), b.get("latitude"), b.get("longitude")):
        return False
    size = max(a.get("length_m") or 0.0, b.get("length_m") or 0.0)
    distance = haversine_m(a["latitude"], a["longitude"], b["latitude"], b["longitude"])
    return distance <= radius_m + size / 2


def find_match(candidate: dict, existing, radius_m: float = config.DUPLICATE_RADIUS_M):
    """Closest existing record that is the same defect as `candidate`, or None."""
    best, best_d = None, math.inf
    for rec in existing:
        if same_defect(candidate, rec, radius_m):
            d = haversine_m(candidate["latitude"], candidate["longitude"],
                            rec["latitude"], rec["longitude"])
            if d < best_d:
                best, best_d = rec, d
    return best
