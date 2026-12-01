"""Pinhole camera on a downward facing gimbal, projected onto flat ground.

Used to turn pixel sizes into meters (SG-07) and to turn a pixel position
into a ground offset from the aircraft (JY-09, JY-10). It assumes flat
ground and no lens distortion. Both are listed as error sources in Table
XLIII and should be checked against the calibration checkerboard.

Conventions: image x grows to the right, y grows down. The top of the
image points in the direction the aircraft is facing. Tilt is the gimbal
angle away from straight down, positive toward the front.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from medic import config


@dataclass
class CameraModel:
    width: int
    height: int
    hfov_deg: float = config.CAMERA_HFOV_DEG
    fx: float | None = None   # from calibration, in pixels
    fy: float | None = None
    cx: float | None = None
    cy: float | None = None

    @property
    def focal_x(self) -> float:
        if self.fx:
            return self.fx
        return (self.width / 2) / math.tan(math.radians(self.hfov_deg) / 2)

    @property
    def focal_y(self) -> float:
        return self.fy or self.focal_x

    @property
    def center(self) -> tuple[float, float]:
        return (self.cx if self.cx is not None else self.width / 2,
                self.cy if self.cy is not None else self.height / 2)

    def ground_offset(self, x: float, y: float, altitude_m: float,
                      tilt_deg: float = 0.0) -> tuple[float, float] | None:
        """(forward_m, right_m) of the ground point seen at pixel (x, y).

        Returns None when the ray never reaches the ground (above the
        horizon) or the altitude is not usable.
        """
        if altitude_m is None or altitude_m <= 0:
            return None
        cx, cy = self.center
        u = (x - cx) / self.focal_x
        v = (y - cy) / self.focal_y
        t = math.radians(tilt_deg)
        forward = -v * math.cos(t) + math.sin(t)
        down = v * math.sin(t) + math.cos(t)
        if down <= 1e-6:
            return None
        s = altitude_m / down
        return forward * s, u * s

    def gsd(self, altitude_m: float, tilt_deg: float = 0.0) -> float:
        """Across-track ground sample distance at the image center (m/px)."""
        return altitude_m / (self.focal_x * math.cos(math.radians(tilt_deg)))

    def local_scale(self, x: float, y: float, altitude_m: float,
                    tilt_deg: float = 0.0) -> tuple[float, float] | None:
        """Meters per pixel along x and along y around pixel (x, y)."""
        pts = [self.ground_offset(px, py, altitude_m, tilt_deg)
               for px, py in ((x - 0.5, y), (x + 0.5, y), (x, y - 0.5), (x, y + 0.5))]
        if any(p is None for p in pts):
            return None
        sx = math.dist(pts[0], pts[1])
        sy = math.dist(pts[2], pts[3])
        return sx, sy
