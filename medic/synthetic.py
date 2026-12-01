"""Synthetic road imagery for development and testing.

We do not have flight imagery yet (inspection data collection is scheduled
for March 2027), so this module draws simple asphalt scenes with potholes,
cracks and a few things that should NOT be detected (shadows, lane paint,
grass). Every defect that gets drawn is also recorded as an annotation, which
gives us ground truth for the evaluation script and the unit tests.

These images are only for exercising the software. They are not evidence for
MM-02 or MM-03, which need the independent labeled dataset in Table XXXIV.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from medic.config import CLASSES


@dataclass
class Annotation:
    label: str
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels
    length_px: float
    width_px: float
    area_px: float

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "bbox": list(self.bbox),
            "length_px": round(self.length_px, 1),
            "width_px": round(self.width_px, 1),
            "area_px": round(self.area_px, 1),
        }

    def to_yolo(self, image_w: int, image_h: int) -> str:
        x1, y1, x2, y2 = self.bbox
        cx = (x1 + x2) / 2 / image_w
        cy = (y1 + y2) / 2 / image_h
        w = (x2 - x1) / image_w
        h = (y2 - y1) / image_h
        return f"{CLASSES.index(self.label)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


@dataclass
class Scene:
    image: np.ndarray                      # BGR uint8
    annotations: list[Annotation] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# texture helpers


def smooth_noise(shape: tuple[int, int], sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Zero mean, unit variance noise with features roughly `sigma` px wide."""
    h, w = shape
    if sigma <= 2:
        noise = rng.standard_normal((h, w), dtype=np.float32)
        if sigma > 0:
            noise = cv2.GaussianBlur(noise, (0, 0), sigma)
    else:
        # Large blurs are slow at full size, so build the noise small and
        # scale it up. The result looks the same.
        f = max(1, int(sigma // 2))
        small = rng.standard_normal((h // f + 2, w // f + 2), dtype=np.float32)
        small = cv2.GaussianBlur(small, (0, 0), sigma / f)
        noise = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    noise -= noise.mean()
    noise /= noise.std() + 1e-6
    return noise


def asphalt(shape: tuple[int, int], rng: np.random.Generator, base: float | None = None) -> np.ndarray:
    """Gray asphalt texture as float32, before any color is added."""
    h, w = shape
    base = rng.uniform(95, 125) if base is None else base
    gray = np.full((h, w), base, np.float32)
    for sigma, amp in ((0, 6.0), (1.5, 6.0), (12, 4.0), (60, 4.0)):
        gray += smooth_noise((h, w), sigma, rng) * amp

    # loose aggregate, a sprinkle of lighter and darker stones
    count = int(h * w * 0.0015)
    ys = rng.integers(0, h, count)
    xs = rng.integers(0, w, count)
    gray[ys, xs] += rng.normal(0, 30, count).astype(np.float32)
    return cv2.GaussianBlur(gray, (0, 0), 0.6)


def concrete(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    h, w = shape
    gray = np.full((h, w), rng.uniform(150, 170), np.float32)
    for sigma, amp in ((0, 4.0), (2, 3.0), (40, 5.0)):
        gray += smooth_noise((h, w), sigma, rng) * amp
    return gray


def grass(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Green, saturated and noisy. Returned as BGR float32."""
    h, w = shape
    light = 1.0 + 0.18 * smooth_noise((h, w), 1, rng) + 0.12 * smooth_noise((h, w), 25, rng)
    bgr = np.empty((h, w, 3), np.float32)
    bgr[..., 0] = 55 * light
    bgr[..., 1] = 115 * light
    bgr[..., 2] = 70 * light
    return bgr


def gray_to_bgr(gray: np.ndarray) -> np.ndarray:
    """Asphalt is not perfectly neutral, it leans slightly blue."""
    return np.dstack([gray + 3, gray + 1, gray - 1])


def _paste(img: np.ndarray, roi: tuple[slice, slice], amount: np.ndarray) -> None:
    """Darken (negative amount) or lighten an ROI on all color channels."""
    img[roi] += amount[..., None]


def _clip_roi(x: int, y: int, w: int, h: int, shape, pad: int):
    H, W = shape[:2]
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(W, x + w + pad), min(H, y + h + pad)
    return x1, y1, x2, y2


# ---------------------------------------------------------------------------
# defects and distractors


def draw_pothole(img: np.ndarray, center: tuple[float, float], radius: float,
                 rng: np.random.Generator) -> Annotation | None:
    """Darken an irregular, roughly elliptical patch with a broken rim."""
    cx, cy = center
    stretch = rng.uniform(0.55, 1.0)
    angle = rng.uniform(0, math.pi)
    t = np.linspace(0, 2 * math.pi, 64, endpoint=False)
    r = np.ones_like(t)
    for j in range(2, 6):
        r += rng.uniform(0, 0.09) * np.sin(j * t + rng.uniform(0, 2 * math.pi))
    xs = radius * r * np.cos(t)
    ys = radius * stretch * r * np.sin(t)
    ca, sa = math.cos(angle), math.sin(angle)
    pts = np.stack([cx + xs * ca - ys * sa, cy + xs * sa + ys * ca], axis=1)
    pts = pts.round().astype(np.int32)

    x, y, w, h = cv2.boundingRect(pts)
    x1, y1, x2, y2 = _clip_roi(x, y, w, h, img.shape, pad=10)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
    cv2.fillPoly(mask, [pts - [x1, y1]], 255)
    if mask.sum() == 0:
        return None

    roi = (slice(y1, y2), slice(x1, x2))
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dist /= max(float(dist.max()), 1.0)
    depth = rng.uniform(42, 62) + 22 * np.sqrt(dist)
    texture = smooth_noise(mask.shape, 1.2, rng) * 9
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 1.4)
    rim = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) - mask
    rim = cv2.GaussianBlur(rim.astype(np.float32) / 255, (0, 0), 1.5)
    _paste(img, roi, -soft * (depth - texture) + rim * rng.uniform(5, 12))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
    bx, by, bw, bh = cv2.boundingRect(contour)
    return Annotation(
        label="pothole",
        bbox=(x1 + bx, y1 + by, x1 + bx + bw, y1 + by + bh),
        length_px=float(max(rw, rh)),
        width_px=float(min(rw, rh)),
        area_px=float(np.count_nonzero(mask)),
    )


def _random_walk(start, heading: float, length: float, rng, step: float = 4.0):
    pts = [start]
    headings = [heading]
    for _ in range(max(2, int(length / step))):
        heading += rng.normal(0, 0.16)
        x, y = pts[-1]
        pts.append((x + step * math.cos(heading), y + step * math.sin(heading)))
        headings.append(heading)
    return pts, headings


def draw_crack(img: np.ndarray, start: tuple[float, float], heading: float, length: float,
               rng: np.random.Generator, thickness: int | None = None) -> Annotation | None:
    """Draw a meandering dark line with up to two branches."""
    thickness = int(rng.integers(2, 4)) if thickness is None else thickness
    main, headings = _random_walk(start, heading, length, rng)
    paths = [main]
    for _ in range(int(rng.integers(0, 3))):
        j = int(rng.integers(len(main) // 4, max(len(main) // 4 + 1, 3 * len(main) // 4)))
        side = rng.choice([-1.0, 1.0])
        branch, _ = _random_walk(main[j], headings[j] + side * rng.uniform(0.5, 1.1),
                                 length * rng.uniform(0.2, 0.45), rng)
        paths.append(branch)

    H, W = img.shape[:2]
    visible_length = 0.0
    for path in paths:
        for (xa, ya), (xb, yb) in zip(path[:-1], path[1:]):
            if 0 <= xa < W and 0 <= ya < H and 0 <= xb < W and 0 <= yb < H:
                visible_length += math.hypot(xb - xa, yb - ya)
    if visible_length < 20:
        return None

    # Only allocate a mask around the crack, the road strip can be huge.
    all_pts = np.array([p for path in paths for p in path])
    bx, by, bw, bh = cv2.boundingRect(all_pts.round().astype(np.int32))
    rx1, ry1, rx2, ry2 = _clip_roi(bx, by, bw, bh, img.shape, pad=thickness + 4)
    if rx2 <= rx1 or ry2 <= ry1:
        return None
    mask = np.zeros((ry2 - ry1, rx2 - rx1), np.uint8)
    for path in paths:
        arr = np.array(path) - [rx1, ry1]
        cv2.polylines(mask, [arr.round().astype(np.int32)], False, 255, thickness, cv2.LINE_8)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None

    roi = (slice(ry1, ry2), slice(rx1, rx2))
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 0.7)
    _paste(img, roi, -soft * rng.uniform(48, 70))

    return Annotation(
        label="crack",
        bbox=(rx1 + int(xs.min()), ry1 + int(ys.min()), rx1 + int(xs.max()) + 1, ry1 + int(ys.max()) + 1),
        length_px=visible_length,
        width_px=float(thickness),
        area_px=float(len(xs)),
    )


def draw_shadow(img: np.ndarray, rng: np.random.Generator) -> None:
    """A soft-edged dark region, like a tree or a pole shadow."""
    H, W = img.shape[:2]
    cx, cy = rng.uniform(0, W), rng.uniform(0, H)
    radius = rng.uniform(0.15, 0.35) * W
    t = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    r = radius * (1 + 0.25 * rng.standard_normal(len(t)))
    pts = np.stack([cx + r * np.cos(t), cy + 0.6 * r * np.sin(t)], 1).round().astype(np.int32)
    mask = np.zeros((H, W), np.float32)
    cv2.fillPoly(mask, [pts], 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), rng.uniform(10, 22))
    img *= (1 - mask * rng.uniform(0.25, 0.4))[..., None]


def draw_lane_paint(img: np.ndarray, x_center: float, width: float, rng: np.random.Generator,
                    color=(222, 222, 222), dashed: bool = False) -> None:
    """Vertical lane marking, solid or dashed (dash is a third of the period)."""
    H, W = img.shape[:2]
    # work on a narrow band of columns around the line
    xa = max(0, int(x_center - width / 2) - 4)
    xb = min(W, int(x_center + width / 2) + 5)
    band = img[:, xa:xb]
    mask = np.zeros(band.shape[:2], np.float32)
    x1 = int(round(x_center - width / 2)) - xa
    x2 = int(round(x_center + width / 2)) - xa
    if dashed:
        period = int(rng.integers(500, 700))
        offset = int(rng.integers(0, period))
        for y in range(-offset, H, period):
            mask[max(0, y):max(0, y + period // 3), x1:x2] = 1.0
    else:
        mask[:, x1:x2] = 1.0
    wear = np.clip(1.0 - 0.15 * smooth_noise(mask.shape, 3, rng) ** 2, 0.5, 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), 1.0) * wear
    paint = np.array(color, np.float32)
    band[:] = band * (1 - mask[..., None]) + paint * mask[..., None]


def finish(img: np.ndarray) -> np.ndarray:
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# full scenes


def generate_sample(rng: np.random.Generator, size: tuple[int, int] = (1280, 720),
                    potholes: int | None = None, cracks: int | None = None,
                    shadow: bool | None = None, paint: bool | None = None) -> Scene:
    """A close-up road surface frame with random defects.

    Counts are random when left as None. Roughly one frame in six ends up
    with no defects at all so the false positive rate can be measured.
    """
    w, h = size
    img = gray_to_bgr(asphalt((h, w), rng))
    scene = Scene(image=img)

    if paint is None:
        paint = rng.random() < 0.35
    if paint:
        draw_lane_paint(img, rng.uniform(0.2, 0.8) * w, w * 0.012, rng, dashed=rng.random() < 0.5)
        scene.conditions.append("road_marking")

    if potholes is None and cracks is None and rng.random() < 0.18:
        potholes, cracks = 0, 0
    if potholes is None:
        potholes = int(rng.choice([0, 1, 1, 2, 3]))
    if cracks is None:
        cracks = int(rng.choice([0, 1, 1, 2]))

    placed: list[tuple[float, float, float]] = []
    for _ in range(potholes):
        for _attempt in range(20):
            radius = rng.uniform(0.025, 0.075) * w
            cx = rng.uniform(radius + 10, w - radius - 10)
            cy = rng.uniform(radius + 10, h - radius - 10)
            if all(math.hypot(cx - px, cy - py) > radius + pr + 25 for px, py, pr in placed):
                break
        else:
            continue
        ann = draw_pothole(img, (cx, cy), radius, rng)
        if ann:
            placed.append((cx, cy, radius))
            scene.annotations.append(ann)

    for _ in range(cracks):
        length = rng.uniform(0.25, 0.6) * w
        heading = rng.uniform(0, 2 * math.pi)
        start = (rng.uniform(0.15, 0.85) * w, rng.uniform(0.15, 0.85) * h)
        ann = draw_crack(img, start, heading, length, rng)
        if ann:
            scene.annotations.append(ann)

    if shadow is None:
        shadow = rng.random() < 0.3
    if shadow:
        draw_shadow(img, rng)
        scene.conditions.append("shadow")

    if not scene.annotations:
        scene.conditions.append("defect_free")
    if len(scene.annotations) > 1:
        scene.conditions.append("multiple_defects")
    scene.image = finish(img)
    return scene


def generate_road_strip(rng: np.random.Generator, length_m: float, width_m: float, gsd_m: float,
                        road_width_m: float = 7.2, sidewalk_m: float = 2.0,
                        potholes: int = 6, cracks: int = 5) -> Scene:
    """A long aerial view of a two lane road, used by the mission simulator.

    The road runs top to bottom. Pixel (x, y) maps to `x * gsd_m` meters
    across and `y * gsd_m` meters along the strip.
    """
    W = int(round(width_m / gsd_m))
    H = int(round(length_m / gsd_m))
    cx = W / 2
    road_half = road_width_m / 2 / gsd_m
    walk = sidewalk_m / gsd_m

    img = grass((H, W), rng)
    walk_mask = np.zeros(W, bool)
    walk_mask[int(cx - road_half - walk):int(cx + road_half + walk)] = True
    img[:, walk_mask] = gray_to_bgr(concrete((H, int(walk_mask.sum())), rng))
    road_cols = slice(int(cx - road_half), int(cx + road_half))
    img[:, road_cols] = gray_to_bgr(asphalt((H, road_cols.stop - road_cols.start), rng, base=105))
    for side in (-1, 1):  # curb
        x = int(cx + side * road_half)
        img[:, max(0, x - 3):x + 3] *= 0.8

    line_w = 0.12 / gsd_m
    yellow = (60, 185, 215)
    draw_lane_paint(img, cx - 0.1 / gsd_m, line_w, rng, color=yellow)
    draw_lane_paint(img, cx + 0.1 / gsd_m, line_w, rng, color=yellow)
    for side in (-1, 1):
        draw_lane_paint(img, cx + side * (road_half - 0.3 / gsd_m), line_w, rng)

    scene = Scene(image=img, conditions=["aerial", "road_marking"])
    lane_min = cx - road_half + 0.6 / gsd_m
    lane_max = cx + road_half - 0.6 / gsd_m

    # Spread defects along the strip so most frames have something in them.
    slots = np.linspace(0.08, 0.92, potholes + cracks)
    rng.shuffle(slots)
    kinds = ["pothole"] * potholes + ["crack"] * cracks
    for kind, frac in zip(kinds, slots):
        y = frac * H + rng.uniform(-0.03, 0.03) * H
        if kind == "pothole":
            radius = rng.uniform(0.14, 0.45) / gsd_m
            x = rng.uniform(lane_min + radius, lane_max - radius)
            if abs(x - cx) < radius + 0.2 / gsd_m:  # keep off the center line
                x += (radius + 0.4 / gsd_m) * (1 if x >= cx else -1)
            ann = draw_pothole(img, (x, y), radius, rng)
        elif rng.random() < 0.6:
            # longitudinal crack, runs with the road
            length = rng.uniform(0.7, 3.2) / gsd_m
            heading = rng.choice([math.pi / 2, -math.pi / 2]) + rng.normal(0, 0.12)
            x = rng.uniform(lane_min + 0.3 / gsd_m, lane_max - 0.3 / gsd_m)
            ann = draw_crack(img, (x, y), heading, length, rng)
        else:
            # transverse crack, kept shorter than the road is wide
            length = rng.uniform(0.7, road_width_m - 2.0) / gsd_m
            heading = rng.normal(0, 0.12)
            ann = draw_crack(img, (lane_min, y), heading, length, rng)
        if ann:
            scene.annotations.append(ann)

    scene.image = finish(img)
    return scene
