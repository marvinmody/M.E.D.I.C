"""Step-by-step explanation of how one frame was processed.

Used by the frame walkthrough page so we can show, during a demo or while
debugging, what each stage of the pipeline actually saw: the quality check,
the road surface mask, the pothole and crack maps, which detections were
kept, how they were measured and where they ended up on the map.

Everything is recomputed from the stored original frame with the detector
that is active now, so if the detector changed since the frame was uploaded
the walkthrough shows what the current one would do.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from medic import config
from medic.annotate import COLORS, REVIEW_COLOR, draw_detections
from medic.camera import CameraModel
from medic.detectors.base import Detection, apply_confidence_policy
from medic.geo import Fix, TelemetrySample, locate_defect, offset_position
from medic.preprocess import letterbox
from medic.quality import assess_quality
from medic.severity import estimate_severity, measure

DISPLAY_WIDTH = 1280


def _fit(image: np.ndarray, width: int = DISPLAY_WIDTH) -> np.ndarray:
    if image.shape[1] <= width:
        return image
    return cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])),
                      interpolation=cv2.INTER_AREA)


def _heat(values: np.ndarray, vmax: float, base_bgr: np.ndarray) -> np.ndarray:
    """Color a response map over a dimmed grayscale copy of the frame."""
    gray = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2GRAY)
    dim = cv2.cvtColor((gray * 0.45).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    norm = np.clip(values.astype(np.float32) / vmax, 0, 1)
    colored = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    alpha = np.clip(norm * 1.6, 0, 1)[..., None]
    return (dim * (1 - alpha) + colored * alpha).astype(np.uint8)


def _outcome(det: Detection, final: list[Detection], accept: float, review: float) -> tuple[str, str]:
    if det.label not in config.CLASSES:
        return "dropped", "not a class MEDIC reports"
    if det.confidence < review:
        return "dropped", f"confidence below {review:.2f}"
    kept = next((f for f in final if f.label == det.label and f.bbox == det.bbox), None)
    if kept is None:
        return "dropped", "overlaps a stronger box for the same defect"
    if kept.status == "review":
        return "review", f"confidence between {review:.2f} and {accept:.2f}"
    return "reported", f"confidence at least {accept:.2f}"


@dataclass
class FrameExplanation:
    image: np.ndarray
    detector_info: dict
    quality: dict
    analysis: dict | None             # baseline intermediate maps, None for YOLO
    decisions: list[dict]
    defects: list[dict]
    footprint: list[list[float]] | None
    aircraft: list[float] | None
    thresholds: dict = field(default_factory=dict)
    _cache: dict = field(default_factory=dict)

    STAGES = ("edges", "surface", "potholes", "cracks", "decisions", "model_input")

    def render(self, name: str) -> np.ndarray:
        if name in self._cache:
            return self._cache[name]
        img = self.image
        a = self.analysis
        if name == "edges":
            g = cv2.cvtColor(_fit(img), cv2.COLOR_BGR2GRAY).astype(np.float32)
            energy = np.abs(cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3))
            top = max(float(np.percentile(energy, 99)), 1.0)
            out = cv2.cvtColor(np.clip(energy / top * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        elif name == "model_input":
            out = letterbox(img).image
        elif name == "decisions":
            out = self._decisions_image()
        elif a is None:
            raise KeyError(name)
        else:
            small = img if a["scale"] == 1.0 else cv2.resize(
                img, a["pavement"].shape[::-1], interpolation=cv2.INTER_AREA)
            if name == "surface":
                out = small.astype(np.float32)
                off = ~a["pavement"]
                out[off] = out[off] * 0.25 + np.array([40, 40, 40], np.float32)
                paint = a["paint"]
                out[paint] = out[paint] * 0.4 + np.array([30, 200, 242], np.float32) * 0.6
                out = out.astype(np.uint8)
            elif name == "potholes":
                out = _heat(np.clip(a["darkness"], 0, None) * a["pavement"], 80, small)
                contours, _ = cv2.findContours(a["pothole_candidates"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(out, contours, -1, (255, 255, 255), 1)
                kept, _ = cv2.findContours(a["pothole_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(out, kept, -1, (48, 194, 242), 3)
            elif name == "cracks":
                out = _heat(a["blackhat"] * a["pavement"], 60, small)
                cand = a["crack_candidates"].astype(bool)
                kept = self.crack_traces()
                out[cand & ~kept] = (150, 120, 90)     # looked at, then thrown out
                out[kept] = (255, 255, 120)            # became a crack
            else:
                raise KeyError(name)
        out = _fit(out)
        self._cache[name] = out
        return out

    def crack_traces(self) -> np.ndarray:
        """Candidate crack pixels that ended up inside a reported crack box."""
        a = self.analysis
        cand = a["crack_candidates"].astype(bool)
        boxes = np.zeros_like(cand)
        s = a["scale"]
        for d in self.decisions:
            if d["label"] == "crack" and d["outcome"] != "dropped":
                x1, y1, x2, y2 = (int(round(v * s)) for v in d["bbox"])
                boxes[max(0, y1):y2 + 1, max(0, x1):x2 + 1] = True
        return cand & boxes

    def _decisions_image(self) -> np.ndarray:
        out = self.image.copy()
        thick = max(2, round(out.shape[1] / 700))
        for d in self.decisions:
            if d["outcome"] == "dropped":
                x1, y1, x2, y2 = (int(v) for v in d["bbox"])
                cv2.rectangle(out, (x1, y1), (x2, y2), (150, 150, 150), max(1, thick - 1))
        shown = [dict(d, status="review" if d["outcome"] == "review" else "accepted")
                 for d in self.decisions if d["outcome"] != "dropped"]
        return draw_detections(out, shown)

    def crop(self, n: int) -> np.ndarray:
        d = self.defects[n]
        h, w = self.image.shape[:2]
        x1, y1, x2, y2 = d["bbox"]
        pad = max(40.0, 0.35 * max(x2 - x1, y2 - y1))
        img = self.image.copy()
        color = COLORS.get(d["category"], REVIEW_COLOR)
        cv2.rectangle(img, (int(x1) - 3, int(y1) - 3), (int(x2) + 3, int(y2) + 3), color, 2)
        out = img[int(max(0, y1 - pad)):int(min(h, y2 + pad)), int(max(0, x1 - pad)):int(min(w, x2 + pad))]
        scale = 360 / max(out.shape[:2])
        return cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else out


def explain_frame(image: np.ndarray, detector, fix: Fix,
                  hfov_deg: float = config.CAMERA_HFOV_DEG) -> FrameExplanation:
    h, w = image.shape[:2]
    quality = assess_quality(image).to_dict()
    quality["thresholds"] = {"min_sharpness": config.MIN_SHARPNESS, "min_brightness": config.MIN_BRIGHTNESS,
                             "max_brightness": config.MAX_BRIGHTNESS}

    # the DetectorManager wraps the real backend
    backend = getattr(detector, "current", detector)
    analysis = backend.analyze(image) if hasattr(backend, "analyze") else None
    cut = backend.thresholds()
    if analysis is not None:
        raw = analysis["raw"]
    elif hasattr(backend, "candidates"):
        # look a little below the review cut-off so the walkthrough can show
        # what the model saw but did not keep
        raw = backend.candidates(image, floor=min(cut["review"], 0.15))
    else:
        raw = backend.detect(image)

    final = apply_confidence_policy([Detection(d.label, d.confidence, d.bbox, d.status, d.length_px,
                                               d.width_px, d.area_px) for d in raw], w, h,
                                    cut["accept"], cut["review"])
    decisions = []
    for d in sorted(raw, key=lambda d: -d.confidence):
        outcome, reason = _outcome(d, final, cut["accept"], cut["review"])
        decisions.append({"label": d.label, "confidence": round(d.confidence, 3),
                          "bbox": [round(v, 1) for v in d.bbox], "outcome": outcome, "reason": reason})

    camera = CameraModel(w, h, hfov_deg)
    s = fix.sample
    altitude = s.alt_m if s is not None else None
    tilt = (s.tilt_deg or 0.0) if s is not None else 0.0
    defects = []
    for d in final:
        m = measure(d, camera, altitude, tilt)
        sev = estimate_severity(d.label, m)
        loc = locate_defect(d.center, camera, fix)
        scale = camera.local_scale(*d.center, altitude, tilt) if altitude else None
        offset = camera.ground_offset(*d.center, altitude, tilt) if altitude else None
        entry = {
            "category": d.label, "confidence": round(d.confidence, 3), "status": d.status,
            "bbox": [round(v, 1) for v in d.bbox],
            "pixels": {"length": d.length_px, "width": d.width_px, "area": d.area_px},
            "m_per_px": None if scale is None else math.sqrt(scale[0] * scale[1]),
            "measurement": m.to_dict(),
            "severity": sev.to_dict(),
            "rule": ("largest dimension: under {0} m low, under {1} m moderate, otherwise high"
                     .format(*config.POTHOLE_SEVERITY_M) if d.label == "pothole" else
                     "visible length: under {0} m low, under {1} m moderate, otherwise high"
                     .format(*config.CRACK_SEVERITY_M)),
            "location": loc.to_dict(),
            "offset": None,
        }
        if offset is not None and s is not None:
            forward, right = offset
            hd = math.radians(s.heading_deg)
            entry["offset"] = {"forward_m": forward, "right_m": right,
                               "north_m": forward * math.cos(hd) - right * math.sin(hd),
                               "east_m": forward * math.sin(hd) + right * math.cos(hd)}
        defects.append(entry)

    footprint = aircraft = None
    if s is not None and s.has_position():
        aircraft = [s.lat, s.lon]
        if altitude:
            corners = []
            hd = math.radians(s.heading_deg)
            for px, py in ((0, 0), (w, 0), (w, h), (0, h)):
                off = camera.ground_offset(px, py, altitude, tilt)
                if off is None:
                    corners = []
                    break
                f, r = off
                corners.append(list(offset_position(s.lat, s.lon, f * math.cos(hd) - r * math.sin(hd),
                                                    f * math.sin(hd) + r * math.cos(hd))))
            footprint = corners or None

    info = backend.info() if hasattr(backend, "info") else {"name": "unknown"}
    return FrameExplanation(image, info, quality, analysis, decisions, defects, footprint, aircraft, cut)


def sample_from_row(row: dict) -> TelemetrySample | None:
    """Rebuild the telemetry a stored frame arrived with."""
    if row.get("latitude") is None and row.get("altitude_m") is None:
        return None
    return TelemetrySample(timestamp=row.get("captured_at") or 0.0, lat=row.get("latitude"),
                           lon=row.get("longitude"), alt_m=row.get("altitude_m"),
                           heading_deg=row.get("heading_deg") or 0.0, tilt_deg=row.get("tilt_deg"),
                           fix=row.get("latitude") is not None)
