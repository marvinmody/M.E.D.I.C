"""One frame in, inspection records out (SG-12, SG-13).

    acquisition -> quality gate -> detection -> measurement and severity
                -> GPS association and geolocation -> records

The pipeline does not know about Flask or the database. The backend calls
process() and stores what comes back, the evaluation script calls it
directly, and the Raspberry Pi will eventually call it from the camera loop.

Method names from Table XXIV map to this code as follows:
    captureImage / validation   medic.quality.decode_image, check_array
    preprocessImage             medic.preprocess.letterbox (YOLO path)
    detectDefects               Detector.detect
    classifyDefect              medic.detectors.base.apply_confidence_policy
    estimateSeverity            medic.severity.measure, estimate_severity
    retrieveGPSData             medic.geo.associate, locate_defect
    createInspectionRecord      InspectionPipeline.process (this file)
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

import numpy as np

from medic import config
from medic.annotate import draw_detections
from medic.camera import CameraModel
from medic.detectors import DetectorManager
from medic.detectors.base import Detection
from medic.geo import Fix, GeoEstimate, TelemetryLog, TelemetrySample, associate, locate_defect
from medic.quality import QualityReport, assess_quality, check_array
from medic.severity import Measurement, Severity, estimate_severity, measure


@dataclass
class DefectRecord:
    detection: Detection
    measurement: Measurement
    severity: Severity
    location: GeoEstimate
    uuid: str = field(default_factory=lambda: str(uuid.uuid4()))

    @property
    def needs_review(self) -> bool:
        return (self.detection.status == "review" or self.severity.needs_review
                or self.location.quality != "good")

    def to_dict(self) -> dict:
        d = self.detection
        return {
            "uuid": self.uuid,
            "category": d.label,
            "confidence": round(d.confidence, 3),
            "detection_status": d.status,
            "bbox": [round(v, 1) for v in d.bbox],
            "severity": self.severity.level,
            "severity_reason": self.severity.reason,
            "measurement": self.measurement.to_dict(),
            "latitude": self.location.lat,
            "longitude": self.location.lon,
            "location_quality": self.location.quality,
            "location_note": self.location.reason,
            "needs_review": self.needs_review,
        }


@dataclass
class FrameResult:
    frame_uuid: str
    captured_at: float | None
    width: int
    height: int
    quality: QualityReport
    detector: dict
    processing_ms: float
    fix: Fix
    defects: list[DefectRecord] = field(default_factory=list)
    skipped_reason: str | None = None

    @property
    def aircraft(self) -> dict | None:
        s = self.fix.sample
        if s is None:
            return None
        return {"latitude": s.lat if s.has_position() else None,
                "longitude": s.lon if s.has_position() else None,
                "altitude_m": s.alt_m, "heading_deg": s.heading_deg, "tilt_deg": s.tilt_deg}

    def annotated(self, image: np.ndarray) -> np.ndarray:
        items = []
        for rec in self.defects:
            d = rec.detection.to_dict()
            d["severity"] = rec.severity.level
            items.append(d)
        return draw_detections(image, items)

    def to_dict(self) -> dict:
        return {
            "frame_uuid": self.frame_uuid,
            "captured_at": self.captured_at,
            "width": self.width,
            "height": self.height,
            "quality": self.quality.to_dict(),
            "detector": self.detector,
            "processing_ms": round(self.processing_ms, 1),
            "location_quality": self.fix.quality,
            "telemetry_delta_ms": None if self.fix.delta_ms is None else round(self.fix.delta_ms, 1),
            "aircraft": self.aircraft,
            "skipped_reason": self.skipped_reason,
            "defects": [r.to_dict() for r in self.defects],
        }


class InspectionPipeline:
    def __init__(self, detector=None, hfov_deg: float = config.CAMERA_HFOV_DEG):
        self.detector = detector if detector is not None else DetectorManager()
        self.hfov_deg = hfov_deg

    def detector_info(self) -> dict:
        return self.detector.info()

    def process(self, image: np.ndarray, captured_at: float | None = None,
                telemetry: TelemetryLog | TelemetrySample | None = None,
                force: bool = False, frame_uuid: str | None = None) -> FrameResult:
        """Run one frame through the whole chain.

        Frames that fail the quality gate are returned with no defects and a
        skipped_reason, unless force=True. frame_uuid lets the camera side
        name the frame, so a repeated upload can be recognized.
        """
        image = check_array(image)
        h, w = image.shape[:2]
        quality = assess_quality(image)
        fix = associate(telemetry, captured_at) if telemetry is not None else \
            Fix(None, None, "unavailable", "no telemetry")
        result = FrameResult(frame_uuid or str(uuid.uuid4()), captured_at, w, h, quality,
                             self.detector_info(), 0.0, fix)
        if not quality.ok and not force:
            result.skipped_reason = ", ".join(quality.issues)
            return result

        start = time.perf_counter()
        detections = self.detector.detect(image)
        camera = CameraModel(w, h, self.hfov_deg)
        altitude = fix.sample.alt_m if fix.sample is not None else None
        tilt = (fix.sample.tilt_deg or 0.0) if fix.sample is not None else 0.0
        for det in detections:
            m = measure(det, camera, altitude, tilt)
            result.defects.append(DefectRecord(
                detection=det,
                measurement=m,
                severity=estimate_severity(det.label, m),
                location=locate_defect(det.center, camera, fix),
            ))
        result.processing_ms = (time.perf_counter() - start) * 1000
        return result
