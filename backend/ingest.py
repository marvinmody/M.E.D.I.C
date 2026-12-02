"""Store an uploaded frame: run the pipeline, save the files, write records.

The order matters for MM-09. The inspection is checked first, then the
frame is processed, then files are written, and only then is one database
transaction opened. If the transaction fails the files are removed again,
so a failed upload never looks like a successful one.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
import uuid
from datetime import datetime
from pathlib import Path

import cv2

from backend.database import connect, row_to_dict
from medic.geo import TelemetrySample, find_match
from medic.pipeline import FrameResult, InspectionPipeline
from medic.quality import decode_image

log = logging.getLogger("medic.ingest")


class IngestError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


def _float(fields: dict, key: str):
    value = fields.get(key)
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise IngestError(f"{key} must be a number")


def _bool(fields: dict, key: str, default: bool) -> bool:
    value = fields.get(key)
    if value in (None, ""):
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def parse_time(value) -> float | None:
    """Unix seconds or an ISO 8601 string."""
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        raise IngestError("captured_at must be unix seconds or an ISO 8601 time")


def telemetry_from_fields(fields: dict, captured_at: float | None) -> TelemetrySample | None:
    lat, lon = _float(fields, "latitude"), _float(fields, "longitude")
    alt = _float(fields, "altitude_m")
    if lat is None and lon is None and alt is None:
        return None
    if (lat is None) != (lon is None):
        raise IngestError("latitude and longitude must be given together")
    stamp = parse_time(fields.get("telemetry_timestamp"))
    if stamp is None:
        stamp = captured_at if captured_at is not None else time.time()
    return TelemetrySample(
        timestamp=stamp, lat=lat, lon=lon, alt_m=alt,
        heading_deg=_float(fields, "heading_deg") or 0.0,
        tilt_deg=_float(fields, "tilt_deg"),
        fix=_bool(fields, "gps_fix", True),
    )


def _store_detection(conn, image_id: int, hazard_id: int, d: dict) -> None:
    m = d["measurement"]
    conn.execute(
        """INSERT INTO detections (uuid, image_id, hazard_id, category, confidence, detection_status,
               bbox, length_m, width_m, area_m2, severity, latitude, longitude)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (str(uuid.uuid4()), image_id, hazard_id, d["category"], d["confidence"], d["detection_status"],
         json.dumps(d["bbox"]), m["length_m"], m["width_m"], m["area_m2"], d["severity"],
         d["latitude"], d["longitude"]))


def _store_hazards(conn, inspection_id: int, image_id: int, result: FrameResult, model: str,
                   sha256: str, classified_at: float):
    """Insert new hazards or merge repeat sightings into existing ones (SG-11).
    Every sighting is also kept as its own row in detections."""
    out = []
    now = datetime.now().isoformat(timespec="seconds")
    stored_at = time.time()
    for rec in result.defects:
        d = rec.to_dict()
        m = d["measurement"]
        candidate = {"category": d["category"], "latitude": d["latitude"],
                     "longitude": d["longitude"], "length_m": m["length_m"]}
        existing = [dict(r) for r in conn.execute(
            "SELECT * FROM hazards WHERE inspection_id = ? AND category = ? AND latitude IS NOT NULL "
            "AND review_status != 'dismissed'", (inspection_id, d["category"]))]
        match = find_match(candidate, existing)

        if match is not None:
            if d["confidence"] > (match["confidence"] or 0):
                # keep the clearest view of the defect
                conn.execute(
                    """UPDATE hazards SET image_id = ?, image_uuid = ?, image_sha256 = ?, bbox = ?,
                       confidence = ?, severity = ?, severity_reason = ?, length_m = ?, width_m = ?,
                       area_m2 = ? WHERE id = ?""",
                    (image_id, result.frame_uuid, sha256, json.dumps(d["bbox"]), d["confidence"],
                     d["severity"], d["severity_reason"], m["length_m"], m["width_m"], m["area_m2"],
                     match["id"]))
            # the record changed, so it goes out again and its latency clock restarts
            conn.execute("UPDATE hazards SET observations = observations + 1, last_seen_at = ?, "
                         "classified_at = ?, stored_at = ?, sync_status = 'pending' WHERE id = ?",
                         (now, classified_at, stored_at, match["id"]))
            _store_detection(conn, image_id, match["id"], d)
            # the record keeps the hazard's own uuid, not the one made for this sighting
            out.append({**d, "id": match["id"], "uuid": match["uuid"], "merged": True})
            continue

        conn.execute(
            """INSERT INTO hazards (uuid, inspection_id, image_id, category, severity, severity_reason,
                   description, latitude, longitude, location_quality, confidence, detection_status,
                   bbox, length_m, width_m, area_m2, observations, review_status, source, model,
                   last_seen_at, image_uuid, image_sha256, classified_at, stored_at)
               VALUES (?, ?, ?, ?, ?, ?, '', ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, 'detector', ?, ?, ?, ?, ?, ?)""",
            (d["uuid"], inspection_id, image_id, d["category"], d["severity"], d["severity_reason"],
             d["latitude"], d["longitude"], d["location_quality"], d["confidence"],
             d["detection_status"], json.dumps(d["bbox"]), m["length_m"], m["width_m"], m["area_m2"],
             "needs_review" if d["needs_review"] else "unreviewed", model, now,
             result.frame_uuid, sha256, classified_at, stored_at))
        hazard_id = conn.execute("SELECT id FROM hazards WHERE uuid = ?", (d["uuid"],)).fetchone()[0]
        _store_detection(conn, image_id, hazard_id, d)
        out.append({"id": hazard_id, "merged": False, **d})
    return out


def _frame_uuid(fields: dict) -> str | None:
    value = fields.get("frame_uuid")
    if value in (None, ""):
        return None
    try:
        return str(uuid.UUID(str(value)))
    except ValueError:
        raise IngestError("frame_uuid must be a UUID")


def _already_stored(db_path, frame_uuid: str) -> dict | None:
    """The stored result for a frame that was uploaded before, or None."""
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM images WHERE uuid = ?", (frame_uuid,)).fetchone()
        if row is None:
            return None
        hazards = conn.execute(
            """SELECT h.id, h.uuid, h.category, h.severity, d.confidence, d.detection_status
               FROM detections d JOIN hazards h ON h.id = d.hazard_id
               WHERE d.image_id = ? ORDER BY d.id""", (row["id"],)).fetchall()
    return {"image": row_to_dict(row), "frame": None, "hazards": [dict(h) for h in hazards],
            "duplicate": True}


def ingest_frame(config: dict, pipeline: InspectionPipeline, inspection_id: int,
                 data: bytes, filename: str, fields: dict) -> dict:
    db_path = config["DATABASE"]
    with connect(db_path) as conn:
        if conn.execute("SELECT 1 FROM inspections WHERE id = ?", (inspection_id,)).fetchone() is None:
            raise IngestError("inspection not found", 404)

    # A drone on a weak link sends a frame again when it gets no answer. If it
    # names its frames, the second copy is recognized and nothing is stored or
    # counted twice.
    frame_uuid = _frame_uuid(fields)
    if frame_uuid:
        stored_before = _already_stored(db_path, frame_uuid)
        if stored_before is not None:
            log.info("inspection %d: frame %s was already stored, ignoring the repeat",
                     inspection_id, frame_uuid[:8])
            return stored_before

    image = decode_image(data, filename)
    captured_at = parse_time(fields.get("captured_at"))
    telemetry = telemetry_from_fields(fields, captured_at)
    result = pipeline.process(image, captured_at, telemetry, force=_bool(fields, "force", False),
                              frame_uuid=frame_uuid)
    classified_at = time.time()
    sha256 = hashlib.sha256(data).hexdigest()

    folder = Path(config["UPLOAD_DIR"]) / str(inspection_id)
    ext = Path(filename).suffix.lower() or ".jpg"
    stored = f"{result.frame_uuid}{ext}"
    annotated = f"{result.frame_uuid}_annotated.jpg"
    written = []
    try:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / stored).write_bytes(data)
        written.append(folder / stored)
        ok, buf = cv2.imencode(".jpg", result.annotated(image), [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise OSError("could not encode annotated image")
        (folder / annotated).write_bytes(buf.tobytes())
        written.append(folder / annotated)
    except OSError as exc:
        for path in written:
            path.unlink(missing_ok=True)
        log.error("could not store frame for inspection %d: %s", inspection_id, exc)
        raise IngestError("could not store the image on the server", 507)

    frame = result.to_dict()
    aircraft = frame["aircraft"] or {}
    detector = result.detector
    model = f"{detector['name']} {detector.get('version', '')}".strip()
    try:
        with connect(db_path) as conn:
            cur = conn.execute(
                """INSERT INTO images (uuid, inspection_id, original_name, stored_name, annotated_name,
                       sha256, width, height, captured_at, latitude, longitude, altitude_m, heading_deg,
                       tilt_deg, location_quality, telemetry_delta_ms, quality_ok, quality_json,
                       skipped_reason, detector, processing_ms, defect_count)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (result.frame_uuid, inspection_id, Path(filename).name[:200], stored, annotated,
                 sha256, result.width, result.height, captured_at,
                 aircraft.get("latitude"), aircraft.get("longitude"), aircraft.get("altitude_m"),
                 aircraft.get("heading_deg"), aircraft.get("tilt_deg"), frame["location_quality"],
                 frame["telemetry_delta_ms"], int(result.quality.ok), json.dumps(frame["quality"]),
                 result.skipped_reason, model, frame["processing_ms"], len(result.defects)))
            image_id = cur.lastrowid
            hazards = _store_hazards(conn, inspection_id, image_id, result, model, sha256, classified_at)
            conn.execute("UPDATE inspections SET status = 'in_progress', updated_at = CURRENT_TIMESTAMP "
                         "WHERE id = ? AND status = 'pending'", (inspection_id,))
            image_row = row_to_dict(conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone())
    except sqlite3.IntegrityError:
        for path in written:
            path.unlink(missing_ok=True)
        # two copies of the same frame arrived at once and the other one won
        stored_before = _already_stored(db_path, frame_uuid) if frame_uuid else None
        if stored_before is None:
            raise
        return stored_before
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        raise

    log.info("inspection %d: frame %s -> %d defect(s)%s", inspection_id, result.frame_uuid[:8],
             len(result.defects), f" (skipped: {result.skipped_reason})" if result.skipped_reason else "")
    return {"image": image_row, "frame": frame, "hazards": hazards, "duplicate": False}
