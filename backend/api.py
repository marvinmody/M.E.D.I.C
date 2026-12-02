"""JSON API for inspections and hazards (Tables XXXVII and XXXVIII)."""

from __future__ import annotations

import hmac
import logging
import math
import time
import uuid
from functools import wraps

from pathlib import Path

import cv2
import numpy as np
from flask import Blueprint, Response, current_app, jsonify, render_template, request, send_file

from backend.database import connect, row_to_dict
from backend.ingest import IngestError, ingest_frame
from medic import __version__
from medic.quality import InvalidImage
from medic.reports import hazards_geojson, hazards_kml, priority_order, summarize

api = Blueprint("api", __name__)
log = logging.getLogger("medic.api")

CATEGORIES = ("pothole", "crack", "other")
SEVERITIES = ("low", "moderate", "high", "uncertain")
SEVERITY_ALIASES = {"medium": "moderate"}
INSPECTION_STATUSES = ("pending", "in_progress", "complete")
DEMO_NOTE = "Demo mission"  # how the notes of a simulated flight start
REVIEW_STATUSES = ("unreviewed", "needs_review", "confirmed", "dismissed")
CROP_COLORS = {"high": (38, 45, 198), "moderate": (26, 112, 226), "low": (85, 127, 63),
               "uncertain": (150, 144, 139)}  # BGR, same as the dashboard


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


def db():
    return connect(current_app.config["DATABASE"])


def json_body() -> dict:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ApiError("request body must be a JSON object")
    return data


def require_key(view):
    """Write endpoints need X-API-Key when MEDIC_API_KEY is set (MM-14)."""
    @wraps(view)
    def wrapper(*args, **kwargs):
        expected = current_app.config.get("API_KEY")
        if expected:
            given = request.headers.get("X-API-Key", "")
            if not hmac.compare_digest(given.encode(), expected.encode()):
                log.warning("rejected %s %s: missing or wrong API key", request.method, request.path)
                return jsonify({"error": "valid X-API-Key header required"}), 401
        return view(*args, **kwargs)
    return wrapper


def optional_coordinate(data: dict, key: str, limit: float):
    value = data.get(key)
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ApiError(f"{key} must be a number")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ApiError(f"{key} must be a number")
    if not math.isfinite(value) or not -limit <= value <= limit:
        raise ApiError(f"{key} must be between -{limit:g} and {limit:g}")
    return value


def normalize_severity(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ApiError("severity must be a nonempty string")
    value = SEVERITY_ALIASES.get(value.strip().lower(), value.strip().lower())
    if value not in SEVERITIES:
        raise ApiError(f"severity must be one of {', '.join(SEVERITIES)}")
    return value


def with_kind(inspection: dict) -> dict:
    """Say whether an inspection is a simulated flight ("demo") or real photos ("photos")."""
    inspection["kind"] = "demo" if (inspection.get("notes") or "").startswith(DEMO_NOTE) else "photos"
    return inspection


def get_inspection(conn, inspection_id: int) -> dict:
    row = conn.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
    if row is None:
        raise ApiError("inspection not found", 404)
    return with_kind(dict(row))


def inspection_summary(conn, inspection_id: int) -> dict:
    hazards = conn.execute(
        "SELECT category, severity, review_status FROM hazards "
        "WHERE inspection_id = ? AND review_status != 'dismissed'", (inspection_id,)).fetchall()
    images = conn.execute(
        "SELECT COUNT(*) AS n, COALESCE(SUM(skipped_reason IS NOT NULL), 0) AS skipped, "
        "COALESCE(SUM(location_quality != 'good'), 0) AS uncertain_location "
        "FROM images WHERE inspection_id = ?", (inspection_id,)).fetchone()
    by_category = {c: 0 for c in CATEGORIES}
    by_severity = {s: 0 for s in SEVERITIES}
    for h in hazards:
        by_category[h["category"]] = by_category.get(h["category"], 0) + 1
        by_severity[h["severity"]] = by_severity.get(h["severity"], 0) + 1
    return {
        "hazards": len(hazards),
        "by_category": by_category,
        "by_severity": by_severity,
        "needs_review": sum(h["review_status"] == "needs_review" for h in hazards),
        "images": images["n"],
        "images_skipped": images["skipped"],
        "images_uncertain_location": images["uncertain_location"],
    }


def detections_for(conn, where: str, value: int) -> list[dict]:
    """Stored sightings for one image or one hazard, oldest first."""
    rows = conn.execute(
        f"""SELECT d.id, d.uuid, d.image_id, d.hazard_id, d.category, d.confidence,
                   d.detection_status, d.bbox, d.length_m, d.width_m, d.area_m2, d.severity,
                   d.latitude, d.longitude, d.created_at, h.review_status
            FROM detections d LEFT JOIN hazards h ON h.id = d.hazard_id
            WHERE d.{where} = ? ORDER BY d.id""", (value,)).fetchall()
    return [row_to_dict(r) for r in rows]


# ---------------------------------------------------------------- health


@api.get("/health")
def health():
    manager = current_app.extensions["medic_pipeline"].detector
    demo = current_app.extensions.get("medic_demo_pipeline")
    return jsonify({
        "status": "ok",
        "project": "MEDIC",
        "version": __version__,
        "detector": manager.info(),
        "demo_detector": demo.detector_info() if demo is not None else manager.info(),
        "auth_required": bool(current_app.config.get("API_KEY")),
    })


@api.get("/stats")
def database_stats():
    """What the database holds, and how much of it a person has checked.
    Confirmed sightings are the ones that can be used as training labels."""
    with db() as conn:
        one = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
        images = conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(skipped_reason IS NOT NULL), 0) AS set_aside, "
            "COALESCE(SUM(latitude IS NOT NULL), 0) AS with_gps, "
            "COALESCE(SUM(altitude_m IS NOT NULL), 0) AS with_altitude FROM images").fetchone()
        review = {r["review_status"]: r["n"] for r in conn.execute(
            "SELECT review_status, COUNT(*) AS n FROM hazards GROUP BY review_status")}
        category = {r["category"]: r["n"] for r in conn.execute(
            "SELECT category, COUNT(*) AS n FROM hazards WHERE review_status != 'dismissed' "
            "GROUP BY category")}
        labels = {r["category"]: r["n"] for r in conn.execute(
            "SELECT d.category, COUNT(*) AS n FROM detections d JOIN hazards h ON h.id = d.hazard_id "
            "WHERE h.review_status = 'confirmed' GROUP BY d.category")}
        stats = {
            "inspections": one("SELECT COUNT(*) FROM inspections"),
            "images": {"total": images["n"], "set_aside": images["set_aside"],
                       "with_gps": images["with_gps"], "with_altitude": images["with_altitude"]},
            "detections": one("SELECT COUNT(*) FROM detections"),
            "hazards": {
                "total": sum(review.values()),
                "by_review_status": {s: review.get(s, 0) for s in REVIEW_STATUSES},
                "by_category": category,
            },
            "training_labels": {"confirmed_sightings": sum(labels.values()), "by_category": labels},
            "sync": {r["sync_status"]: r["n"] for r in conn.execute(
                "SELECT sync_status, COUNT(*) AS n FROM hazards GROUP BY sync_status")},
        }
    return jsonify(stats)


# ----------------------------------------------------------- inspections


@api.get("/inspections")
def list_inspections():
    with db() as conn:
        rows = conn.execute("""
            SELECT i.*,
                   (SELECT COUNT(*) FROM hazards h
                     WHERE h.inspection_id = i.id AND h.review_status != 'dismissed') AS hazard_count,
                   (SELECT COUNT(*) FROM hazards h
                     WHERE h.inspection_id = i.id AND h.review_status != 'dismissed'
                       AND h.severity = 'high') AS high_count,
                   (SELECT COUNT(*) FROM images m WHERE m.inspection_id = i.id) AS image_count
            FROM inspections i ORDER BY i.id DESC
        """).fetchall()
    return jsonify([with_kind(dict(r)) for r in rows])


@api.post("/inspections")
@require_key
def create_inspection():
    data = request.get_json(silent=True) or {}
    location = data.get("location") if isinstance(data, dict) else None
    if not isinstance(location, str) or not location.strip():
        return jsonify({"error": "location is required"}), 400
    location = location.strip()
    if len(location) > 200:
        raise ApiError("location must be at most 200 characters")
    notes = data.get("notes") or ""
    if not isinstance(notes, str):
        raise ApiError("notes must be a string")

    record_uuid = str(uuid.uuid4())
    with db() as conn:
        cur = conn.execute("INSERT INTO inspections (location, notes, uuid) VALUES (?, ?, ?)",
                           (location, notes.strip(), record_uuid))
        inspection_id = cur.lastrowid
    log.info("created inspection %d (%s)", inspection_id, location)
    return jsonify({"id": inspection_id, "uuid": record_uuid, "location": location,
                    "status": "pending", "kind": "photos"}), 201


@api.get("/inspections/<int:inspection_id>")
def inspection_detail(inspection_id: int):
    with db() as conn:
        inspection = get_inspection(conn, inspection_id)
        inspection["summary"] = inspection_summary(conn, inspection_id)
    return jsonify(inspection)


@api.patch("/inspections/<int:inspection_id>")
@require_key
def update_inspection(inspection_id: int):
    data = json_body()
    status = data.get("status")
    if status is not None and status not in INSPECTION_STATUSES:
        raise ApiError(f"status must be one of {', '.join(INSPECTION_STATUSES)}")
    notes = data.get("notes")
    if notes is not None and not isinstance(notes, str):
        raise ApiError("notes must be a string")
    with db() as conn:
        current = get_inspection(conn, inspection_id)
        conn.execute("UPDATE inspections SET status = ?, notes = ?, updated_at = CURRENT_TIMESTAMP "
                     "WHERE id = ?", (status or current["status"],
                                      current["notes"] if notes is None else notes, inspection_id))
        inspection = get_inspection(conn, inspection_id)
    return jsonify(inspection)


@api.get("/inspections/<int:inspection_id>/hazards")
def inspection_hazards(inspection_id: int):
    with db() as conn:
        get_inspection(conn, inspection_id)
        rows = conn.execute("SELECT * FROM hazards WHERE inspection_id = ? ORDER BY id",
                            (inspection_id,)).fetchall()
    return jsonify([row_to_dict(r) for r in rows])


# --------------------------------------------------------------- hazards


@api.get("/hazards")
def list_hazards():
    filters, params = [], []
    for key in ("inspection_id", "category", "severity", "review_status"):
        value = request.args.get(key)
        if value:
            filters.append(f"{key} = ?")
            params.append(value)
    where = f"WHERE {' AND '.join(filters)}" if filters else ""
    with db() as conn:
        rows = conn.execute(f"SELECT * FROM hazards {where} ORDER BY id DESC", params).fetchall()
    return jsonify([row_to_dict(r) for r in rows])


@api.post("/hazards")
@require_key
def create_hazard():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ApiError("request body must be a JSON object")

    required = ("inspection_id", "category", "severity")
    if any(data.get(f) is None or data.get(f) == "" for f in required):
        return jsonify({"error": "inspection_id, category, and severity are required"}), 400
    try:
        if isinstance(data["inspection_id"], bool):
            raise TypeError
        inspection_id = int(data["inspection_id"])
    except (ValueError, TypeError):
        return jsonify({"error": "inspection_id must be an integer"}), 400

    category = data["category"]
    if not isinstance(category, str) or category.strip().lower() not in CATEGORIES:
        raise ApiError(f"category must be one of {', '.join(CATEGORIES)}")
    category = category.strip().lower()
    severity = normalize_severity(data["severity"])
    latitude = optional_coordinate(data, "latitude", 90)
    longitude = optional_coordinate(data, "longitude", 180)
    if (latitude is None) != (longitude is None):
        raise ApiError("latitude and longitude must be given together")
    description = data.get("description") or ""
    if not isinstance(description, str):
        raise ApiError("description must be a string")
    record_uuid = data.get("uuid") or str(uuid.uuid4())
    if not isinstance(record_uuid, str):
        raise ApiError("uuid must be a string")

    with db() as conn:
        get_inspection(conn, inspection_id)
        if conn.execute("SELECT 1 FROM hazards WHERE uuid = ?", (record_uuid,)).fetchone():
            raise ApiError("a hazard with this uuid already exists", 409)
        cur = conn.execute(
            """INSERT INTO hazards (inspection_id, category, severity, description, latitude,
                                    longitude, uuid, source, review_status, classified_at, stored_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'manual', 'confirmed', ?, ?)""",
            (inspection_id, category, severity, description.strip(), latitude, longitude, record_uuid,
             time.time(), time.time()))
        hazard_id = cur.lastrowid
    return jsonify({"id": hazard_id, "uuid": record_uuid, "inspection_id": inspection_id}), 201


@api.get("/hazards/<int:hazard_id>")
def hazard_detail(hazard_id: int):
    with db() as conn:
        row = conn.execute("SELECT * FROM hazards WHERE id = ?", (hazard_id,)).fetchone()
        sightings = detections_for(conn, "hazard_id", hazard_id) if row is not None else []
    if row is None:
        raise ApiError("hazard not found", 404)
    return jsonify({**row_to_dict(row), "sightings": sightings})


@api.patch("/hazards/<int:hazard_id>")
@require_key
def update_hazard(hazard_id: int):
    """Operator review: confirm, dismiss or regrade a hazard."""
    data = json_body()
    updates, params = [], []
    if "review_status" in data:
        if data["review_status"] not in REVIEW_STATUSES:
            raise ApiError(f"review_status must be one of {', '.join(REVIEW_STATUSES)}")
        updates.append("review_status = ?")
        params.append(data["review_status"])
    if "severity" in data:
        updates.append("severity = ?")
        params.append(normalize_severity(data["severity"]))
        updates.append("severity_reason = ?")
        params.append("set by operator")
    if "description" in data:
        if not isinstance(data["description"], str):
            raise ApiError("description must be a string")
        updates.append("description = ?")
        params.append(data["description"].strip())
    if not updates:
        raise ApiError("nothing to update (review_status, severity or description)")

    with db() as conn:
        if conn.execute("SELECT 1 FROM hazards WHERE id = ?", (hazard_id,)).fetchone() is None:
            raise ApiError("hazard not found", 404)
        # a changed record has to be sent to the remote database again
        conn.execute(f"UPDATE hazards SET {', '.join(updates)}, sync_status = 'pending' WHERE id = ?",
                     params + [hazard_id])
        row = conn.execute("SELECT * FROM hazards WHERE id = ?", (hazard_id,)).fetchone()
    return jsonify(row_to_dict(row))


# ---------------------------------------------------------------- images


@api.post("/inspections/<int:inspection_id>/images")
@require_key
def upload_image(inspection_id: int):
    """Multipart upload: an `image` file plus optional telemetry form fields
    (captured_at, latitude, longitude, altitude_m, heading_deg, tilt_deg,
    gps_fix, telemetry_timestamp, force) and an optional frame_uuid. Sending
    the same frame_uuid again returns the stored result with 200 instead of
    processing the frame a second time."""
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        raise ApiError("an image file is required (form field 'image')")
    data = upload.read()
    try:
        result = ingest_frame(current_app.config, current_app.extensions["medic_pipeline"],
                              inspection_id, data, upload.filename, request.form.to_dict())
    except InvalidImage as exc:
        log.warning("rejected upload %r for inspection %d: %s", upload.filename, inspection_id, exc)
        raise ApiError(str(exc))
    except IngestError as exc:
        raise ApiError(exc.message, exc.status)
    return jsonify(result), (200 if result["duplicate"] else 201)


@api.get("/inspections/<int:inspection_id>/images")
def inspection_images(inspection_id: int):
    """The inspection's photos, oldest first. Each one carries the boxes found
    in it, so a page can outline them without asking again for every photo."""
    with db() as conn:
        get_inspection(conn, inspection_id)
        rows = conn.execute("SELECT * FROM images WHERE inspection_id = ? ORDER BY id",
                            (inspection_id,)).fetchall()
        found = conn.execute(
            """SELECT d.id, d.image_id, d.hazard_id, d.category, d.confidence,
                      d.detection_status, d.bbox, h.review_status
               FROM detections d JOIN images m ON m.id = d.image_id
               LEFT JOIN hazards h ON h.id = d.hazard_id
               WHERE m.inspection_id = ? ORDER BY d.id""", (inspection_id,)).fetchall()
    boxes: dict[int, list[dict]] = {}
    for d in found:
        boxes.setdefault(d["image_id"], []).append(row_to_dict(d))
    images = [row_to_dict(r) for r in rows]
    for image in images:
        image["detections"] = boxes.get(image["id"], [])
    return jsonify(images)


def _image_row(image_id: int) -> dict:
    with db() as conn:
        row = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
    if row is None:
        raise ApiError("image not found", 404)
    return row_to_dict(row)


def _image_path(row: dict, variant: str) -> Path:
    name = row["annotated_name"] if variant == "annotated" else row["stored_name"]
    # names are generated by the server (uuid based), never taken from the client
    path = Path(current_app.config["UPLOAD_DIR"]) / str(row["inspection_id"]) / Path(name).name
    if not path.is_file():
        raise ApiError("image file is missing on the server", 404)
    return path


@api.get("/images/<int:image_id>")
def image_detail(image_id: int):
    row = _image_row(image_id)
    with db() as conn:
        row["detections"] = detections_for(conn, "image_id", image_id)
    return jsonify(row)


@api.get("/images/<int:image_id>/file")
def image_file(image_id: int):
    """The stored frame. ?width=N returns a downscaled JPEG for thumbnails."""
    variant = request.args.get("variant", "annotated")
    if variant not in ("annotated", "original"):
        raise ApiError("variant must be annotated or original")
    path = _image_path(_image_row(image_id), variant)
    width = request.args.get("width", type=int)
    if not width:
        return send_file(path)
    if not 32 <= width <= 1920:
        raise ApiError("width must be between 32 and 1920")
    image = cv2.imread(str(path))
    if image is None:
        raise ApiError("image file could not be read", 404)
    if image.shape[1] > width:
        image = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])),
                           interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return Response(np.asarray(buf).tobytes(), mimetype="image/jpeg",
                    headers={"Cache-Control": "max-age=3600"})


@api.get("/hazards/<int:hazard_id>/crop.jpg")
def hazard_crop(hazard_id: int):
    """Close-up of a detected hazard, used by the dashboard and the report."""
    with db() as conn:
        hazard = conn.execute("SELECT * FROM hazards WHERE id = ?", (hazard_id,)).fetchone()
    if hazard is None:
        raise ApiError("hazard not found", 404)
    hazard = row_to_dict(hazard)
    if not hazard.get("image_id") or not hazard.get("bbox"):
        raise ApiError("hazard has no image", 404)
    image = cv2.imread(str(_image_path(_image_row(hazard["image_id"]), "original")))
    if image is None:
        raise ApiError("image file could not be read", 404)
    h, w = image.shape[:2]
    x1, y1, x2, y2 = hazard["bbox"]
    # crop the original and draw a thin outline, the annotated frame's labels
    # would be huge at this zoom
    color = CROP_COLORS.get(hazard["severity"], CROP_COLORS["uncertain"])
    cv2.rectangle(image, (int(x1) - 3, int(y1) - 3), (int(x2) + 3, int(y2) + 3), color, 2)
    pad = max(40.0, 0.35 * max(x2 - x1, y2 - y1))
    crop = image[int(max(0, y1 - pad)):int(min(h, y2 + pad)), int(max(0, x1 - pad)):int(min(w, x2 + pad))]
    scale = 360 / max(crop.shape[:2])
    if scale < 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(np.asarray(buf).tobytes(), mimetype="image/jpeg")


# --------------------------------------------------------------- reports


def _report_data(inspection_id: int):
    with db() as conn:
        inspection = get_inspection(conn, inspection_id)
        # first_image_id is the photo a hazard was first seen in. image_id is its
        # best view, which can be a later photo.
        hazards = [row_to_dict(r) for r in conn.execute(
            "SELECT h.*, (SELECT MIN(d.image_id) FROM detections d WHERE d.hazard_id = h.id) AS first_image_id "
            "FROM hazards h WHERE h.inspection_id = ? ORDER BY h.id", (inspection_id,))]
        images = [row_to_dict(r) for r in conn.execute(
            "SELECT * FROM images WHERE inspection_id = ? ORDER BY id", (inspection_id,))]
    return inspection, hazards, images


@api.get("/inspections/<int:inspection_id>/report")
def inspection_report(inspection_id: int):
    """Maintenance report, HTML by default or ?format=json."""
    inspection, hazards, images = _report_data(inspection_id)
    summary = summarize(inspection, hazards, images)
    if request.args.get("format") == "json":
        by_id = {h["id"]: h for h in hazards}
        return jsonify({"summary": summary, "hazards": [by_id[i] for i in summary["priority"]]})
    return render_template("report.html", inspection=inspection, summary=summary,
                           hazards=priority_order(hazards))


@api.get("/inspections/<int:inspection_id>/export.geojson")
def export_geojson(inspection_id: int):
    inspection, hazards, _ = _report_data(inspection_id)
    resp = jsonify(hazards_geojson(inspection, hazards))
    resp.mimetype = "application/geo+json"
    resp.headers["Content-Disposition"] = f'attachment; filename="medic_inspection_{inspection_id}.geojson"'
    return resp


@api.get("/inspections/<int:inspection_id>/export.kml")
def export_kml(inspection_id: int):
    inspection, hazards, _ = _report_data(inspection_id)
    return Response(hazards_kml(inspection, hazards), mimetype="application/vnd.google-earth.kml+xml",
                    headers={"Content-Disposition": f'attachment; filename="medic_inspection_{inspection_id}.kml"'})
