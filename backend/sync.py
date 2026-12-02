"""Synchronization to a remote MEDIC database (MM-10, JA-09 to JA-12).

Both ends run this same backend. The aircraft side keeps every hazard record
and every photo marked 'pending' until the remote side confirms it, so
anything made while offline waits locally and goes out on the next push.
The remote side matches by UUID, which makes retries safe: sending something
twice, or again after a lost acknowledgement, never creates a duplicate.

Hazard records go first because they are small and the 30 s requirement
(SYS-NFR-4) is about them. Photos follow with their detections, and the
remote side checks each file against its SHA-256 before storing it.

    POST /sync/records   receive hazard records (remote side)
    POST /sync/images    receive one photo with its detections (remote side)
    POST /sync/digests   checksums of stored records and photos (remote side)
    POST /sync/push      send everything pending to MEDIC_REMOTE_URL
    POST /sync/verify    compare what is here with what the remote side holds
    GET  /sync/status    pending and synced counts, latency, last push result
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import requests
from flask import Blueprint, current_app, jsonify, request

from backend.api import CATEGORIES, REVIEW_STATUSES, SEVERITIES, ApiError, db, require_key
from backend.database import connect
from medic.annotate import draw_detections
from medic.metrics import describe

sync = Blueprint("sync", __name__)
log = logging.getLogger("medic.sync")

FIELDS = ("category", "severity", "severity_reason", "description", "confidence", "detection_status",
          "bbox", "latitude", "longitude", "location_quality", "length_m", "width_m", "area_m2",
          "observations", "review_status", "model", "image_uuid", "image_sha256", "classified_at",
          "created_at", "last_seen_at")
MUTABLE = ("severity", "severity_reason", "description", "confidence", "detection_status", "bbox",
           "latitude", "longitude", "location_quality", "length_m", "width_m", "area_m2",
           "observations", "review_status", "image_uuid", "image_sha256", "classified_at",
           "last_seen_at")
# what has to be identical on both sides for a record to count as intact
DIGEST_FIELDS = ("uuid", "category", "severity", "confidence", "latitude", "longitude", "length_m",
                 "width_m", "area_m2", "observations", "review_status", "image_uuid", "image_sha256")
IMAGE_FIELDS = ("original_name", "sha256", "width", "height", "captured_at", "latitude", "longitude",
                "altitude_m", "heading_deg", "tilt_deg", "location_quality", "telemetry_delta_ms",
                "quality_ok", "quality_json", "skipped_reason", "detector", "processing_ms",
                "defect_count")
DETECTION_FIELDS = ("uuid", "category", "confidence", "detection_status", "bbox", "length_m",
                    "width_m", "area_m2", "severity", "latitude", "longitude")
LATENCY_LIMIT_S = 30.0  # SYS-NFR-4


def _utc_seconds(text) -> float | None:
    if not text:
        return None
    try:
        return datetime.fromisoformat(str(text).replace(" ", "T")).replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def record_digest(row) -> str:
    """One checksum over the fields that must survive a sync unchanged."""
    return hashlib.sha256(json.dumps([row[k] for k in DIGEST_FIELDS]).encode()).hexdigest()


def _file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


# ------------------------------------------------------------ receiver


def _validate(rec) -> str | None:
    if not isinstance(rec, dict):
        return "record must be an object"
    if not isinstance(rec.get("uuid"), str) or not rec["uuid"].strip():
        return "uuid is required"
    insp = rec.get("inspection")
    if not isinstance(insp, dict) or not insp.get("uuid") or not insp.get("location"):
        return "inspection uuid and location are required"
    if rec.get("category") not in CATEGORIES:
        return "unsupported category"
    if rec.get("severity") not in SEVERITIES:
        return "invalid severity"
    if rec.get("review_status", "unreviewed") not in REVIEW_STATUSES:
        return "invalid review_status"
    for key, limit in (("latitude", 90), ("longitude", 180)):
        v = rec.get(key)
        if v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool) or abs(v) > limit):
            return f"invalid {key}"
    return None


def _inspection_id(conn, insp: dict) -> int:
    """Find the inspection by UUID or create it."""
    row = conn.execute("SELECT id FROM inspections WHERE uuid = ?", (insp["uuid"],)).fetchone()
    if row is None:
        cur = conn.execute(
            "INSERT INTO inspections (uuid, location, inspected_at, status, notes) "
            "VALUES (?, ?, COALESCE(?, CURRENT_TIMESTAMP), ?, ?)",
            (insp["uuid"], insp["location"], insp.get("inspected_at"),
             insp.get("status") or "pending", insp.get("notes") or ""))
        return cur.lastrowid
    if insp.get("status"):
        conn.execute("UPDATE inspections SET status = ? WHERE id = ?", (insp["status"], row["id"]))
    return row["id"]


def _link_photo(conn, hazard_uuid: str) -> None:
    """Point a synced hazard at its photo once both have arrived."""
    conn.execute(
        """UPDATE hazards SET image_id = (SELECT m.id FROM images m WHERE m.uuid = hazards.image_uuid)
           WHERE uuid = ? AND image_uuid IS NOT NULL""", (hazard_uuid,))


def receive_record(conn, rec: dict) -> str:
    inspection_id = _inspection_id(conn, rec["inspection"])
    existing = conn.execute("SELECT * FROM hazards WHERE uuid = ?", (rec["uuid"],)).fetchone()
    if existing is None:
        # leave out missing values so the column defaults apply
        values = {k: rec[k] for k in FIELDS if rec.get(k) is not None}
        values.setdefault("review_status", "unreviewed")
        cols = "".join(f", {k}" for k in values)
        marks = "".join(", ?" for _ in values)
        conn.execute(
            f"INSERT INTO hazards (uuid, inspection_id, source, sync_status, stored_at{cols}) "
            f"VALUES (?, ?, 'sync', 'synced', ?{marks})",
            (rec["uuid"], inspection_id, time.time(), *values.values()))
        _link_photo(conn, rec["uuid"])
        return "created"

    changes = {k: rec[k] for k in MUTABLE if k in rec and rec[k] != existing[k]}
    if not changes:
        return "unchanged"
    sets = ", ".join(f"{k} = ?" for k in changes)
    conn.execute(f"UPDATE hazards SET {sets} WHERE uuid = ?", (*changes.values(), rec["uuid"]))
    _link_photo(conn, rec["uuid"])
    return "updated"


@sync.post("/sync/records")
@require_key
def receive_records():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("records"), list):
        raise ApiError("body must be {\"records\": [...]}")
    if len(data["records"]) > 500:
        raise ApiError("at most 500 records per request")
    results = []
    with db() as conn:
        for rec in data["records"]:
            problem = _validate(rec)
            if problem:
                results.append({"uuid": rec.get("uuid") if isinstance(rec, dict) else None,
                                "status": "rejected", "reason": problem})
                continue
            results.append({"uuid": rec["uuid"], "status": receive_record(conn, rec)})
    counts = {s: sum(r["status"] == s for r in results) for s in ("created", "updated", "unchanged", "rejected")}
    log.info("received %d record(s) from %s: %s", len(results), data.get("source", "unknown"), counts)
    return jsonify({"results": results, **counts})


@sync.post("/sync/images")
@require_key
def receive_image():
    """One photo as multipart: the file in `image`, its row and detections as
    JSON in `meta`. The file is only stored if it matches the checksum that
    came with it."""
    upload = request.files.get("image")
    try:
        meta = json.loads(request.form.get("meta") or "")
    except ValueError:
        meta = None
    if upload is None or not isinstance(meta, dict):
        raise ApiError("an image file and a meta JSON object are required")
    insp = meta.get("inspection")
    if not isinstance(meta.get("uuid"), str) or not isinstance(insp, dict) or not insp.get("uuid") \
            or not insp.get("location"):
        raise ApiError("image uuid and inspection uuid and location are required")
    data = upload.read()
    if hashlib.sha256(data).hexdigest() != meta.get("sha256"):
        log.warning("rejected photo %s: checksum does not match", meta["uuid"][:8])
        raise ApiError("the file does not match its checksum, send it again", 422)

    with db() as conn:
        if conn.execute("SELECT 1 FROM images WHERE uuid = ?", (meta["uuid"],)).fetchone():
            return jsonify({"uuid": meta["uuid"], "status": "unchanged"})
        inspection_id = _inspection_id(conn, insp)

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ApiError("the file is not a readable image")
    detections = []
    for d in meta.get("detections") or []:
        if not isinstance(d, dict) or not d.get("uuid") or not d.get("category"):
            continue
        try:
            box = json.loads(d["bbox"]) if isinstance(d.get("bbox"), str) else d.get("bbox")
            d["bbox"] = [float(v) for v in box]
        except (TypeError, ValueError):
            continue
        if len(d["bbox"]) == 4:
            detections.append(d)
    boxes = [{"label": d["category"], "confidence": d.get("confidence") or 0.0, "bbox": d["bbox"],
              "status": d.get("detection_status") or "accepted", "severity": d.get("severity")}
             for d in detections]
    ok, annotated = cv2.imencode(".jpg", draw_detections(image, boxes), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ApiError("could not draw the annotated copy", 500)

    folder = Path(current_app.config["UPLOAD_DIR"]) / str(inspection_id)
    ext = Path(str(meta.get("original_name") or upload.filename or "")).suffix.lower()
    stored = f"{meta['uuid']}{ext if ext in ('.jpg', '.jpeg', '.png', '.bmp') else '.jpg'}"
    annotated_name = f"{meta['uuid']}_annotated.jpg"
    written = [folder / stored, folder / annotated_name]
    try:
        folder.mkdir(parents=True, exist_ok=True)
        written[0].write_bytes(data)
        written[1].write_bytes(annotated.tobytes())
        with db() as conn:
            values = {k: meta.get(k) for k in IMAGE_FIELDS}
            values["quality_ok"] = 1 if values["quality_ok"] is None else int(bool(values["quality_ok"]))
            values["defect_count"] = values["defect_count"] or 0
            cur = conn.execute(
                f"""INSERT INTO images (uuid, inspection_id, stored_name, annotated_name, sync_status,
                        {', '.join(IMAGE_FIELDS)})
                    VALUES (?, ?, ?, ?, 'synced', {', '.join('?' for _ in IMAGE_FIELDS)})""",
                (meta["uuid"], inspection_id, stored, annotated_name, *values.values()))
            image_id = cur.lastrowid
            for d in detections:
                hazard = conn.execute("SELECT id FROM hazards WHERE uuid = ?",
                                      (d.get("hazard_uuid"),)).fetchone()
                bbox = json.dumps(d["bbox"])
                conn.execute(
                    f"""INSERT OR IGNORE INTO detections (image_id, hazard_id, {', '.join(DETECTION_FIELDS)})
                        VALUES (?, ?, {', '.join('?' for _ in DETECTION_FIELDS)})""",
                    (image_id, hazard["id"] if hazard else None,
                     *[bbox if k == "bbox" else d.get(k) for k in DETECTION_FIELDS]))
            conn.execute("UPDATE hazards SET image_id = ? WHERE image_uuid = ?", (image_id, meta["uuid"]))
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    log.info("received photo %s with %d detection(s)", meta["uuid"][:8], len(detections))
    return jsonify({"uuid": meta["uuid"], "status": "created"})


@sync.post("/sync/digests")
@require_key
def digests():
    """Checksums of what this side holds, for the sender to compare (JA-12).
    Photo checksums are computed from the files on disk, not read from the
    database, so a damaged file shows up."""
    data = request.get_json(silent=True) or {}
    records = data.get("records") or []
    images = data.get("images") or []
    if not isinstance(records, list) or not isinstance(images, list) or len(records) + len(images) > 2000:
        raise ApiError("body must be {\"records\": [uuids], \"images\": [uuids]} with at most 2000 ids")
    out = {"records": {}, "images": {}}
    with db() as conn:
        for uid in records:
            row = conn.execute("SELECT * FROM hazards WHERE uuid = ?", (uid,)).fetchone()
            out["records"][uid] = record_digest(row) if row else None
        for uid in images:
            row = conn.execute("SELECT inspection_id, stored_name FROM images WHERE uuid = ?", (uid,)).fetchone()
            out["images"][uid] = _file_sha256(
                Path(current_app.config["UPLOAD_DIR"]) / str(row["inspection_id"]) / row["stored_name"]
            ) if row else None
    return jsonify(out)


# -------------------------------------------------------------- sender


def pending_records(db_path, limit: int = 100) -> list[dict]:
    with connect(db_path) as conn:
        rows = conn.execute(
            f"""SELECT h.uuid, {', '.join('h.' + f for f in FIELDS)}, h.confirmed_at,
                       i.uuid AS i_uuid, i.location AS i_location, i.inspected_at AS i_inspected_at,
                       i.status AS i_status, i.notes AS i_notes
                FROM hazards h JOIN inspections i ON i.id = h.inspection_id
                WHERE h.sync_status = 'pending' ORDER BY h.id LIMIT ?""", (limit,)).fetchall()
    records = []
    for r in rows:
        rec = {k: r[k] for k in ("uuid",) + FIELDS}
        rec["inspection"] = {"uuid": r["i_uuid"], "location": r["i_location"],
                             "inspected_at": r["i_inspected_at"], "status": r["i_status"],
                             "notes": r["i_notes"]}
        # kept off the wire: when this side last had the record confirmed
        rec["_confirmed_before"] = r["confirmed_at"]
        records.append(rec)
    return records


def http_transport(url: str, payload: dict, headers: dict, timeout: float = 15):
    resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
    try:
        body = resp.json()
    except ValueError:
        body = {}
    return resp.status_code, body


def http_image_transport(url: str, meta: dict, filename: str, data: bytes, headers: dict,
                         timeout: float = 60):
    resp = requests.post(url, data={"meta": json.dumps(meta)}, headers=headers, timeout=timeout,
                         files={"image": (filename, data, "application/octet-stream")})
    try:
        body = resp.json()
    except ValueError:
        body = {}
    return resp.status_code, body


def _latency_start(rec: dict) -> float | None:
    """When the clock started for this transmission: the classification that
    made the record pending. An operator edit re-sends a record but is not a
    new classification, so it has no latency of its own."""
    classified = rec.get("classified_at")
    if classified is None:
        return _utc_seconds(rec.get("created_at")) if rec["_confirmed_before"] is None else None
    before = rec["_confirmed_before"]
    return classified if before is None or classified > before else None


def push_pending(db_path, remote_url: str, api_key: str | None = None, batch: int = 100,
                 transport=http_transport, source: str = "medic-edge") -> dict:
    """Send pending hazard records in batches. Records stay pending unless
    the remote side explicitly confirms them."""
    summary = {"sent": 0, "confirmed": 0, "rejected": 0, "pending": 0, "error": None,
               "max_latency_s": None, "latency_s": None, "over_30s": 0, "finished_at": None}
    headers = {"X-API-Key": api_key} if api_key else {}
    url = remote_url.rstrip("/") + "/sync/records"
    seen: set[str] = set()
    latencies: list[float] = []
    while True:
        records = [r for r in pending_records(db_path, batch) if r["uuid"] not in seen]
        if not records:
            break
        seen.update(r["uuid"] for r in records)
        summary["sent"] += len(records)
        started = time.time()
        with connect(db_path) as conn:
            conn.executemany("UPDATE hazards SET upload_started_at = ? WHERE uuid = ?",
                             [(started, r["uuid"]) for r in records])
        payload = [{k: v for k, v in r.items() if not k.startswith("_")} for r in records]
        try:
            status, body = transport(url, {"source": source, "records": payload}, headers)
        except Exception as exc:  # offline, timeout, connection reset
            summary["error"] = f"remote not reachable: {exc.__class__.__name__}"
            break
        if status != 200:
            summary["error"] = f"remote answered {status}: {body.get('error', '')}".strip()
            break

        confirmed = {r["uuid"] for r in body.get("results", [])
                     if r.get("status") in ("created", "updated", "unchanged")}
        summary["rejected"] += sum(r.get("status") == "rejected" for r in body.get("results", []))
        now = time.time()
        updates = []
        for rec in records:
            if rec["uuid"] not in confirmed:
                continue
            start = _latency_start(rec)
            taken = None if start is None else max(0.0, now - start)
            if taken is not None:
                latencies.append(taken)
            updates.append((now, taken, rec["uuid"]))
        with connect(db_path) as conn:
            conn.executemany(
                "UPDATE hazards SET sync_status = 'synced', synced_at = CURRENT_TIMESTAMP, "
                "confirmed_at = ?, transmission_s = COALESCE(?, transmission_s) WHERE uuid = ?", updates)
        summary["confirmed"] += len(updates)

    if latencies:
        stats = describe(latencies)
        summary["latency_s"] = {k: round(stats[k], 2) for k in ("mean", "min", "max", "p95")} | {"n": stats["n"]}
        summary["max_latency_s"] = round(stats["max"], 1)
        summary["over_30s"] = sum(v > LATENCY_LIMIT_S for v in latencies)
    with connect(db_path) as conn:
        summary["pending"] = conn.execute(
            "SELECT COUNT(*) FROM hazards WHERE sync_status = 'pending'").fetchone()[0]
    summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
    level = logging.WARNING if summary["error"] else logging.INFO
    log.log(level, "sync push to %s: %s", remote_url, summary)
    return summary


def pending_images(db_path, limit: int = 50) -> list[dict]:
    with connect(db_path) as conn:
        rows = conn.execute(
            f"""SELECT m.id, m.uuid, m.inspection_id, m.stored_name, {', '.join('m.' + f for f in IMAGE_FIELDS)},
                       i.uuid AS i_uuid, i.location AS i_location, i.inspected_at AS i_inspected_at,
                       i.status AS i_status, i.notes AS i_notes
                FROM images m JOIN inspections i ON i.id = m.inspection_id
                WHERE m.sync_status = 'pending' ORDER BY m.id LIMIT ?""", (limit,)).fetchall()
        out = []
        for r in rows:
            meta = {"uuid": r["uuid"], **{k: r[k] for k in IMAGE_FIELDS}}
            meta["inspection"] = {"uuid": r["i_uuid"], "location": r["i_location"],
                                  "inspected_at": r["i_inspected_at"], "status": r["i_status"],
                                  "notes": r["i_notes"]}
            meta["detections"] = [dict(d) for d in conn.execute(
                f"""SELECT {', '.join('d.' + f for f in DETECTION_FIELDS)}, h.uuid AS hazard_uuid
                    FROM detections d LEFT JOIN hazards h ON h.id = d.hazard_id
                    WHERE d.image_id = ? ORDER BY d.id""", (r["id"],))]
            out.append({"meta": meta, "inspection_id": r["inspection_id"], "stored_name": r["stored_name"]})
    return out


def push_images(db_path, upload_dir, remote_url: str, api_key: str | None = None, batch: int = 50,
                transport=http_image_transport) -> dict:
    """Send pending photos one at a time. A photo stays pending unless the
    remote side confirms it stored a file matching the checksum."""
    summary = {"sent": 0, "confirmed": 0, "rejected": 0, "missing": 0, "pending": 0, "error": None}
    headers = {"X-API-Key": api_key} if api_key else {}
    url = remote_url.rstrip("/") + "/sync/images"
    seen: set[str] = set()
    while summary["error"] is None:
        items = [i for i in pending_images(db_path, batch) if i["meta"]["uuid"] not in seen]
        if not items:
            break
        for item in items:
            uid = item["meta"]["uuid"]
            seen.add(uid)
            path = Path(upload_dir) / str(item["inspection_id"]) / item["stored_name"]
            try:
                data = path.read_bytes()
            except OSError:
                summary["missing"] += 1
                log.error("photo %s is in the database but its file is missing", uid[:8])
                continue
            summary["sent"] += 1
            try:
                status, body = transport(url, item["meta"], item["stored_name"], data, headers)
            except Exception as exc:
                summary["error"] = f"remote not reachable: {exc.__class__.__name__}"
                break
            if status == 200 and body.get("status") in ("created", "unchanged"):
                with connect(db_path) as conn:
                    conn.execute("UPDATE images SET sync_status = 'synced', synced_at = CURRENT_TIMESTAMP "
                                 "WHERE uuid = ?", (uid,))
                summary["confirmed"] += 1
            elif status in (400, 422):
                summary["rejected"] += 1  # stays pending, the log on the remote side says why
            else:
                summary["error"] = f"remote answered {status}: {body.get('error', '')}".strip()
                break
    with connect(db_path) as conn:
        summary["pending"] = conn.execute(
            "SELECT COUNT(*) FROM images WHERE sync_status = 'pending'").fetchone()[0]
    level = logging.WARNING if summary["error"] else logging.INFO
    log.log(level, "photo push to %s: %s", remote_url, summary)
    return summary


def verify_remote(db_path, upload_dir, remote_url: str, api_key: str | None = None,
                  transport=http_transport, batch: int = 500) -> dict:
    """Compare every synced record and photo with what the remote side holds.
    Anything listed as mismatched or missing has to be looked at by hand."""
    out = {"records": {"checked": 0, "matching": 0, "mismatched": [], "missing": []},
           "images": {"checked": 0, "matching": 0, "mismatched": [], "missing": []}, "error": None}
    headers = {"X-API-Key": api_key} if api_key else {}
    url = remote_url.rstrip("/") + "/sync/digests"
    with connect(db_path) as conn:
        local = {"records": {r["uuid"]: record_digest(r) for r in conn.execute(
            "SELECT * FROM hazards WHERE sync_status = 'synced'")},
                 "images": {r["uuid"]: _file_sha256(Path(upload_dir) / str(r["inspection_id"]) / r["stored_name"])
                            for r in conn.execute(
                                "SELECT uuid, inspection_id, stored_name FROM images WHERE sync_status = 'synced'")}}
    for kind in ("records", "images"):
        ids = list(local[kind])
        for start in range(0, len(ids), batch):
            chunk = ids[start:start + batch]
            try:
                status, body = transport(url, {kind: chunk}, headers)
            except Exception as exc:
                out["error"] = f"remote not reachable: {exc.__class__.__name__}"
                return out
            if status != 200:
                out["error"] = f"remote answered {status}: {body.get('error', '')}".strip()
                return out
            for uid in chunk:
                theirs = (body.get(kind) or {}).get(uid)
                out[kind]["checked"] += 1
                if theirs is None:
                    out[kind]["missing"].append(uid)
                elif theirs == local[kind][uid]:
                    out[kind]["matching"] += 1
                else:
                    out[kind]["mismatched"].append(uid)
    return out


_push_lock = threading.Lock()


def push_all(config: dict, remote_url: str) -> dict:
    """Records first, then photos. Photos are skipped while records fail,
    since that means the remote side is not reachable anyway. One push at a
    time: a second caller waits for the first to finish."""
    key = config.get("REMOTE_API_KEY")
    with _push_lock:
        summary = push_pending(config["DATABASE"], remote_url, key,
                               transport=config.get("SYNC_TRANSPORT") or http_transport)
        if summary["error"] is None:
            summary["images"] = push_images(
                config["DATABASE"], config["UPLOAD_DIR"], remote_url, key,
                transport=config.get("SYNC_IMAGE_TRANSPORT") or http_image_transport)
    return summary


def _anything_pending(db_path) -> bool:
    with connect(db_path) as conn:
        return bool(conn.execute(
            "SELECT EXISTS(SELECT 1 FROM hazards WHERE sync_status = 'pending') "
            "OR EXISTS(SELECT 1 FROM images WHERE sync_status = 'pending')").fetchone()[0])


def start_auto_sync(app) -> threading.Thread | None:
    """Push in the background whenever something is pending.

    SYS-NFR-4 gives a record 30 s from classification to confirmed remote
    storage, so waiting for someone to press a button is not enough. With
    MEDIC_REMOTE_URL set, this checks every MEDIC_SYNC_INTERVAL seconds
    (10 by default, 0 turns it off). When the remote side cannot be reached
    the records simply stay pending and the next round tries again.
    """
    interval = float(app.config.get("SYNC_INTERVAL_S") or 0)
    remote = app.config.get("REMOTE_URL")
    if not remote or interval <= 0:
        return None
    stop = app.extensions.setdefault("medic_sync_stop", threading.Event())

    def worker():
        while not stop.wait(interval):
            try:
                if _anything_pending(app.config["DATABASE"]):
                    app.extensions["medic_last_sync"] = push_all(app.config, remote)
            except Exception:  # never let the worker die, the next round may work
                log.exception("background sync failed")

    thread = threading.Thread(target=worker, name="auto-sync", daemon=True)
    thread.start()
    log.info("background sync to %s every %.0f s", remote, interval)
    return thread


def _remote(data: dict) -> str:
    remote = data.get("remote") or current_app.config.get("REMOTE_URL")
    if not remote:
        raise ApiError("no remote configured (set MEDIC_REMOTE_URL or pass \"remote\")")
    return remote


@sync.post("/sync/push")
@require_key
def push():
    remote = _remote(request.get_json(silent=True) or {})
    summary = push_all(current_app.config, remote)
    current_app.extensions["medic_last_sync"] = summary
    failed = summary["error"] or (summary.get("images") or {}).get("error")
    return jsonify(summary), (502 if failed else 200)


@sync.post("/sync/verify")
@require_key
def verify():
    remote = _remote(request.get_json(silent=True) or {})
    result = verify_remote(current_app.config["DATABASE"], current_app.config["UPLOAD_DIR"], remote,
                           current_app.config.get("REMOTE_API_KEY"),
                           transport=current_app.config.get("SYNC_TRANSPORT") or http_transport)
    return jsonify(result), (502 if result["error"] else 200)


@sync.get("/sync/status")
def sync_status():
    with db() as conn:
        records = {r["sync_status"]: r["n"] for r in conn.execute(
            "SELECT sync_status, COUNT(*) AS n FROM hazards GROUP BY sync_status")}
        images = {r["sync_status"]: r["n"] for r in conn.execute(
            "SELECT sync_status, COUNT(*) AS n FROM images GROUP BY sync_status")}
        taken = [r[0] for r in conn.execute(
            "SELECT transmission_s FROM hazards WHERE transmission_s IS NOT NULL")]
    stats = describe(taken)
    latency = None if not taken else {
        "n": stats["n"], "mean": round(stats["mean"], 2), "max": round(stats["max"], 2),
        "p95": round(stats["p95"], 2), "over_30s": sum(v > LATENCY_LIMIT_S for v in taken)}
    return jsonify({"pending": records.get("pending", 0), "synced": records.get("synced", 0),
                    "images_pending": images.get("pending", 0), "images_synced": images.get("synced", 0),
                    "transmission_s": latency,
                    "remote": current_app.config.get("REMOTE_URL"),
                    "last_push": current_app.extensions.get("medic_last_sync")})
