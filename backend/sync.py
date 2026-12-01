"""Record synchronization to a remote MEDIC database (MM-10, JA-10 to JA-12).

Both ends run this same backend. The aircraft side keeps every hazard with
sync_status 'pending' until the remote side confirms it, so records made
while offline wait locally and go out on the next push. The remote side
upserts by UUID, which makes retries safe: sending a record twice, or again
after a lost acknowledgement, never creates a duplicate.

    POST /sync/records   receive a batch (the remote/cloud side)
    POST /sync/push      send pending records to MEDIC_REMOTE_URL (aircraft side)
    GET  /sync/status    pending and synced counts, last push result
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

import requests
from flask import Blueprint, current_app, jsonify, request

from backend.api import CATEGORIES, REVIEW_STATUSES, SEVERITIES, ApiError, db, require_key
from backend.database import connect

sync = Blueprint("sync", __name__)
log = logging.getLogger("medic.sync")

FIELDS = ("category", "severity", "severity_reason", "description", "confidence", "latitude",
          "longitude", "location_quality", "length_m", "width_m", "area_m2", "observations",
          "review_status", "model", "created_at", "last_seen_at")
MUTABLE = ("severity", "severity_reason", "description", "confidence", "latitude", "longitude",
           "location_quality", "length_m", "width_m", "area_m2", "observations", "review_status",
           "last_seen_at")


def _utc_seconds(text) -> float | None:
    if not text:
        return None
    try:
        return datetime.fromisoformat(str(text).replace(" ", "T")).replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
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


def receive_record(conn, rec: dict) -> str:
    insp = rec["inspection"]
    row = conn.execute("SELECT id FROM inspections WHERE uuid = ?", (insp["uuid"],)).fetchone()
    if row is None:
        cur = conn.execute(
            "INSERT INTO inspections (uuid, location, inspected_at, status, notes) "
            "VALUES (?, ?, COALESCE(?, CURRENT_TIMESTAMP), ?, ?)",
            (insp["uuid"], insp["location"], insp.get("inspected_at"),
             insp.get("status") or "pending", insp.get("notes") or ""))
        inspection_id = cur.lastrowid
    else:
        inspection_id = row["id"]
        if insp.get("status"):
            conn.execute("UPDATE inspections SET status = ? WHERE id = ?", (insp["status"], inspection_id))

    existing = conn.execute("SELECT * FROM hazards WHERE uuid = ?", (rec["uuid"],)).fetchone()
    if existing is None:
        # leave out missing values so the column defaults apply
        values = {k: rec[k] for k in FIELDS if rec.get(k) is not None}
        values.setdefault("review_status", "unreviewed")
        cols = "".join(f", {k}" for k in values)
        marks = "".join(", ?" for _ in values)
        conn.execute(
            f"INSERT INTO hazards (uuid, inspection_id, source, sync_status{cols}) "
            f"VALUES (?, ?, 'sync', 'synced'{marks})",
            (rec["uuid"], inspection_id, *values.values()))
        return "created"

    changes = {k: rec[k] for k in MUTABLE if k in rec and rec[k] != existing[k]}
    if not changes:
        return "unchanged"
    sets = ", ".join(f"{k} = ?" for k in changes)
    conn.execute(f"UPDATE hazards SET {sets} WHERE uuid = ?", (*changes.values(), rec["uuid"]))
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


# -------------------------------------------------------------- sender


def pending_records(db_path, limit: int = 100) -> list[dict]:
    with connect(db_path) as conn:
        rows = conn.execute(
            f"""SELECT h.uuid, {', '.join('h.' + f for f in FIELDS)},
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
        records.append(rec)
    return records


def http_transport(url: str, payload: dict, headers: dict, timeout: float = 15):
    resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
    try:
        body = resp.json()
    except ValueError:
        body = {}
    return resp.status_code, body


def push_pending(db_path, remote_url: str, api_key: str | None = None, batch: int = 100,
                 transport=http_transport, source: str = "medic-edge") -> dict:
    """Send pending records in batches. Records stay pending unless the
    remote side explicitly confirms them."""
    summary = {"sent": 0, "confirmed": 0, "rejected": 0, "pending": 0, "error": None,
               "max_latency_s": None, "finished_at": None}
    headers = {"X-API-Key": api_key} if api_key else {}
    url = remote_url.rstrip("/") + "/sync/records"
    seen: set[str] = set()
    while True:
        records = [r for r in pending_records(db_path, batch) if r["uuid"] not in seen]
        if not records:
            break
        seen.update(r["uuid"] for r in records)
        summary["sent"] += len(records)
        try:
            status, body = transport(url, {"source": source, "records": records}, headers)
        except Exception as exc:  # offline, timeout, connection reset
            summary["error"] = f"remote not reachable: {exc.__class__.__name__}"
            break
        if status != 200:
            summary["error"] = f"remote answered {status}: {body.get('error', '')}".strip()
            break

        confirmed = [r["uuid"] for r in body.get("results", [])
                     if r.get("status") in ("created", "updated", "unchanged")]
        summary["rejected"] += sum(r.get("status") == "rejected" for r in body.get("results", []))
        now = time.time()
        created = {r["uuid"]: _utc_seconds(r["created_at"]) for r in records}
        latencies = [now - created[u] for u in confirmed if created.get(u)]
        if latencies:
            summary["max_latency_s"] = round(max(latencies + [summary["max_latency_s"] or 0]), 1)
        with connect(db_path) as conn:
            conn.executemany("UPDATE hazards SET sync_status = 'synced', synced_at = CURRENT_TIMESTAMP "
                             "WHERE uuid = ?", [(u,) for u in confirmed])
        summary["confirmed"] += len(confirmed)

    with connect(db_path) as conn:
        summary["pending"] = conn.execute(
            "SELECT COUNT(*) FROM hazards WHERE sync_status = 'pending'").fetchone()[0]
    summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
    level = logging.WARNING if summary["error"] else logging.INFO
    log.log(level, "sync push to %s: %s", remote_url, summary)
    return summary


@sync.post("/sync/push")
@require_key
def push():
    data = request.get_json(silent=True) or {}
    remote = data.get("remote") or current_app.config.get("REMOTE_URL")
    if not remote:
        raise ApiError("no remote configured (set MEDIC_REMOTE_URL or pass \"remote\")")
    summary = push_pending(current_app.config["DATABASE"], remote,
                           current_app.config.get("REMOTE_API_KEY"),
                           transport=current_app.config.get("SYNC_TRANSPORT") or http_transport)
    current_app.extensions["medic_last_sync"] = summary
    return jsonify(summary), (200 if not summary["error"] else 502)


@sync.get("/sync/status")
def sync_status():
    with db() as conn:
        rows = conn.execute("SELECT sync_status, COUNT(*) AS n FROM hazards GROUP BY sync_status").fetchall()
    counts = {r["sync_status"]: r["n"] for r in rows}
    return jsonify({"pending": counts.get("pending", 0), "synced": counts.get("synced", 0),
                    "remote": current_app.config.get("REMOTE_URL"),
                    "last_push": current_app.extensions.get("medic_last_sync")})
