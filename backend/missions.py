"""Demo missions started from the dashboard.

POST /missions/demo creates an inspection and flies the simulator in a
background thread, feeding each frame through the same ingest code the
upload endpoint uses. The dashboard polls GET /missions/<inspection_id>
and the inspection endpoints to show results as they arrive.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid

import cv2
from flask import Blueprint, current_app, jsonify, request

from backend.api import DEMO_NOTE, ApiError, db, require_key
from backend.database import connect
from backend.ingest import ingest_frame
from medic.simulation import MissionSimulator, compare_with_truth

missions = Blueprint("missions", __name__)
log = logging.getLogger("medic.missions")


def run_mission(config: dict, pipeline, inspection_id: int, status: dict,
                seed: int = 7, delay_s: float = 0.4, **sim_kwargs) -> dict:
    """Fly the simulator and ingest every frame. Updates `status` in place."""
    status.update(state="preparing", frames_done=0)
    sim = MissionSimulator(seed=seed, **sim_kwargs)
    status.update(state="flying", frames_total=sim.count)
    for frame in sim.frames():
        ok, buf = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        ingest_frame(config, pipeline, inspection_id, buf.tobytes(),
                     f"frame_{frame.index:03d}.jpg", frame.form_fields())
        status["frames_done"] = frame.index + 1
        if frame.note:
            status.setdefault("events", []).append(f"frame {frame.index}: {frame.note}")
        if delay_s:
            time.sleep(delay_s)

    with connect(config["DATABASE"]) as conn:
        conn.execute("UPDATE inspections SET status = 'complete', updated_at = CURRENT_TIMESTAMP "
                     "WHERE id = ?", (inspection_id,))
        hazards = [dict(r) for r in conn.execute(
            "SELECT category, latitude, longitude FROM hazards WHERE inspection_id = ?", (inspection_id,))]
    status["geolocation"] = compare_with_truth(sim.ground_truth(), hazards)
    status["state"] = "complete"
    log.info("demo mission for inspection %d finished: %s", inspection_id, status["geolocation"])
    return status


@missions.post("/missions/demo")
@require_key
def start_demo_mission():
    data = request.get_json(silent=True) or {}
    seed = data.get("seed")
    seed = int(seed) if isinstance(seed, int) and not isinstance(seed, bool) else int(time.time()) % 10000
    location = "Hudson St by Stevens campus (simulated)"
    app = current_app._get_current_object()
    pipeline = app.extensions.get("medic_demo_pipeline") or app.extensions["medic_pipeline"]
    detector = pipeline.detector_info()["name"]

    with db() as conn:
        cur = conn.execute("INSERT INTO inspections (location, notes, uuid) VALUES (?, ?, ?)",
                           (location, f"{DEMO_NOTE} over synthetic road images, seed {seed}, analyzed with {detector}",
                            str(uuid.uuid4())))
        inspection_id = cur.lastrowid

    status = {"inspection_id": inspection_id, "seed": seed, "state": "queued", "frames_done": 0}
    app.extensions.setdefault("medic_missions", {})[inspection_id] = status
    delay = float(app.config.get("DEMO_FRAME_DELAY", 0.4))
    sim_options = dict(app.config.get("DEMO_SIM_OPTIONS", {}))

    def worker():
        try:
            run_mission(app.config, pipeline, inspection_id, status,
                        seed=seed, delay_s=delay, **sim_options)
        except Exception as exc:  # keep the error visible in the dashboard
            log.exception("demo mission %d failed", inspection_id)
            status.update(state="failed", error=str(exc))

    threading.Thread(target=worker, name=f"mission-{inspection_id}", daemon=True).start()
    return jsonify(status), 202


@missions.get("/missions/<int:inspection_id>")
def mission_status(inspection_id: int):
    status = current_app.extensions.get("medic_missions", {}).get(inspection_id)
    if status is None:
        raise ApiError("no demo mission for this inspection", 404)
    return jsonify(status)
