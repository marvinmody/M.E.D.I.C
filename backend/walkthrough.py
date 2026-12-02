"""Frame walkthrough: shows each pipeline step for one stored frame.

    GET /frames/<id>                     the page
    GET /images/<id>/walkthrough         step data as JSON
    GET /images/<id>/stage/<name>.jpg    what a step saw (edges, surface, potholes, ...)
    GET /images/<id>/defect/<n>.jpg      close-up of the n-th defect in the frame
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict

import cv2
import numpy as np
from flask import Blueprint, Response, current_app, jsonify, render_template

from backend.api import ApiError, _image_path, _image_row, db
from backend.database import row_to_dict
from medic import config
from medic.boxes import iou
from medic.explain import explain_frame, sample_from_row
from medic.geo import Fix, find_match

walkthrough = Blueprint("walkthrough", __name__)
_lock = threading.Lock()
CACHE_SIZE = 6


def _pipeline_for(row: dict):
    """The pipeline whose detector analyzed this frame, so the walkthrough
    re-runs what actually happened (demo frames use the demo detector)."""
    main = current_app.extensions["medic_pipeline"]
    used = row.get("detector") or ""
    for pipeline in (main, current_app.extensions.get("medic_demo_pipeline", main)):
        if used.split(" ")[0] == pipeline.detector_info()["name"]:
            return pipeline
    return main


def _explanation(image_id: int):
    """Recompute (or reuse) the explanation for a frame."""
    row = _image_row(image_id)
    pipeline = _pipeline_for(row)
    key = (image_id, json.dumps(pipeline.detector_info(), sort_keys=True))
    cache = current_app.extensions.setdefault("medic_explain_cache", OrderedDict())
    with _lock:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]

    image = cv2.imread(str(_image_path(row, "original")))
    if image is None:
        raise ApiError("image file could not be read", 404)
    sample = sample_from_row(row)
    if sample is None:
        fix = Fix(None, None, "unavailable", "no telemetry")
    elif row.get("location_quality") == "unavailable" or not sample.has_position():
        fix = Fix(sample, row.get("telemetry_delta_ms"), "unavailable", "no valid GPS fix")
    elif row.get("location_quality") == "stale":
        fix = Fix(sample, row.get("telemetry_delta_ms"), "stale",
                  f"nearest telemetry is {row.get('telemetry_delta_ms') or 0:.0f} ms from the frame")
    else:
        fix = Fix(sample, row.get("telemetry_delta_ms"), "good")
    exp = explain_frame(image, pipeline.detector, fix)

    with _lock:
        cache[key] = (row, exp)
        while len(cache) > CACHE_SIZE:
            cache.popitem(last=False)
    return row, exp


def _record_for(defect: dict, image_id: int, hazards: list[dict]) -> dict | None:
    loc = defect["location"]
    candidate = {"category": defect["category"], "latitude": loc["latitude"], "longitude": loc["longitude"],
                 "length_m": defect["measurement"]["length_m"]}
    match = None
    if loc["latitude"] is not None:
        match = find_match(candidate, [h for h in hazards if h.get("latitude") is not None])
    if match is None:  # saved without a location: look for the record from this frame
        match = next((h for h in hazards if h.get("image_id") == image_id and h["category"] == defect["category"]
                      and h.get("bbox") and iou(h["bbox"], defect["bbox"]) > 0.5), None)
    if match is None:
        return None
    return {"id": match["id"], "observations": match.get("observations") or 1,
            "review_status": match.get("review_status"), "sync_status": match.get("sync_status"),
            "best_view": match.get("image_id") == image_id, "severity": match.get("severity")}


@walkthrough.get("/frames/<int:image_id>")
def frame_page(image_id: int):
    _image_row(image_id)  # 404 if it doesn't exist
    return render_template("walkthrough.html", image_id=image_id)


@walkthrough.get("/images/<int:image_id>/walkthrough")
def frame_steps(image_id: int):
    row, exp = _explanation(image_id)
    with db() as conn:
        inspection = dict(conn.execute("SELECT id, location FROM inspections WHERE id = ?",
                                       (row["inspection_id"],)).fetchone())
        ids = [r["id"] for r in conn.execute("SELECT id FROM images WHERE inspection_id = ? ORDER BY id",
                                             (row["inspection_id"],))]
        hazards = [row_to_dict(r) for r in conn.execute(
            "SELECT * FROM hazards WHERE inspection_id = ? AND review_status != 'dismissed'",
            (row["inspection_id"],))]
    pos = ids.index(image_id)

    a = exp.analysis
    surface = potholes = cracks = None
    if a is not None:
        total = a["pavement"].size
        surface = {"pavement_pct": round(100 * float(a["pavement"].sum()) / total, 1),
                   "paint_pct": round(100 * float(a["paint"].sum()) / total, 1)}
        n_patches = len(cv2.findContours(a["pothole_candidates"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
        potholes = {"patches_checked": n_patches, "found": sum(d.label == "pothole" for d in a["raw"])}
        cracks = {"trace_pixels": int(exp.crack_traces().sum()), "found": sum(d.label == "crack" for d in a["raw"])}

    defects = []
    for n, d in enumerate(exp.defects):
        defects.append(dict(d, n=n, record=_record_for(d, image_id, hazards)))

    stages = ["edges", "surface", "potholes", "cracks", "decisions"] if a is not None \
        else ["edges", "model_input", "decisions"]
    return jsonify({
        "frame": {
            "id": image_id, "index": pos + 1, "count": len(ids),
            "prev_id": ids[pos - 1] if pos > 0 else None,
            "next_id": ids[pos + 1] if pos + 1 < len(ids) else None,
            "inspection": inspection,
            "original_name": row.get("original_name"), "width": row["width"], "height": row["height"],
            "captured_at": row.get("captured_at"), "sha256": row.get("sha256"),
            "skipped_reason": row.get("skipped_reason"), "processing_ms": row.get("processing_ms"),
        },
        "telemetry": {k: row.get(k) for k in ("latitude", "longitude", "altitude_m", "heading_deg",
                                              "tilt_deg", "location_quality", "telemetry_delta_ms")},
        "detector": dict(exp.detector_info, has_maps=a is not None),
        "quality": exp.quality,
        "surface": surface,
        "potholes": potholes,
        "cracks": cracks,
        "decisions": exp.decisions,
        "thresholds": {"accept": config.CONFIDENCE_ACCEPT, "review": config.CONFIDENCE_REVIEW},
        "defects": defects,
        "footprint": exp.footprint,
        "aircraft": exp.aircraft,
        "stages": stages,
    })


def _jpeg(image: np.ndarray) -> Response:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(np.asarray(buf).tobytes(), mimetype="image/jpeg",
                    headers={"Cache-Control": "max-age=600"})


@walkthrough.get("/images/<int:image_id>/stage/<name>.jpg")
def stage_image(image_id: int, name: str):
    _, exp = _explanation(image_id)
    if name not in exp.STAGES:
        raise ApiError("unknown stage", 404)
    try:
        return _jpeg(exp.render(name))
    except KeyError:
        raise ApiError("this detector does not produce that stage", 404)


@walkthrough.get("/images/<int:image_id>/defect/<int:n>.jpg")
def defect_crop(image_id: int, n: int):
    _, exp = _explanation(image_id)
    if not 0 <= n < len(exp.defects):
        raise ApiError("no such defect in this frame", 404)
    return _jpeg(exp.crop(n))
