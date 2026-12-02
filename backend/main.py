"""MEDIC backend entry point.

    python backend/main.py                 # http://127.0.0.1:5000
    python backend/main.py --port 5001 --db backend/remote.db

Environment variables:
    MEDIC_DB          SQLite file (default backend/medic.db)
    MEDIC_UPLOAD_DIR  where uploaded and annotated frames are kept
    MEDIC_DETECTOR    "auto" (default: the best model in models/, else the OpenCV
                      baseline), "baseline", or a path to YOLO weights
    MEDIC_DEMO_DETECTOR  detector for the simulated demo flight (default "baseline",
                      "same" to use MEDIC_DETECTOR)
    MEDIC_API_KEY     if set, write requests need an X-API-Key header
    MEDIC_REMOTE_URL  remote MEDIC backend that /sync/push sends records to
    MEDIC_REMOTE_API_KEY  API key for that remote
    MEDIC_SYNC_INTERVAL  seconds between background pushes to the remote (default 10, 0 = off)
    MEDIC_DEBUG       set to 1 for Flask debug mode (never on a shared network)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import uuid
from pathlib import Path

if __package__ in (None, ""):  # started as a script, make the repo importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flask import Flask, jsonify, render_template  # noqa: E402
from werkzeug.exceptions import HTTPException  # noqa: E402

from backend import database  # noqa: E402
from backend.api import ApiError, api  # noqa: E402
from backend.logs import setup_logging  # noqa: E402
from backend.missions import missions  # noqa: E402
from backend.sync import start_auto_sync, sync  # noqa: E402
from backend.walkthrough import walkthrough  # noqa: E402
from medic.detectors import DetectorManager  # noqa: E402
from medic.pipeline import InspectionPipeline  # noqa: E402

BACKEND_DIR = Path(__file__).resolve().parent
ROOT = BACKEND_DIR.parent
log = logging.getLogger("medic.app")


def create_app(overrides: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.update(
        DATABASE=os.environ.get("MEDIC_DB", str(database.DEFAULT_DATABASE)),
        UPLOAD_DIR=os.environ.get("MEDIC_UPLOAD_DIR", str(BACKEND_DIR / "uploads")),
        LOG_DIR=os.environ.get("MEDIC_LOG_DIR", str(ROOT / "logs")),
        DETECTOR=os.environ.get("MEDIC_DETECTOR", "auto"),
        DEMO_DETECTOR=os.environ.get("MEDIC_DEMO_DETECTOR", "baseline"),
        API_KEY=os.environ.get("MEDIC_API_KEY") or None,
        REMOTE_URL=os.environ.get("MEDIC_REMOTE_URL") or None,
        REMOTE_API_KEY=os.environ.get("MEDIC_REMOTE_API_KEY") or None,
        SYNC_INTERVAL_S=float(os.environ.get("MEDIC_SYNC_INTERVAL", "10")),
        MAX_CONTENT_LENGTH=25 * 1024 * 1024,
        JSON_SORT_KEYS=False,
    )
    if overrides:
        app.config.update(overrides)

    # Flask resolves relative paths in send_file against the package folder,
    # so make the upload folder absolute up front
    app.config["UPLOAD_DIR"] = str(Path(app.config["UPLOAD_DIR"]).resolve())
    setup_logging(app)
    database.initialize_database(app.config["DATABASE"])
    Path(app.config["UPLOAD_DIR"]).mkdir(parents=True, exist_ok=True)
    pipeline = InspectionPipeline(DetectorManager(app.config["DETECTOR"]))
    app.extensions["medic_pipeline"] = pipeline
    # The demo flight is made of synthetic road images. A model trained on real
    # photos has never seen anything like them, so the demo keeps its own
    # detector, the rule-based baseline unless MEDIC_DEMO_DETECTOR says otherwise.
    demo = app.config["DEMO_DETECTOR"]
    app.extensions["medic_demo_pipeline"] = (
        pipeline if demo in ("", "same", app.config["DETECTOR"])
        else InspectionPipeline(DetectorManager(demo)))
    app.register_blueprint(api)
    app.register_blueprint(missions)
    app.register_blueprint(sync)
    app.register_blueprint(walkthrough)

    @app.get("/")
    def dashboard():
        return render_template("index.html")

    register_error_handlers(app)
    if not app.config.get("TESTING"):
        start_auto_sync(app)
    log.info("MEDIC backend ready (db=%s, detector=%s)", Path(app.config["DATABASE"]).name,
             pipeline.detector_info()["name"])
    return app


def register_error_handlers(app: Flask) -> None:
    @app.errorhandler(ApiError)
    def api_error(exc: ApiError):
        return jsonify({"error": exc.message}), exc.status

    @app.errorhandler(HTTPException)
    def http_error(exc: HTTPException):
        return jsonify({"error": exc.description or exc.name}), exc.code

    @app.errorhandler(Exception)
    def unexpected(exc: Exception):
        # full details go to the log only, the client gets a reference id
        error_id = uuid.uuid4().hex[:8]
        log.exception("unhandled error %s", error_id)
        return jsonify({"error": "internal error", "error_id": error_id}), 500


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MEDIC backend.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--db", help="SQLite file, overrides MEDIC_DB")
    parser.add_argument("--uploads", help="folder for stored photos, overrides MEDIC_UPLOAD_DIR")
    args = parser.parse_args()

    overrides = {}
    if args.db:
        overrides["DATABASE"] = args.db
    if args.uploads:
        overrides["UPLOAD_DIR"] = args.uploads
    app = create_app(overrides or None)
    debug = os.environ.get("MEDIC_DEBUG") == "1"
    app.run(host=args.host, port=args.port, debug=debug, threaded=True)


if __name__ == "__main__":
    main()
