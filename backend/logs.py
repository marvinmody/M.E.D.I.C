"""Logging setup (SW-NFR-2, MM-13).

Requests, rejected inputs and errors go to logs/medic.log and the console.
Request bodies, headers and query strings are not logged, so API keys and
other credentials never end up in the file.
"""

from __future__ import annotations

import logging
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from flask import Flask, g, request

FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging(app: Flask) -> None:
    log_dir = Path(app.config["LOG_DIR"])
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("medic")
    logger.setLevel(logging.INFO)
    log_file = str(log_dir / "medic.log")
    # don't stack handlers when several apps are created (tests)
    for handler in list(logger.handlers):
        if getattr(handler, "_medic", False):
            logger.removeHandler(handler)
            handler.close()
    file_handler = RotatingFileHandler(log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(FORMAT))
    file_handler._medic = True
    logger.addHandler(file_handler)
    if not app.testing:
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter(FORMAT))
        console._medic = True
        logger.addHandler(console)
    # the pipeline modules log as medic.detectors.* etc, so they end up here too

    request_log = logging.getLogger("medic.requests")

    @app.before_request
    def _start_timer():
        g._t0 = time.perf_counter()

    @app.after_request
    def _log_request(response):
        if request.path.startswith("/static"):
            return response
        ms = (time.perf_counter() - getattr(g, "_t0", time.perf_counter())) * 1000
        level = logging.WARNING if response.status_code >= 400 else logging.INFO
        request_log.log(level, "%s %s -> %d (%.0f ms)", request.method, request.path,
                        response.status_code, ms)
        return response
