"""Run the on-board capture loop against a MEDIC backend.

    python backend/main.py                                   # terminal 1, on the Pi
    python scripts/onboard.py --source 0 --telemetry flight.jsonl --location "Hudson St"

    # bench load test (SG-14): a folder of images played at 10 frames/s for 10 minutes
    python scripts/onboard.py --source data/generated/eval/images --fps 10 --loop --duration 600

--source is a camera number, a video file, a stream URL or a folder of
images. --telemetry is a JSON-lines file that something else keeps writing
(one position per line), or mavlink:<connection> to read the flight
controller directly, for example mavlink:udp:127.0.0.1:14550.

Every 5 s a line goes to logs/MEDIC_SG-14_<date>_TrialNN_ProcessingLog.csv.
Frames that cannot be delivered are kept in the spool folder and sent the
next time this runs. With MEDIC_REMOTE_URL set on the backend, records are
pushed to the remote database in the background while this is running.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import requests  # noqa: E402

from medic.onboard import (CameraSource, FolderSource, JsonlTelemetry, MavlinkTelemetry,  # noqa: E402
                           OnboardRunner, Rejected, Spool)


def make_sender(session: requests.Session, url: str, inspection_id: int, timeout: float):
    def send(fields: dict, name: str, data: bytes) -> dict:
        resp = session.post(f"{url}/inspections/{inspection_id}/images", data=fields,
                            files={"image": (name, data, "image/jpeg")}, timeout=timeout)
        if resp.status_code in (200, 201):
            return resp.json()
        try:
            reason = resp.json().get("error", "")
        except ValueError:
            reason = resp.text[:120]
        if 400 <= resp.status_code < 500 and resp.status_code not in (408, 429):
            raise Rejected(f"{resp.status_code} {reason}")
        raise RuntimeError(f"{resp.status_code} {reason}")
    return send


def wait_for_backend(session: requests.Session, url: str, seconds: float) -> dict:
    deadline = time.monotonic() + seconds
    while True:
        try:
            return session.get(f"{url}/health", timeout=5).json()
        except (requests.RequestException, ValueError):
            if time.monotonic() > deadline:
                sys.exit(f"backend not reachable at {url}, start it with: python backend/main.py")
            time.sleep(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="MEDIC on-board capture loop.")
    parser.add_argument("--source", required=True, help="camera number, video file, stream URL or image folder")
    parser.add_argument("--fps", type=float, default=10.0, help="frames taken per second (proposed 10)")
    parser.add_argument("--loop", action="store_true", help="repeat a folder until --duration is over")
    parser.add_argument("--duration", type=float, default=0, help="stop after this many seconds (0 = until the source ends)")
    parser.add_argument("--telemetry", help="JSON-lines file, or mavlink:<connection>")
    parser.add_argument("--tilt", type=float, default=0.0, help="camera tilt from straight down, for MAVLink telemetry")
    parser.add_argument("--url", default="http://127.0.0.1:5000")
    parser.add_argument("--api-key", default=os.environ.get("MEDIC_API_KEY"))
    parser.add_argument("--location", default="Drone inspection")
    parser.add_argument("--inspection", type=int, help="add to an existing inspection instead of creating one")
    parser.add_argument("--queue", type=int, default=10, help="most frames allowed to wait (proposed 10)")
    parser.add_argument("--timeout", type=float, default=30.0, help="seconds to wait for the backend per frame")
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--log-dir", default=str(ROOT / "logs"))
    parser.add_argument("--spool", default=str(ROOT / "data" / "spool"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    session = requests.Session()
    if args.api_key:
        session.headers["X-API-Key"] = args.api_key
    health = wait_for_backend(session, args.url, 30)
    print(f"backend ok, detector: {health['detector']['name']} {health['detector'].get('version', '')}")

    if args.inspection:
        inspection_id = args.inspection
    else:
        resp = session.post(f"{args.url}/inspections", json={"location": args.location}, timeout=10)
        resp.raise_for_status()
        inspection_id = resp.json()["id"]
    print(f"inspection {inspection_id}")

    source = (FolderSource(args.source, args.fps, loop=args.loop) if Path(args.source).is_dir()
              else CameraSource(args.source, args.fps))
    telemetry = None
    if args.telemetry and args.telemetry.startswith("mavlink:"):
        telemetry = MavlinkTelemetry(args.telemetry.split(":", 1)[1], tilt_deg=args.tilt)
    elif args.telemetry:
        telemetry = JsonlTelemetry(args.telemetry)
    else:
        print("no telemetry: hazards will be stored without a position or a size")

    stamp = datetime.now().strftime("%Y%m%d")
    log_path = Path(args.log_dir) / f"MEDIC_SG-14_{stamp}_Trial{args.trial:02d}_ProcessingLog.csv"
    runner = OnboardRunner(source, make_sender(session, args.url, inspection_id, args.timeout),
                           telemetry=telemetry, log_path=log_path, spool=Spool(args.spool),
                           queue_size=args.queue)
    signal.signal(signal.SIGINT, lambda *_: runner.stop.set())
    if args.duration:
        threading.Timer(args.duration, runner.stop.set).start()

    summary = runner.run()
    try:
        session.patch(f"{args.url}/inspections/{inspection_id}", json={"status": "complete"}, timeout=10)
    except requests.RequestException:
        pass
    print(json.dumps(summary, indent=2))
    if summary["waiting_in_spool"]:
        print(f"{summary['waiting_in_spool']} frame(s) are waiting in {args.spool} and go out on the next run")
    print(f"dashboard: {args.url}/#/inspection/{inspection_id}")


if __name__ == "__main__":
    main()
