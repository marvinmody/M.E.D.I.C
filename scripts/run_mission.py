"""Fly a simulated inspection mission against a running backend.

    python backend/main.py                 # terminal 1
    python scripts/run_mission.py          # terminal 2

Each frame is uploaded with its telemetry to POST /inspections/<id>/images,
exactly like the companion computer would do. Afterwards the stored hazard
positions are compared with the simulator's ground truth.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import requests  # noqa: E402

from medic.simulation import MissionSimulator, compare_with_truth  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a simulated MEDIC inspection flight.")
    parser.add_argument("--url", default="http://127.0.0.1:5000")
    parser.add_argument("--location", default="Hudson St by Stevens campus, Hoboken (simulated flight)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--length", type=float, default=80.0, help="route length in meters")
    parser.add_argument("--delay", type=float, default=0.3, help="pause between frames (s)")
    parser.add_argument("--no-faults", action="store_true", help="skip the injected blur/GPS faults")
    parser.add_argument("--api-key", default=os.environ.get("MEDIC_API_KEY"))
    args = parser.parse_args()

    session = requests.Session()
    if args.api_key:
        session.headers["X-API-Key"] = args.api_key
    try:
        health = session.get(f"{args.url}/health", timeout=5).json()
    except requests.RequestException:
        sys.exit(f"backend not reachable at {args.url}, start it with: python backend/main.py")
    print(f"backend ok, detector: {health['detector']['name']}")

    resp = session.post(f"{args.url}/inspections", json={"location": args.location}, timeout=10)
    resp.raise_for_status()
    inspection_id = resp.json()["id"]
    print(f"inspection {inspection_id}: {args.location}")

    print("building synthetic road and route ...")
    sim = MissionSimulator(length_m=args.length, seed=args.seed, faults=not args.no_faults)
    print(f"{sim.count} frames, {sim.altitude:.0f} m altitude, {sim.gsd * 100:.2f} cm/px\n")

    for frame in sim.frames():
        ok, buf = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        start = time.perf_counter()
        resp = session.post(f"{args.url}/inspections/{inspection_id}/images",
                            files={"image": (f"frame_{frame.index:03d}.jpg", buf.tobytes(), "image/jpeg")},
                            data=frame.form_fields(), timeout=60)
        ms = (time.perf_counter() - start) * 1000
        if resp.status_code != 201:
            print(f"  frame {frame.index:2d}: upload failed {resp.status_code} {resp.text[:120]}")
            continue
        body = resp.json()
        image = body["image"]
        merged = sum(h["merged"] for h in body["hazards"])
        line = (f"  frame {frame.index:2d}: {len(body['hazards'])} defect(s)"
                f" ({merged} repeat), location {image['location_quality']}, {ms:.0f} ms")
        if image["skipped_reason"]:
            line += f", skipped: {image['skipped_reason']}"
        if frame.note:
            line += f"   <- injected {frame.note}"
        print(line)
        time.sleep(args.delay)

    session.patch(f"{args.url}/inspections/{inspection_id}", json={"status": "complete"}, timeout=10)
    hazards = session.get(f"{args.url}/inspections/{inspection_id}/hazards", timeout=10).json()
    geo = compare_with_truth(sim.ground_truth(), hazards)

    print(f"\n{len(hazards)} hazard(s) stored for {geo['true_defects']} defects placed by the simulator")
    print(f"matched {geo['matched']}, missed {geo['missed']}, "
          f"geolocation error mean {geo['mean_error_m']} m, max {geo['max_error_m']} m (synthetic)")
    print(f"\ndashboard: {args.url}/#/inspection/{inspection_id}")
    print(f"report:    {args.url}/inspections/{inspection_id}/report")


if __name__ == "__main__":
    main()
