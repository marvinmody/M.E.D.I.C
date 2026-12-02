"""Upload real road photos from the RDD2022 test split into a running backend.

    python scripts/prepare_rdd2022.py           # once, downloads the data
    python scripts/load_real_samples.py         # needs python backend/main.py running

Creates an inspection and uploads photos the model never saw in training
(the test split), by default from the China_Drone subset because those are
shot from a drone like ours. RDD2022 has no GPS or altitude, so the hazards
are stored without a location and their size can't be measured. The point
is to show detection on real pavement.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload real RDD2022 test photos to MEDIC.")
    parser.add_argument("--url", default="http://127.0.0.1:5000")
    parser.add_argument("--data", default=str(ROOT / "data" / "rdd2022"))
    parser.add_argument("--condition", default="drone", help="drone, Japan, India, United_States, ...")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--with-damage", action="store_true", default=True,
                        help="only pick photos that have labeled damage (default)")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--api-key", default=os.environ.get("MEDIC_API_KEY"))
    args = parser.parse_args()

    ann = Path(args.data) / "test_annotations.json"
    if not ann.is_file():
        sys.exit(f"{ann} not found, run scripts/prepare_rdd2022.py first")
    images = [i for i in json.loads(ann.read_text())["images"] if args.condition in i["conditions"]]
    if args.with_damage:
        images = [i for i in images if i["objects"]]
    picks = random.Random(args.seed).sample(images, min(args.count, len(images)))

    session = requests.Session()
    if args.api_key:
        session.headers["X-API-Key"] = args.api_key
    health = session.get(f"{args.url}/health", timeout=5).json()
    print(f"backend detector: {health['detector']['name']} {health['detector'].get('version', '')}")

    location = f"Real road photos, RDD2022 {args.condition} test set (no GPS)"
    iid = session.post(f"{args.url}/inspections", json={
        "location": location,
        "notes": "Real images from the RDD2022 dataset (Arya et al., CC BY-SA 4.0), not used in training. "
                 "No GPS or altitude, so hazards have no map position and no measured size.",
    }, timeout=10).json()["id"]

    for item in picks:
        path = Path(args.data) / item["image"]
        labeled = ", ".join(sorted(o["subtype"] for o in item["objects"])) or "no damage"
        resp = session.post(f"{args.url}/inspections/{iid}/images",
                            files={"image": (path.name, path.read_bytes(), "image/jpeg")}, timeout=60)
        resp.raise_for_status()
        found = [f"{h['category']} {h['confidence']:.2f}" for h in resp.json()["hazards"]]
        print(f"  {path.name}: labeled [{labeled}] -> detected [{', '.join(found) or 'nothing'}]")

    session.patch(f"{args.url}/inspections/{iid}", json={"status": "complete"}, timeout=10)
    print(f"\ndashboard: {args.url}/#/inspection/{iid}")


if __name__ == "__main__":
    main()
