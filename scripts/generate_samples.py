"""Generate a labeled synthetic road dataset.

Writes images/, labels/ (YOLO txt), annotations.json, manifest.csv and a
data.yaml. The folder layout is the one Ultralytics expects, so the same
output can be used to smoke test YOLO training before real data exists.

    python scripts/generate_samples.py --count 60 --out data/generated/eval
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from medic.config import CLASSES  # noqa: E402
from medic.synthetic import generate_sample  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic road images with labels.")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--out", default="data/generated/eval")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--size", default="1280x720", help="WIDTHxHEIGHT")
    parser.add_argument("--gsd", type=float, default=0.006,
                        help="meters per pixel the scenes are meant to represent")
    args = parser.parse_args()

    width, height = (int(v) for v in args.size.lower().split("x"))
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    records = []
    manifest = []
    totals = Counter()
    for i in range(args.count):
        scene = generate_sample(rng, (width, height))
        name = f"road_{i:04d}"
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), scene.image,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        yolo_lines = [a.to_yolo(width, height) for a in scene.annotations]
        (out / "labels" / f"{name}.txt").write_text("\n".join(yolo_lines))

        counts = Counter(a.label for a in scene.annotations)
        totals.update(counts)
        totals["images"] += 1
        totals["defect_free"] += int(not scene.annotations)
        records.append({
            "image": f"images/{name}.jpg",
            "conditions": scene.conditions,
            "objects": [a.to_dict() for a in scene.annotations],
        })
        manifest.append([f"images/{name}.jpg", "synthetic", "synthetic-v1", "test",
                         counts["pothole"], counts["crack"], ";".join(scene.conditions)])

    (out / "annotations.json").write_text(json.dumps({
        "source": "synthetic",
        "generator": "medic.synthetic.generate_sample",
        "seed": args.seed,
        "size": [width, height],
        "gsd_m": args.gsd,
        "classes": list(CLASSES),
        "images": records,
    }, indent=2))

    with open(out / "manifest.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "origin", "annotation_version", "partition",
                         "potholes", "cracks", "conditions"])
        writer.writerows(manifest)

    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images\nval: images\nnames:\n{names}\n")

    print(f"wrote {totals['images']} images to {out}")
    print(f"  potholes: {totals['pothole']}  cracks: {totals['crack']}  "
          f"defect free images: {totals['defect_free']}")


if __name__ == "__main__":
    main()
