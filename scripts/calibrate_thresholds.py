"""Choose a model's confidence cut-offs from validation photos.

    python scripts/calibrate_thresholds.py --model models/medic-yolov8n-v4.pt --data data/rdd2022
    python scripts/calibrate_thresholds.py --model models/medic-yolov8n-v4.pt --data data/rdd2022 data/extra
    python scripts/calibrate_thresholds.py --model models/medic-yolov8n-v4.pt --data data/rdd2022 data/extra --write

The fixed 0.50 / 0.30 values in medic/config.py were a first guess. This
runs the model once over the validation split at a low floor, then reads off
precision, recall and the false alarm rate at every cut-off:

    accept   lowest cut-off where reported detections are right at least
             --min-precision of the time and at most --max-clean-fp of the
             defect-free photos get a false alarm
    review   the cut-off with the best F1 below that

With --write the two values go into the JSON file next to the weights, and
the detector uses them from then on. Always choose them on the validation
split and report results on the test split, never the other way around.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from medic.detectors.base import apply_confidence_policy  # noqa: E402
from medic.detectors.yolo import YoloDetector, map_class  # noqa: E402
from medic.metrics import Box, ThresholdSweep, choose_thresholds  # noqa: E402
from medic.quality import load_image  # noqa: E402

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp")


def class_names(data_dir: Path) -> dict[int, str | None]:
    """Class index -> MEDIC class, read from the names block of data.yaml."""
    names, inside = {}, False
    for line in (data_dir / "data.yaml").read_text().splitlines():
        if line.strip().startswith("names:"):
            inside = True
        elif inside and ":" in line and line.startswith((" ", "\t")):
            index, name = line.split(":", 1)
            names[int(index)] = map_class(name.strip().strip("'\""))
        elif inside and line.strip():
            break
    if not names:
        sys.exit(f"no class names found in {data_dir / 'data.yaml'}")
    return names


def read_labels(path: Path, names: dict, width: int, height: int) -> list[Box]:
    boxes = []
    if not path.is_file():
        return boxes
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        label = names.get(int(parts[0]))
        if label is None:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:5])
        boxes.append(Box(label, ((cx - w / 2) * width, (cy - h / 2) * height,
                                 (cx + w / 2) * width, (cy + h / 2) * height)))
    return boxes


def pct(v) -> str:
    return "  n/a" if v is None else f"{v * 100:5.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose confidence cut-offs for a MEDIC model.")
    parser.add_argument("--model", required=True, help="path to the .pt weights")
    parser.add_argument("--data", required=True, nargs="+",
                        help="dataset folder in YOLO layout (with data.yaml), or several to use together")
    parser.add_argument("--split", default="valid", help="folder under images/ and labels/ (valid or val)")
    parser.add_argument("--limit", type=int, default=0, help="use an evenly spaced subset")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--floor", type=float, default=0.05, help="lowest confidence looked at")
    parser.add_argument("--min-precision", type=float, default=0.80)
    parser.add_argument("--max-clean-fp", type=float, default=0.05,
                        help="most defect-free photos allowed a false alarm (proposed 5%% target)")
    parser.add_argument("--write", action="store_true", help="save the result next to the weights")
    args = parser.parse_args()

    folders = [Path(d) for d in args.data]
    names = class_names(folders[0])
    images = []
    for data in folders:
        image_dir = data / "images" / args.split
        if not image_dir.is_dir():
            sys.exit(f"{image_dir} not found")
        if class_names(data) != names:
            sys.exit(f"{data} and {folders[0]} do not have the same classes")
        images += sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if args.limit and len(images) > args.limit:
        step = len(images) / args.limit
        images = [images[int(k * step)] for k in range(args.limit)]

    detector = YoloDetector(args.model)
    sweep = ThresholdSweep(iou_threshold=args.iou)
    for n, path in enumerate(images, 1):
        image = load_image(path)
        h, w = image.shape[:2]
        # same clean-up as live detection (bad boxes dropped, overlaps merged), just no cut-off yet
        found = apply_confidence_policy(detector.candidates(image, floor=args.floor), w, h,
                                        accept=args.floor, review=args.floor)
        preds = [Box(d.label, d.bbox, d.confidence) for d in found]
        labels = path.parent.parent.parent / "labels" / args.split / f"{path.stem}.txt"
        sweep.add_image(preds, read_labels(labels, names, w, h))
        if n % 500 == 0:
            print(f"  {n}/{len(images)}", flush=True)

    rows = sweep.rows(start=args.floor)
    chosen = choose_thresholds(rows, args.min_precision, args.max_clean_fp)

    print(f"\nModel:   {detector.info()['weights']} on {detector.device}")
    chosen_on = " + ".join(f"{d.name}/{args.split}" for d in folders)
    print(f"Dataset: {chosen_on} ({sweep.images} photos, {sweep.ground_truth} labeled defects, "
          f"{len(sweep.clean_peaks)} defect-free)")
    print("\n  cut-off  precision  recall     F1   false alarms on clean photos")
    for row in rows:
        t = row["threshold"]
        shown = abs(t * 20 - round(t * 20)) < 1e-6 or t in (chosen["accept"], chosen["review"])
        if shown:
            mark = "  <- accept" if t == chosen["accept"] else "  <- review" if t == chosen["review"] else ""
            print(f"   {t:.2f}     {pct(row['precision'])}   {pct(row['recall'])}  {pct(row['f1'])}"
                  f"     {pct(row['clean_image_fp_rate'])}{mark}")

    print(f"\naccept {chosen['accept']:.2f}, review {chosen['review']:.2f}")
    if not chosen["limits_met"]:
        print("No cut-off meets both limits. The accept value is the most precise one available, "
              "so treat this model as not ready.")

    record = {"accept": chosen["accept"], "review": chosen["review"], "rule": chosen["rule"],
              "limits_met": chosen["limits_met"],
              "chosen_on": chosen_on, "photos": sweep.images, "iou": args.iou,
              "at_accept": {k: chosen["at_accept"][k] for k in ("precision", "recall", "f1", "clean_image_fp_rate")},
              "at_review": {k: chosen["at_review"][k] for k in ("precision", "recall", "f1", "clean_image_fp_rate")},
              "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    sidecar = Path(args.model).with_suffix(".json")
    if args.write:
        existing = json.loads(sidecar.read_text()) if sidecar.is_file() else {"name": Path(args.model).stem}
        existing["thresholds"] = record
        sidecar.write_text(json.dumps(existing, indent=2))
        print(f"saved to {sidecar}. The detector uses these from the next start.")
    else:
        print(f"Run again with --write to save them to {sidecar.name}, or set "
              f"MEDIC_CONF_ACCEPT={chosen['accept']:.2f} MEDIC_CONF_REVIEW={chosen['review']:.2f}.")


if __name__ == "__main__":
    main()
