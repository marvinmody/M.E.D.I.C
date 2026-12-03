"""Export reviewed photos from the database as a labeled dataset.

    python scripts/export_dataset.py                       # data/collected/<today>
    python scripts/export_dataset.py --include-unreviewed  # also use boxes nobody has checked

Confirm or dismiss hazards in the dashboard first. Confirmed ones become
labels, dismissed ones are left out, and a photo with a hazard nobody has
looked at yet is skipped. The folder can go straight into training:

    python scripts/train_yolo.py --data data/collected/<today>/data.yaml \
        --base models/medic-yolov8n-v4.pt --epochs 30

It also works as a test set for scripts/evaluate.py (annotations.json).
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.dataset import export_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Export reviewed MEDIC photos as a YOLO dataset.")
    parser.add_argument("--db", default=str(ROOT / "backend" / "medic.db"))
    parser.add_argument("--uploads", default=str(ROOT / "backend" / "uploads"))
    parser.add_argument("--out", default=str(ROOT / "data" / "collected" / date.today().isoformat()))
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include-unreviewed", action="store_true",
                        help="treat boxes nobody has reviewed as labels (noisier)")
    parser.add_argument("--include-empty", action="store_true",
                        help="include photos where nothing was detected as defect-free examples")
    args = parser.parse_args()

    if not Path(args.db).is_file():
        sys.exit(f"{args.db} not found")
    summary = export_dataset(args.db, args.uploads, args.out, args.val_fraction, args.seed,
                             args.include_unreviewed, args.include_empty)

    print(f"{summary['photos']} photos exported to {summary['out']}")
    print(f"  train {summary['train']}, val {summary['val']} (split by {summary['split_by']})")
    print("  labels: " + ", ".join(f"{n} {c}" for c, n in summary["labels"].items()))
    print(f"  photos with no defects: {summary['photos_with_no_defects']}")
    for reason, n in summary["left_out"].items():
        print(f"  left out, {reason}: {n}")
    if not summary["photos"]:
        print("\nNothing to export yet. Confirm or dismiss hazards in the dashboard first.")
    elif not summary["val"] or not summary["train"]:
        print("\nOne side of the split is empty. Review more photos before training on this.")


if __name__ == "__main__":
    main()
