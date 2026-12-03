"""Evaluate a detector on a labeled dataset folder (MM-02, MM-03, MM-04).

    python scripts/generate_samples.py --count 100 --out data/generated/eval
    python scripts/evaluate.py --data data/generated/eval
    python scripts/evaluate.py --data data/generated/eval --detector models/medic-v1.pt

The dataset folder is the one generate_samples.py writes (annotations.json
plus images/). Results are printed and saved as JSON using the evidence
naming from Section XV.E, together with the detector identity, thresholds,
dataset checksum and git commit, so a run can be traced and repeated.

Numbers from the synthetic set only show that the code works. They are not
evidence for the 80 % accuracy requirement, which needs the independent
labeled dataset described in Table XXXIV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from medic.camera import CameraModel  # noqa: E402
from medic.detectors import load_detector  # noqa: E402
from medic.detectors.base import apply_confidence_policy  # noqa: E402
from medic.config import CLASSES  # noqa: E402
from medic.metrics import AveragePrecision, Box, Evaluation, describe, group_summary, match  # noqa: E402
from medic.quality import load_image  # noqa: E402
from medic.severity import estimate_severity, grade, measure  # noqa: E402

AP_FLOOR = 0.01  # average precision needs the candidates below the review cut-off too

TARGETS = [  # (summary key, comparison, value, basis)
    ("classification_accuracy", ">=", 0.80, "mandatory, SYS-NFR-1"),
    ("recall", ">=", 0.90, "proposed"),
    ("negative_image_false_positive_rate", "<=", 0.05, "proposed"),
]


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def pct(v) -> str:
    return "  n/a" if v is None else f"{v * 100:5.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a MEDIC detector on a labeled dataset.")
    parser.add_argument("--data", default="data/generated/eval")
    parser.add_argument("--annotations", default="annotations.json",
                        help="labels file inside --data (test_annotations.json for RDD2022)")
    parser.add_argument("--limit", type=int, default=0, help="evaluate an evenly spaced subset")
    parser.add_argument("--condition", help="only images with this condition, e.g. drone")
    parser.add_argument("--detector", default=None, help="'baseline' or a model path")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--include-review", action="store_true",
                        help="count detections flagged for review as positives")
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--save-images", action="store_true")
    args = parser.parse_args()

    data = Path(args.data)
    ann_file = data / args.annotations
    if not ann_file.is_file():
        sys.exit(f"{ann_file} not found, run scripts/generate_samples.py first")
    dataset = json.loads(ann_file.read_text())
    if args.condition:
        dataset["images"] = [i for i in dataset["images"] if args.condition in i["conditions"]]
    if args.limit and len(dataset["images"]) > args.limit:
        step = len(dataset["images"]) / args.limit
        dataset["images"] = [dataset["images"][int(k * step)] for k in range(args.limit)]
    detector = load_detector(args.detector)

    evaluation = Evaluation(iou_threshold=args.iou)
    # only a model can list its low-confidence candidates, the OpenCV detector has none
    low_floor = getattr(detector, "candidates", None)
    average_precision = AveragePrecision() if low_floor else None
    cut = detector.thresholds()
    by_condition = defaultdict(lambda: defaultdict(int))
    latencies = []
    severity_pairs = []
    gsd = dataset.get("gsd_m")

    out_dir = data / "results"
    out_dir.mkdir(exist_ok=True)
    if args.save_images:
        (out_dir / "annotated").mkdir(exist_ok=True)

    for item in dataset["images"]:
        image = load_image(data / item["image"])
        h, w = image.shape[:2]
        start = time.perf_counter()
        if low_floor:
            everything = apply_confidence_policy(low_floor(image, floor=AP_FLOOR), w, h, AP_FLOOR, AP_FLOOR)
        else:
            detections = detector.detect(image)
        latencies.append((time.perf_counter() - start) * 1000)
        gts = [Box(o["label"], tuple(o["bbox"])) for o in item["objects"]]
        if low_floor:
            average_precision.add_image([Box(d.label, d.bbox, d.confidence) for d in everything], gts)
            detections = apply_confidence_policy(everything, w, h, cut["accept"], cut["review"])
        if not args.include_review:
            detections = [d for d in detections if d.status == "accepted"]

        preds = [Box(d.label, d.bbox, d.confidence) for d in detections]
        counts = evaluation.add_image(preds, gts)
        for cond in item["conditions"] or ["plain"]:
            for k, n in counts.items():
                by_condition[cond][k] += n
            by_condition[cond]["images"] += 1

        # severity agreement: reference grade from the true size, estimate
        # from what the detector measured (SG-08)
        if gsd:
            camera = CameraModel(w, h)
            altitude = gsd * camera.focal_x
            pairs, _, _ = match(preds, gts, args.iou, class_aware=True)
            for pi, gi, _ in pairs:
                obj = item["objects"][gi]
                reference = grade(obj["label"], obj["length_px"] * gsd)
                estimate = estimate_severity(obj["label"], measure(detections[pi], camera, altitude)).level
                severity_pairs.append((reference, estimate))

        if args.save_images:
            vis = image.copy()
            for g in gts:
                x1, y1, x2, y2 = map(int, g.bbox)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
            for p in preds:
                x1, y1, x2, y2 = map(int, p.bbox)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(vis, f"{p.label} {p.confidence:.2f}", (x1, max(14, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(out_dir / "annotated" / Path(item["image"]).name), vis)

    summary = evaluation.summary()
    conditions = {cond: {"images": c["images"], **group_summary(c)} for cond, c in sorted(by_condition.items())}
    severity_agreement = (sum(a == b for a, b in severity_pairs) / len(severity_pairs)
                          if severity_pairs else None)
    timing = describe(latencies)
    ap = average_precision.summary() if average_precision else None

    # ---- print
    source = dataset.get("source", "unknown")
    print(f"\nDetector: {detector.info()}")
    print(f"Dataset:  {data} ({summary['images']} images, source: {source})")
    if source == "synthetic":
        print("NOTE: synthetic data, this checks the software only and is not MM-02 evidence.")
    print(f"\n  classification accuracy  {pct(summary['classification_accuracy'])}"
          f"   ({summary['matched_detections']} matched detections)")
    print(f"  precision                {pct(summary['precision'])}")
    print(f"  recall                   {pct(summary['recall'])}")
    print(f"  F1                       {pct(summary['f1'])}")
    if ap:
        print(f"  mAP@0.5                  {pct(ap['map50'])}")
        print(f"  mAP@0.5:0.95             {pct(ap['map50_95'])}")
    print(f"  negative image FP rate   {pct(summary['negative_image_false_positive_rate'])}"
          f"   ({summary['negative_images']} defect-free images)")
    print(f"  identification rate      {pct(summary['identification_rate'])}")
    print(f"  severity agreement       {pct(severity_agreement)}   ({len(severity_pairs)} pairs)")
    print(f"  mean IoU of matches      {pct(summary['mean_iou'])}")
    print(f"  latency per frame        {timing['mean']:.0f} ms mean, {timing['p95']:.0f} ms p95")

    print("\n  per class      GT    TP    FP    FN  precision  recall")
    for c, v in summary["per_class"].items():
        print(f"  {c:10s} {v['ground_truth']:6d} {v['tp']:5d} {v['fp']:5d} {v['fn']:5d}"
              f"     {pct(v['precision'])}  {pct(v['recall'])}")

    print("\n  confusion (rows actual, cols predicted)")
    labels = summary["confusion_matrix"]["labels"]
    print("  " + " " * 12 + "".join(f"{lab:>12s}" for lab in labels))
    for lab, row in zip(labels, summary["confusion_matrix"]["rows_actual_cols_predicted"]):
        print(f"  {lab:12s}" + "".join(f"{v:12d}" for v in row))

    print("\n  by condition   images  precision  recall" + "".join(f"   {c + ' recall':>19s}" for c in CLASSES))
    for cond, v in conditions.items():
        per_class = "".join(f"   {pct(v['per_class'][c]['recall']) + ' of ' + str(v['per_class'][c]['ground_truth']):>19s}"
                            for c in CLASSES)
        print(f"  {cond:16s} {v['images']:4d}     {pct(v['precision'])}  {pct(v['recall'])}{per_class}")

    print("\n  targets")
    for key, op, target, basis in TARGETS:
        value = summary[key]
        ok = value is not None and (value >= target if op == ">=" else value <= target)
        print(f"  {key:36s} {pct(value)} {op} {target * 100:.0f}%  "
              f"{'meets target' if ok else 'below target'} ({basis})")
    if summary["recall"] is not None and summary["recall"] < 0.5:
        print("  NOTE: classification accuracy only covers detections that matched a real defect. "
              f"With recall at {summary['recall'] * 100:.0f}% it says very little on its own.")

    # ---- save
    stamp = datetime.now().strftime("%Y%m%d")
    tag = f"_{args.condition}" if args.condition else ""
    out_file = out_dir / f"MEDIC_MM-02_{stamp}_Trial{args.trial:02d}_{detector.info()['name']}{tag}_Evaluation.json"
    manifest = data / "manifest.csv"
    out_file.write_text(json.dumps({
        "created": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "detector": detector.info(),
        "thresholds": {**detector.thresholds(), "iou": args.iou, "include_review": args.include_review},
        "dataset": {"path": str(data), "source": source, "images": len(dataset["images"]),
                    "condition": args.condition,
                    "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()
                    if manifest.is_file() else None},
        "summary": summary,
        "average_precision": ap,
        "severity_agreement": severity_agreement,
        "by_condition": conditions,
        "latency_ms": timing,
    }, indent=2))
    print(f"\nsaved {out_file}")


if __name__ == "__main__":
    main()
