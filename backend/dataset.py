"""Turn reviewed inspections into a labeled dataset.

Every photo the system analyzed is in the database with the boxes it found
and what an operator decided about each hazard. That is training data:

    confirmed hazard   its sightings become labels
    dismissed hazard   its sightings are left out, the detector was wrong
    not reviewed yet   the photo waits, unless include_unreviewed is set

A photo is only exported when every box in it has a verdict, so nothing half
checked ends up in a training set. Photos where every box was dismissed are
exported with no labels. Those are the false alarms the next model should
learn from.

The output folder uses the same YOLO layout as the RDD2022 and synthetic
sets, so scripts/train_yolo.py and scripts/evaluate.py read it directly.
Defects the detector missed are not in the database, so they are not in the
export either. Those still have to be drawn in a labeling tool.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from backend.database import connect

CLASSES = ("crack", "pothole")
PENDING = ("unreviewed", "needs_review")


def _fraction(text: str, seed: int) -> float:
    """A stable number in [0, 1) for a string. The same photo lands in the
    same split every time the export runs."""
    digest = hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()
    return int(digest[:8], 16) / 0x100000000


def collect(db_path, include_unreviewed: bool = False, include_empty: bool = False) -> dict:
    """Decide what happens to every stored photo. Returns the photos to
    export and a count of why the others were left out."""
    with connect(db_path) as conn:
        images = [dict(r) for r in conn.execute(
            """SELECT m.*, i.uuid AS inspection_uuid, i.location AS inspection_location
               FROM images m JOIN inspections i ON i.id = m.inspection_id ORDER BY m.id""")]
        boxes: dict[int, list[dict]] = {}
        for r in conn.execute(
                """SELECT d.image_id, d.category, d.bbox, d.confidence, h.review_status
                   FROM detections d LEFT JOIN hazards h ON h.id = d.hazard_id ORDER BY d.id"""):
            boxes.setdefault(r["image_id"], []).append(dict(r))

    chosen, left_out = [], Counter()
    for image in images:
        if image["skipped_reason"]:
            left_out["set aside by the quality check"] += 1
            continue
        found = [b for b in boxes.get(image["id"], []) if b["category"] in CLASSES]
        pending = [b for b in found if b["review_status"] in PENDING or b["review_status"] is None]
        if pending and not include_unreviewed:
            left_out["waiting for review"] += 1
            continue
        labels = [b for b in found if b["review_status"] == "confirmed"] + (pending if include_unreviewed else [])
        dismissed = sum(b["review_status"] == "dismissed" for b in found)
        if not labels and not dismissed and not include_empty:
            left_out["nothing detected, not checked by a person"] += 1
            continue
        chosen.append({**image,
                       "labels": [{"category": b["category"], "bbox": json.loads(b["bbox"]),
                                   "reviewed": b["review_status"] == "confirmed"} for b in labels],
                       "dismissed": dismissed})
    return {"images": chosen, "left_out": dict(left_out)}


def export_dataset(db_path, upload_dir, out_dir, val_fraction: float = 0.2, seed: int = 0,
                   include_unreviewed: bool = False, include_empty: bool = False) -> dict:
    """Write images/, labels/, data.yaml, annotations.json and manifest.csv
    to out_dir and return a summary of what went in."""
    picked = collect(db_path, include_unreviewed, include_empty)
    images = picked["images"]
    out = Path(out_dir)

    # Photos from one flight overlap, so the same defect shows up in several
    # of them. Whole inspections go to one side of the split to keep the
    # validation photos independent. With a single inspection that is not
    # possible and the split falls back to single photos.
    by_inspection = len({i["inspection_uuid"] for i in images}) > 1
    for image in images:
        key = image["inspection_uuid"] if by_inspection else image["uuid"]
        image["split"] = "val" if _fraction(key, seed) < val_fraction else "train"
    if by_inspection and len({i["split"] for i in images}) < 2:
        by_inspection = False
        for image in images:
            image["split"] = "val" if _fraction(image["uuid"], seed) < val_fraction else "train"

    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest, records, counts, missing = [], [], Counter(), 0
    for image in images:
        source = Path(upload_dir) / str(image["inspection_id"]) / image["stored_name"]
        if not source.is_file() or not image["width"] or not image["height"]:
            missing += 1
            continue
        name = f"{image['uuid']}{source.suffix.lower()}"
        split, w, h = image["split"], image["width"], image["height"]
        shutil.copy2(source, out / "images" / split / name)

        lines, objects = [], []
        for label in image["labels"]:
            x1, y1, x2, y2 = label["bbox"]
            x1, x2 = max(0.0, min(x1, x2)), min(float(w), max(x1, x2))
            y1, y2 = max(0.0, min(y1, y2)), min(float(h), max(y1, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            lines.append(f"{CLASSES.index(label['category'])} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            objects.append({"label": label["category"], "bbox": [round(v, 1) for v in (x1, y1, x2, y2)],
                            "length_px": round(max(x2 - x1, y2 - y1), 1)})
            counts[label["category"]] += 1
        (out / "labels" / split / f"{image['uuid']}.txt").write_text("\n".join(lines))
        counts[f"{split} photos"] += 1
        if not objects:
            counts["photos with no defects"] += 1

        records.append({"image": f"images/{split}/{name}",
                        "conditions": [split] + ([] if objects else ["defect_free"]),
                        "objects": objects})
        manifest.append([f"images/{split}/{name}", split, image["sha256"], image["inspection_uuid"],
                         image["inspection_location"], image["captured_at"], image["latitude"],
                         image["longitude"], image["altitude_m"], image["detector"], len(objects),
                         image["dismissed"], sum(not label["reviewed"] for label in image["labels"])])

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    (out / "annotations.json").write_text(json.dumps({
        "source": "MEDIC reviewed inspections",
        "gsd_m": None,
        "classes": list(CLASSES),
        "images": records,
    }, indent=1))
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "split", "sha256", "inspection_uuid", "location", "captured_at",
                         "latitude", "longitude", "altitude_m", "detector", "labels",
                         "dismissed_boxes", "unreviewed_labels"])
        writer.writerows(manifest)

    return {
        "out": str(out),
        "photos": len(records),
        "train": counts["train photos"],
        "val": counts["val photos"],
        "labels": {c: counts[c] for c in CLASSES},
        "photos_with_no_defects": counts["photos with no defects"],
        "split_by": "inspection" if by_inspection else "photo",
        "left_out": {**picked["left_out"], **({"file missing on disk": missing} if missing else {})},
        "includes_unreviewed": include_unreviewed,
    }
