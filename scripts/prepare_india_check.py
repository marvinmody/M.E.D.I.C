"""Build the India check: photos no model of ours was trained on, to test a new model with.

    python scripts/prepare_india_check.py
    python scripts/evaluate.py --data data/india_check --annotations test_annotations.json

RoadAb-India 2026 has 2,074 phone and dashboard photos of Indian streets in
six classes. We do not train on it: we have drawn and looked at the labels
of only 60 of its photos (all but two pothole boxes were on a pothole). Its
JPEG and PNG photos that have a pothole box, 438 photos with 625 potholes,
are one more test of a model, next to the test photos of our own sets.

When reading a result:

    Only pothole and crack boxes are kept. A manhole, a patch failure and a
    "surface depression" have no class of ours, so their 358 boxes are left
    out. A hole the model reports on a labeled surface depression then
    counts as a false alarm, and precision reads lower than it is. Use the
    pothole recall, and precision only to compare two models.

    None of these photos has a crack box, so every crack the model reports
    counts as a false alarm.

    315 photos in the archive are HEIC files, which OpenCV does not read.
    The 12 of them that have a pothole box are skipped.

    Photos longer than 1920 px on a side are made smaller. The phone
    originals are up to 4,624 px wide and the detector works at 640.

Output in data/india_check/ (gitignored):
    images/test/            the photos, named roadab_<original name>.jpg
    test_annotations.json   in evaluate.py format
    ATTRIBUTION.txt
The download is 3 GB. It is kept in data/downloads/roadab_india/ and is not
fetched twice.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from prepare_extra_datasets import IMAGE_TYPES, box_of, download  # noqa: E402

RECORD = "https://zenodo.org/api/records/21701636/files/"
ARCHIVES = {
    "photos": {"file": "roadab_india_2026_images.zip",
               "url": RECORD + "roadab_india_2026_images.zip/content",
               "md5": "c6ef9f0bb78b9ce033d3962e774fdb08"},
    "labels": {"file": "roadab_india_2026_annotations.zip",
               "url": RECORD + "roadab_india_2026_annotations.zip/content",
               "md5": "dc14e701d96c8b751a1f1aaf62f8ab85"},
}
LICENSE = "CC BY 4.0"
CREDIT = ("RoadAb-India 2026: A Multi-Layer Road Abnormality Dataset with Object Annotations, Severity Labels,\n"
          "and Geospatial Context.\n"
          "Puneet, Saransh Saini, Prathamesh Pise, Sathishkumar Veerappampalayam Easwaramoorthy,\n"
          "Neelesh Shankar Upadhye (Indian Institute of Technology Madras, Sunway University).\n"
          "Zenodo, v1.0.0, 2026. https://doi.org/10.5281/zenodo.21701636")
CHANGES = ("only the JPEG and PNG photos with a pothole box, made smaller to 1920 px on the longer side, "
           "pothole and crack boxes only. Used for testing only")
# Class numbers in the label files. The others have no class of ours:
# 1 manhole, 2 miscellaneous, 4 road patch failure, 5 surface depression.
CLASSES = {0: "crack", 3: "pothole"}
LONGEST_SIDE = 1920


def objects_of(rows: list[list[str]], width: int, height: int) -> tuple[list[dict], int]:
    """One photo's pothole and crack boxes as evaluate.py reads them, and how many other boxes it has."""
    objects, others = [], 0
    for row in rows:
        label = CLASSES.get(int(row[0]))
        if label is None:
            others += 1
            continue
        box = [round(v, 1) for v in box_of(row[1:5], width, height)]
        objects.append({"label": label, "subtype": label, "bbox": box,
                        "length_px": round(max(box[2] - box[0], box[3] - box[1]), 1)})
    return objects, others


def no_longer_than(image: np.ndarray, side: int = LONGEST_SIDE) -> np.ndarray:
    """The photo, made smaller if its longer side is over the limit."""
    h, w = image.shape[:2]
    if max(h, w) <= side:
        return image
    s = side / max(h, w)
    return cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def build(photos_zip: Path, labels_zip: Path, out: Path) -> Counter:
    """Write the check set from the two archives. Returns counts of what was kept and what was not."""
    counts: Counter = Counter()
    shutil.rmtree(out / "images" / "test", ignore_errors=True)
    (out / "images" / "test").mkdir(parents=True)
    records = []
    with zipfile.ZipFile(photos_zip) as photos, zipfile.ZipFile(labels_zip) as labels:
        rows = {PurePosixPath(member.filename).stem:
                [line.split() for line in labels.read(member).decode().splitlines() if line.strip()]
                for member in labels.infolist() if member.filename.endswith(".txt")}
        members = {PurePosixPath(member.filename).stem: member for member in photos.infolist()
                   if PurePosixPath(member.filename).suffix.lower() in IMAGE_TYPES}
        for key in sorted(rows):
            if not any(CLASSES.get(int(row[0])) == "pothole" for row in rows[key]):
                continue
            if key not in members:
                counts["pothole photos skipped, not a JPEG or PNG"] += 1
                continue
            image = cv2.imdecode(np.frombuffer(photos.read(members[key]), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                counts["pothole photos skipped, could not be read"] += 1
                continue
            image = no_longer_than(image)
            h, w = image.shape[:2]
            name = "roadab_" + re.sub(r"[^A-Za-z0-9_-]+", "_", key) + ".jpg"
            encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
            (out / "images" / "test" / name).write_bytes(encoded.tobytes())
            objects, others = objects_of(rows[key], w, h)
            counts["photos"] += 1
            counts["other boxes left out"] += others
            for obj in objects:
                counts[obj["label"] + "s"] += 1
            records.append({"image": f"images/test/{name}", "conditions": ["roadab"], "objects": objects})

    (out / "test_annotations.json").write_text(json.dumps({
        "source": "RoadAb-India 2026, photos with a pothole box (not part of our datasets, extra check)",
        "license": LICENSE,
        "gsd_m": None,
        "classes": ["pothole", "crack"],
        "images": records,
    }, indent=1))
    (out / "ATTRIBUTION.txt").write_text(f"roadab_india\n{CREDIT}\nLicense: {LICENSE}.\nChanges: {CHANGES}.\n")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the India check set for MEDIC.")
    parser.add_argument("--out", default=str(ROOT / "data" / "india_check"))
    parser.add_argument("--downloads", default=str(ROOT / "data" / "downloads"))
    args = parser.parse_args()

    folder = Path(args.downloads) / "roadab_india"
    archives = {kind: download("roadab_india", source, folder) for kind, source in ARCHIVES.items()}
    counts = build(archives["photos"], archives["labels"], Path(args.out))
    for line, count in sorted(counts.items()):
        print(f"  {line}: {count}")
    print(f"ready: {Path(args.out) / 'test_annotations.json'}")


if __name__ == "__main__":
    main()
