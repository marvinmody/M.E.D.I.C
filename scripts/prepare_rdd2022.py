"""Download the real RDD2022 road damage dataset and lay it out for MEDIC.

    python scripts/prepare_rdd2022.py                          # every country except Norway
    python scripts/prepare_rdd2022.py --countries China_Drone United_States Czech

RDD2022 (Arya et al., University of Tokyo, CC BY-SA 4.0) has about 38,000
labeled street photos from six countries, with longitudinal, transverse and
alligator cracks and potholes. It also has a China_Drone subset shot from a
drone looking down, which is the closest public match to our camera. We use
the YOLO export at huggingface.co/datasets/dronefreak/RDD2022. Norway is
skipped by default because its photos are about 1 MB each and make up
80 % of the download.

Output in data/rdd2022/ (gitignored):
    images/{train,valid,test}/   photos
    labels/{train,valid,test}/   YOLO labels, 4 classes
    data.yaml                    for scripts/train_yolo.py
    test_annotations.json        test split in evaluate.py format, crack types merged
    manifest.csv                 every image with its country, split and license
    ATTRIBUTION.txt
Running it again skips files that are already downloaded.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import requests  # noqa: E402

REPO = "dronefreak/RDD2022"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main/"
FILES = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
SHARDS = {"train": 9, "valid": 2, "test": 2}
NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
MEDIC_CLASS = {"longitudinal_crack": "crack", "transverse_crack": "crack",
               "alligator_crack": "crack", "pothole": "pothole"}
ATTRIBUTION = """RDD2022: A multi-national image dataset for automatic Road Damage Detection.
Deeksha Arya, Hiroya Maeda, Sanjay Kumar Ghosh, Durga Toshniwal, Yoshihide Sekimoto.
arXiv:2209.08538, 2022. https://github.com/sekilab/RoadDamageDetector
License: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0).
Downloaded from the YOLO export at https://huggingface.co/datasets/dronefreak/RDD2022
Models trained on this data should credit the authors above.
"""


def image_size(path: Path) -> tuple[int, int]:
    """(width, height). Pillow only reads the header, cv2 decodes the whole file."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except ImportError:
        img = cv2.imread(str(path))
        return img.shape[1], img.shape[0]


def country_of(name: str) -> str:
    return name.rsplit("_", 1)[0]


def list_images(session, split: str):
    """All image paths in a split, following the API's pagination."""
    out = []
    for s in range(SHARDS[split]):
        url = API + f"data/images/{split}/shard_{s:03d}"
        while url:
            r = session.get(url, timeout=60)
            r.raise_for_status()
            out += [(f["path"], f["size"]) for f in r.json() if f["path"].endswith(".jpg")]
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", ""))
            url = m.group(1) if m else None
    return out


def load_metadata(session, split: str) -> dict:
    """file name -> objects ({"bbox": [[x, y, w, h], ...], "category": [...]})."""
    meta = {}
    for s in range(SHARDS[split]):
        r = session.get(FILES + f"data/images/{split}/shard_{s:03d}/metadata.jsonl", timeout=120)
        r.raise_for_status()
        for line in r.text.splitlines():
            if line.strip():
                row = json.loads(line)
                meta[row["file_name"]] = row.get("objects") or {"bbox": [], "category": []}
    return meta


def download(session, remote: str, target: Path, size: int) -> bool:
    if target.is_file() and target.stat().st_size == size:
        return False
    for attempt in range(6):
        try:
            r = session.get(FILES + remote, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("Retry-After", 2 ** attempt * 5))
                time.sleep(min(wait, 120))
                continue
            r.raise_for_status()
            tmp = target.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.replace(target)
            return True
        except requests.RequestException:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"could not download {remote}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare RDD2022 for MEDIC.")
    parser.add_argument("--out", default=str(ROOT / "data" / "rdd2022"))
    parser.add_argument("--countries", nargs="*", help="only these (e.g. China_Drone Japan)")
    parser.add_argument("--exclude", nargs="*", default=["Norway"])
    parser.add_argument("--limit", type=int, default=0, help="max images per split (random sample)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out)
    session = requests.Session()
    session.headers["User-Agent"] = "medic-dataset-prep/0.1"
    manifest = []
    totals = Counter()

    for split in SHARDS:
        files = list_images(session, split)
        files = [(p, s) for p, s in files
                 if (not args.countries or country_of(Path(p).name) in args.countries)
                 and country_of(Path(p).name) not in (args.exclude or [])]
        if args.limit and len(files) > args.limit:
            files = random.Random(args.seed).sample(files, args.limit)
        meta = load_metadata(session, split)
        img_dir, lbl_dir = out / "images" / split, out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        print(f"{split}: {len(files)} images, {sum(s for _, s in files) / 1e9:.2f} GB")

        done = fetched = 0
        with ThreadPoolExecutor(args.workers) as pool:
            jobs = {pool.submit(download, session, p, img_dir / Path(p).name, s): p for p, s in files}
            for job in as_completed(jobs):
                fetched += job.result()
                done += 1
                if done % 1000 == 0 or done == len(files):
                    print(f"  {done}/{len(files)} ({fetched} downloaded this run)", flush=True)

        test_records = []
        for remote, _ in sorted(files):
            name = Path(remote).name
            w, h = image_size(img_dir / name)
            objs = meta.get(name, {"bbox": [], "category": []})
            lines, objects = [], []
            for (x, y, bw, bh), cat in zip(objs["bbox"], objs["category"]):
                if cat not in NAMES or bw <= 0 or bh <= 0:
                    continue
                x1, y1 = max(0.0, x), max(0.0, y)
                x2, y2 = min(float(w), x + bw), min(float(h), y + bh)
                if x2 <= x1 or y2 <= y1:
                    continue
                lines.append(f"{NAMES.index(cat)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                             f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
                objects.append({"label": MEDIC_CLASS[cat], "subtype": cat,
                                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                                "length_px": round(max(x2 - x1, y2 - y1), 1)})
                totals[f"{split}:{cat}"] += 1
            (lbl_dir / name.replace(".jpg", ".txt")).write_text("\n".join(lines))
            country = country_of(name)
            conditions = [country] + (["drone"] if country == "China_Drone" else []) + \
                         ([] if objects else ["defect_free"])
            manifest.append([f"images/{split}/{name}", f"RDD2022/{country}", "CC BY-SA 4.0", split,
                             sum(o["label"] == "pothole" for o in objects),
                             sum(o["label"] == "crack" for o in objects), ";".join(conditions)])
            if split == "test":
                test_records.append({"image": f"images/test/{name}", "conditions": conditions,
                                     "objects": objects})
        if split == "test":
            (out / "test_annotations.json").write_text(json.dumps({
                "source": "RDD2022 (real road photos)",
                "license": "CC BY-SA 4.0",
                "gsd_m": None,
                "classes": ["pothole", "crack"],
                "images": test_records,
            }, indent=1))

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/valid\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    with open(out / "manifest.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "origin", "license", "partition", "potholes", "cracks", "conditions"])
        writer.writerows(manifest)
    (out / "ATTRIBUTION.txt").write_text(ATTRIBUTION)

    print("boxes:", dict(sorted(totals.items())))
    print(f"ready: {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
