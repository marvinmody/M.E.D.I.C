"""Download the real RDD2022 road damage dataset and lay it out for MEDIC.

    python scripts/prepare_rdd2022.py                          # every country except Norway
    python scripts/prepare_rdd2022.py --countries China_Drone United_States Czech

RDD2022 (Arya et al., University of Tokyo, CC BY-SA 4.0) has about 38,000
labeled street photos from six countries, with longitudinal, transverse and
alligator cracks and potholes. It also has a China_Drone subset shot from a
drone looking down, which is the closest public match to our camera. Norway
is skipped by default because its photos are about 1 MB each and make up
80 % of the download.

The photos and the train/valid/test split come from the YOLO export at
huggingface.co/datasets/dronefreak/RDD2022. The labels do not. That export
calls its fourth class "pothole", but the boxes in it are worn lane lines,
manhole covers and repair patches, and the real potholes are left out. So
the labels are read from the official annotation files (D00, D10, D20, D40).
Those sit in a 13 GB archive on figshare, and only the small annotation
files are read out of it, not the photos around them.

Output in data/rdd2022/ (gitignored):
    images/{train,valid,test}/   photos
    labels/{train,valid,test}/   YOLO labels, 4 classes
    official_xml/<country>/      the official annotation files
    data.yaml                    for scripts/train_yolo.py
    test_annotations.json        test split in evaluate.py format, crack types merged
    manifest.csv                 every image with its country, split and license
    ATTRIBUTION.txt
Running it again skips files that are already downloaded.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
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
OFFICIAL_ZIP = "https://ndownloader.figshare.com/files/38030910"  # figshare article 21431547
NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
# Official damage codes we keep. Everything else (D43 and D44 worn markings,
# D50 manhole covers, Repair, construction joints) is not a crack or pothole.
CODES = {"D00": "longitudinal_crack", "D10": "transverse_crack",
         "D20": "alligator_crack", "D40": "pothole"}
MEDIC_CLASS = {"longitudinal_crack": "crack", "transverse_crack": "crack",
               "alligator_crack": "crack", "pothole": "pothole"}
ATTRIBUTION = """RDD2022: A multi-national image dataset for automatic Road Damage Detection.
Deeksha Arya, Hiroya Maeda, Sanjay Kumar Ghosh, Durga Toshniwal, Yoshihide Sekimoto.
arXiv:2209.08538, 2022. https://github.com/sekilab/RoadDamageDetector
License: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0).
Photos and split from the YOLO export at https://huggingface.co/datasets/dronefreak/RDD2022
Labels from the official annotation files at https://doi.org/10.6084/m9.figshare.21431547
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


class RemoteFile(io.RawIOBase):
    """Part of a file on a web server, fetched in blocks as zipfile asks for them."""

    def __init__(self, session, url: str, start: int = 0, size: int | None = None,
                 block: int = 1 << 20):
        self.session, self.url, self.start, self.block = session, url, start, block
        if size is None:
            size = int(self._get(0, 0).headers["Content-Range"].rsplit("/", 1)[1])
        self.size, self.pos, self.blocks = size, 0, {}

    def _get(self, first: int, last: int):
        for attempt in range(6):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={first}-{last}"}, timeout=120)
                if r.status_code == 206:
                    return r
            except requests.RequestException:
                pass
            time.sleep(2 ** attempt)
        raise RuntimeError(f"could not read bytes {first}-{last} of {self.url}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n < 0 or self.pos + n > self.size:
            n = max(0, self.size - self.pos)
        parts = []
        while n > 0:
            index, offset = divmod(self.pos, self.block)
            if index not in self.blocks:
                first = self.start + index * self.block
                last = min(self.start + self.size, first + self.block) - 1
                if len(self.blocks) >= 24:
                    self.blocks.pop(next(iter(self.blocks)))
                self.blocks[index] = self._get(first, last).content
            piece = self.blocks[index][offset:offset + n]
            if not piece:
                break
            parts.append(piece)
            self.pos += len(piece)
            n -= len(piece)
        return b"".join(parts)

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def fetch_annotations(session, xml_root: Path, countries) -> None:
    """Copy the official annotation files of these countries to xml_root/<country>/.

    The official archive is one zip that holds a stored (not compressed) zip
    per country. That lets us open a country's zip in place over HTTP and
    read only its annotation files, a few MB instead of the whole archive.
    """
    archive = RemoteFile(session, OFFICIAL_ZIP)
    inner = {i.filename: i for i in zipfile.ZipFile(archive).infolist()}
    for country in sorted(countries):
        info = inner.get(f"RDD2022/{country}.zip")
        if info is None or info.compress_type != zipfile.ZIP_STORED:
            raise RuntimeError(f"no readable {country}.zip in the official archive")
        archive.seek(info.header_offset)
        head = archive.read(30)  # local file header, then name and extra field, then the data
        start = info.header_offset + 30 + int.from_bytes(head[26:28], "little") \
            + int.from_bytes(head[28:30], "little")
        country_zip = zipfile.ZipFile(RemoteFile(session, OFFICIAL_ZIP, start, info.file_size))
        entries = sorted((i for i in country_zip.infolist() if i.filename.endswith(".xml")),
                         key=lambda i: i.header_offset)
        target = xml_root / country
        target.mkdir(parents=True, exist_ok=True)
        for entry in entries:
            (target / Path(entry.filename).name).write_bytes(country_zip.read(entry))
        print(f"  {country}: {len(entries)} annotation files", flush=True)


def read_annotation(path: Path) -> list[tuple[str, float, float, float, float]]:
    """(damage code, x1, y1, x2, y2) in pixels for every box in an annotation file."""
    raw = path.read_bytes()
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise ValueError(f"{path} is not a plain annotation file")
    boxes = []
    for obj in ET.fromstring(raw).iter("object"):
        box = obj.find("bndbox")
        xs = sorted(float(box.findtext(k)) for k in ("xmin", "xmax"))
        ys = sorted(float(box.findtext(k)) for k in ("ymin", "ymax"))
        boxes.append((obj.findtext("name", "").strip(), xs[0], ys[0], xs[1], ys[1]))
    return boxes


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
    xml_root = out / "official_xml"
    manifest = []
    totals = Counter()
    left_out = Counter()

    for split in SHARDS:
        files = list_images(session, split)
        files = [(p, s) for p, s in files
                 if (not args.countries or country_of(Path(p).name) in args.countries)
                 and country_of(Path(p).name) not in (args.exclude or [])]
        if args.limit and len(files) > args.limit:
            files = random.Random(args.seed).sample(files, args.limit)
        missing = {country_of(Path(p).name) for p, _ in files
                   if not (xml_root / country_of(Path(p).name) / (Path(p).stem + ".xml")).is_file()}
        if missing:
            print(f"{split}: reading official annotations for {', '.join(sorted(missing))}")
            fetch_annotations(session, xml_root, missing)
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
            country = country_of(name)
            w, h = image_size(img_dir / name)
            xml = xml_root / country / name.replace(".jpg", ".xml")
            if not xml.is_file():  # an unlabeled photo must not turn into a defect-free one
                raise RuntimeError(f"no official annotation for {name}")
            lines, objects = [], []
            for code, x1, y1, x2, y2 in read_annotation(xml):
                cat = CODES.get(code)
                if cat is None:
                    left_out[code] += 1
                    continue
                x1, y1 = max(0.0, x1), max(0.0, y1)
                x2, y2 = min(float(w), x2), min(float(h), y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                lines.append(f"{NAMES.index(cat)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                             f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
                objects.append({"label": MEDIC_CLASS[cat], "subtype": cat,
                                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                                "length_px": round(max(x2 - x1, y2 - y1), 1)})
                totals[f"{split}:{cat}"] += 1
            (lbl_dir / name.replace(".jpg", ".txt")).write_text("\n".join(lines))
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
    print("left out, not a crack or pothole:", dict(sorted(left_out.items())))
    print(f"ready: {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
