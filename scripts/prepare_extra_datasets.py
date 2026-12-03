"""Download the smaller public pothole datasets we use next to RDD2022.

    python scripts/prepare_extra_datasets.py
    python scripts/prepare_extra_datasets.py --only kent bandung

RDD2022 is shot from cars and motorbikes. Its potholes are small, far away
and mostly dry, so a model trained on it alone misses a pothole photographed
up close, above all one that is full of water. These sets fill that gap:

    name            use    what it is
    kent            train  close-up potholes, about half of them full of water
    uav_potholes    train  potholes seen from a drone flying low
    uneti           train  close-up potholes and plain road surface in Vietnam
    india_manholes  train  street photos of manhole covers in India, no pothole
    commons         train  manhole covers, drains and patched road from Wikimedia
                           Commons, no pothole
    bandung         test   phone photos of potholes: sun, cloud, after rain, night
    albania         test   phone photos with the four RDD2022 classes

A "train" set is split into train, valid and test, about 80/10/10. Photos
taken right after each other usually show the same pothole, so they are kept
in the same split. A "test" set is never trained on, it is only there to
measure. Authors and licenses are in SOURCES below and are written to
ATTRIBUTION.txt.

What we changed, after drawing every set's boxes on its photos:

    kent          The labels are read from the XML files. The YOLO text files
                  in the same archive are wrong for 175 of the 713 photos
                  (the boxes sit next to the potholes). 160 photos are copies
                  of other photos in the set, 86 of them turned on their
                  side, and only one of each is kept. The photos in
                  KENT_LEFT_OUT are skipped: the box is on a manhole cover,
                  a repair patch, roadworks or something that is not a road.
    uav_potholes  Outlines are turned into boxes. The split is ours: photos
                  less than a minute apart stay together.
    uneti         Only photos whose labels are all "o_ga" (pothole), and
                  photos with no damage. Its two other classes (ravelling,
                  rutting with cracks) do not map onto ours. The photos in
                  UNETI_LEFT_OUT are skipped: the box is on a manhole cover,
                  along a joint or on a worn surface without a hole.
    albania       The archive on Zenodo holds 94 of the 200 photos.

india_manholes and commons have no pothole in them. A model that has seen
close-ups of potholes and none of manhole covers calls a sunken cover a
pothole. These photos are there to teach it the difference, and part of each
set is held back to measure it:

    india_manholes  The JPEG and PNG photos of RoadAb-India 2026 whose boxes
                    are all manhole covers, made no longer than 1920 px. We
                    looked at all 117. The 23 in ROADAB_LEFT_OUT are skipped:
                    no cover can be seen in the hole, or the road next to the
                    cover is broken, and calling that a pothole is not wrong.
                    The set numbers its photos in batches, one or two phones
                    and one area each. The 42 photos of one batch are trained
                    on and the 52 of the other batches are test photos. The
                    archive is 3 GB. It is the one prepare_india_check.py
                    reads, which takes the pothole photos of the set and none
                    of these.
    commons         The photos in commons_photos.csv, each with its author
                    and license. We looked at every one and kept those with no
                    pothole and no broken road in them. They are fetched one
                    at a time, because Wikimedia limits how fast that may go.
                    A fresh download takes an hour or two.

Cracks are not labeled in kent, uav_potholes, uneti and bandung. Trained on
like that, a model learns that the cracked road around a pothole is plain
road. So we ran our RDD2022 model (rdd2022-yolov8n-v3) over the train and
valid photos of the three training sets and looked at every crack box it
proposed with a confidence of 0.40 or more. 99 of the 161 sit on real
cracking and are added as labels, they are in extra_crack_labels.csv. The
others were kerbs, patch edges, cables, stone paving or the pothole itself.
Cracks the model did not propose are still unlabeled, and the test photos
are left as published. On these four sets a crack that is found correctly
can count as a false alarm, so read only the pothole row of an evaluation.

The extra training photos are about 4% of all training photos. data.yaml
lists their folder three times (--repeat), so the model sees each of them
three times per pass over the data.

Output in data/extra/ (gitignored):
    images/{train,valid,test}/   photos, named <set>_<original name>
    labels/{train,valid,test}/   YOLO labels, same 4 classes as RDD2022
    data.yaml                    RDD2022 and these sets together, for train_yolo.py
                                 (to measure, use calibrate_thresholds.py and
                                 evaluate.py, they read each photo once)
    test_annotations.json        test photos in evaluate.py format
    manifest.csv                 every photo with its set, split and license
    ATTRIBUTION.txt
    commons_photos.csv           author, license and link of every Commons photo
The downloads are kept in data/downloads/ and are not fetched twice.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import requests  # noqa: E402

from prepare_rdd2022 import MEDIC_CLASS, NAMES, image_size, read_annotation  # noqa: E402

IMAGE_TYPES = (".jpg", ".jpeg", ".png")

ROADAB_RECORD = "https://zenodo.org/api/records/21701636/files/"

SOURCES = {
    "kent": {
        "use": "train",
        "license": "CC BY 4.0",
        "file": "Potholes.zip",
        "url": "https://data.mendeley.com/public-files/datasets/tp95cdvgm8/files/"
               "6eb812d0-cf9b-46ec-bcd7-6d9fe1b8d768/file_downloaded",
        "sha256": "a154cab487415c02269041f674e9e790b6ca61afc1c9ac417e9f1aae3e283a22",
        "credit": "An Annotated Water-Filled, and Dry Potholes Dataset for Deep Learning Applications.\n"
                  "Jihad Dib, Konstantinos Sirlantzis, Gareth Howells (University of Kent).\n"
                  "Mendeley Data, V1, 2023. https://doi.org/10.17632/tp95cdvgm8.1\n"
                  "Paper: Data in Brief 48 (2023) 109206, https://doi.org/10.1016/j.dib.2023.109206",
        "changes": "boxes read from the XML files, repeated photos and the photos in KENT_LEFT_OUT removed",
    },
    "uav_potholes": {
        "use": "train",
        "license": "MIT",
        "file": "dataset-pothole-detection.zip",
        "url": "https://zenodo.org/api/records/23154352/files/dataset-pothole-detection.zip/content",
        "md5": "4974d0949f346f58acb021982784dfc4",
        "credit": "Pothole UAV Image Dataset for YOLOv8 Instance Segmentation and Depth Estimation.\n"
                  "Jasman Pardede, Noval Rizky Nugraha, Rizka Milandga Milenio, Marisa Premitasari\n"
                  "(Institut Teknologi Nasional Bandung). Zenodo, 2026. https://doi.org/10.5281/zenodo.23154352",
        "changes": "outlines turned into boxes, split again by flight time",
    },
    "uneti": {
        "use": "train",
        "license": "CC BY 4.0",
        "file": "UNETI-RoadDamage.zip",
        "url": "https://zenodo.org/api/records/22830366/files/UNETI-RoadDamage.zip/content",
        "md5": "19fbb574e3fa300a511121728cda2bfa",
        "credit": "UNETI Road Damage Segmentation Dataset.\n"
                  "Hang Anh Le, Viet Hoa Bui, Duc Co Tran, Manh Huan Do, Thi Hai Yen Nguyen, Thi Thuy Linh Tran,\n"
                  "Thi Quyen Dao (University of Economics - Technology for Industries, Vietnam).\n"
                  "Zenodo, 2026. https://doi.org/10.5281/zenodo.22830366",
        "changes": "only photos labeled as pothole alone or with no damage, outlines turned into boxes, split again",
    },
    "india_manholes": {
        "use": "train",
        "train_groups": ["IMG_00792-IMG_01018"],  # this batch is trained on, the other batches are test photos
        "license": "CC BY 4.0",
        "folder": "roadab_india",    # the folder prepare_india_check.py downloads to
        "files": {
            "photos": {"file": "roadab_india_2026_images.zip",
                       "url": ROADAB_RECORD + "roadab_india_2026_images.zip/content",
                       "md5": "c6ef9f0bb78b9ce033d3962e774fdb08"},
            "labels": {"file": "roadab_india_2026_annotations.zip",
                       "url": ROADAB_RECORD + "roadab_india_2026_annotations.zip/content",
                       "md5": "dc14e701d96c8b751a1f1aaf62f8ab85"},
        },
        "credit": "RoadAb-India 2026: A Multi-Layer Road Abnormality Dataset with Object Annotations, Severity Labels,\n"
                  "and Geospatial Context.\n"
                  "Puneet, Saransh Saini, Prathamesh Pise, Sathishkumar Veerappampalayam Easwaramoorthy,\n"
                  "Neelesh Shankar Upadhye (Indian Institute of Technology Madras, Sunway University).\n"
                  "Zenodo, v1.0.0, 2026. https://doi.org/10.5281/zenodo.21701636",
        "changes": "only the JPEG and PNG photos whose boxes are all manhole covers, without the photos in "
                   "ROADAB_LEFT_OUT, made smaller to 1920 px on the longer side, used as photos with no pothole, "
                   "split by batch of photos",
    },
    "commons": {
        "use": "train",
        "shares": (0.7, 0.1),  # train and valid. More than the usual tenth is held back, to count false alarms on
        "license": "each photo has its own, see commons_photos.csv",
        "list": "commons_photos.csv",
        "credit": "Photos from Wikimedia Commons, https://commons.wikimedia.org.\n"
                  "Each photo has its own author and license (CC0, CC BY, CC BY-SA or public domain).\n"
                  "They are listed with a link to each photo in commons_photos.csv, next to this file\n"
                  "and in scripts/.",
        "changes": "made smaller to 1280 px wide, used as photos with no pothole",
    },
    "bandung": {
        "use": "test",
        "license": "CC BY 4.0",
        "file": "bandung_bpid.zip",
        "url": "https://data.mendeley.com/public-api/zip/rgymy6dwdd/download/1",  # built on request, no fixed checksum
        "credit": "Bandung Pothole Image Dataset (BPID).\n"
                  "Sabdaul Ulum Jamaludin (Binus University).\n"
                  "Mendeley Data, V1, 2026. https://doi.org/10.17632/rgymy6dwdd.1",
        "changes": "none, used for testing only",
    },
    "albania": {
        "use": "test",
        "license": "CC BY 4.0",
        "file": "albania-road-damage-v1.0-20261013T212221Z-1-001.zip",
        "url": "https://zenodo.org/api/records/23351414/files/"
               "albania-road-damage-v1.0-20261013T212221Z-1-001.zip/content",
        "md5": "1eb9e76dfd0a28a58ddfc0d876c87612",
        "credit": "Albanian road damage test set.\n"
                  "Lirije Pysqyli. Zenodo, v1.0, 2026. https://doi.org/10.5281/zenodo.23351414",
        "changes": "none, used for testing only (94 of the 200 photos are in the archive)",
    },
}

# Kent photos we leave out, by the number in Pothole-<number>.jpg. Every label
# in the set was looked at on its photo; these are the ones where the box is
# not on a road pothole.
KENT_LEFT_OUT: dict[str, list[int]] = {
    "manhole, drain or utility cover in the box": [244, 365, 366, 367, 368, 477, 500, 565, 576,
                                                   614, 615, 616, 617, 636, 637, 638, 639],
    "repair patch or fill, not a hole": [77, 453],
    "not a road pothole (roadworks cut, puddle on sound road, collapse, off road)": [67, 109, 173, 271, 429, 458,
                                                                                     498, 543, 544, 596],
    "box in the wrong place": [270, 333, 478],
    "a clear pothole has no box": [494],
    "watermark, collage or advert": [158, 536, 585, 589],
}
# The same for UNETI, by the running number in the file name (SV03__train__000763__...).
UNETI_LEFT_OUT: dict[str, list[int]] = {
    "manhole, drain or other cover in the box": [12, 302, 497, 704, 715, 763, 772, 879, 1079],
    "strip along a joint or crack, not a hole": [767, 781, 786, 832, 856, 1095],
    "worn or cracked surface, no hole": [674, 916, 1091],
}
# Crack boxes we added to train and valid photos, see the note on cracks above.
CRACK_LABELS = Path(__file__).resolve().parent / "extra_crack_labels.csv"
# The Wikimedia Commons photos we use, with their authors and licenses.
COMMONS_LIST = Path(__file__).resolve().parent / "commons_photos.csv"
ROADAB_MANHOLE = 1   # class number of a manhole cover in the RoadAb-India label files
# RoadAb-India numbers its photos in batches, each from one or two phones in one area. The manhole photos of
# this batch (IMG_00792 to IMG_01018) are trained on, those of the other batches are test photos. The set's
# table also names a district for every photo. We do not go by it: the photos it lists under Sangli in
# Maharashtra have Tamil shop signs and Tamil Nadu number plates in them.
ROADAB_TRAIN_BATCH = (792, 1018)
# Manhole photos we leave out, by the number in IMG_<number>. A model that reports a pothole on these is not
# wrong, so they are neither examples of "no pothole" nor photos to count false alarms on.
ROADAB_LEFT_OUT: dict[str, list[int]] = {
    "no cover to be seen, a round hole full of dirt, water or gravel": [271, 1027, 1755, 1855, 1930, 1931,
                                                                         1933, 1934],
    "the road or the collar next to the cover is broken away or worn through": [800, 805, 807, 852, 881, 913,
                                                                                 1086, 1090, 1116, 1861, 1911,
                                                                                 1925, 2052],
    "cracks in the road next to the cover": [806],
    "the same cover as in IMG_01754": [1884],
}
LONGEST_SIDE = 1920  # phone photos are made no longer than this, the detector works at 640
SAME_PHOTO_BITS = 8  # two photos whose 64 bit hashes differ in at most this many bits are copies


def left_out(listed: dict[str, list[int]]) -> dict[int, str]:
    return {number: reason for reason, numbers in listed.items() for number in numbers}


def added_cracks(path: Path | None = None) -> dict[tuple[str, str], list[tuple]]:
    """Our crack boxes by (set, photo name), each one (class name, x1, y1, x2, y2) in pixels."""
    out = defaultdict(list)
    with open(path or CRACK_LABELS, newline="") as f:
        for row in csv.DictReader(f):
            box = tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2"))
            out[row["set"], row["photo"]].append((row["class"], *box))
    return dict(out)


def photo_hashes(path: Path) -> list[np.ndarray]:
    """64 bit perceptual hashes of a photo as it is and turned by 90, 180 and 270 degrees.

    A resized or re-saved copy of a photo gets the same hash, or one a few bits off.
    """
    gray = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    out = []
    for turns in range(4):
        small = cv2.resize(np.rot90(gray, turns), (32, 32), interpolation=cv2.INTER_AREA)
        low = cv2.dct(np.float32(small))[:8, :8].flatten()
        out.append(low > np.median(low[1:]))
    return out


def without_copies(paths: list[Path], bits: int = SAME_PHOTO_BITS) -> tuple[list[Path], list[Path]]:
    """(photos to keep, copies of an earlier photo), in the order given. A turned copy counts."""
    kept, hashes, copies = [], [], []
    for path in paths:
        turned = photo_hashes(path)
        if hashes and min((np.array(hashes) != h).sum(axis=1).min() for h in turned) <= bits:
            copies.append(path)
        else:
            kept.append(path)
            hashes.append(turned[0])
    return kept, copies


def assign_splits(source: str, groups: dict[str, int], use: str, train_groups: list[str] | None = None,
                  shares: tuple[float, float] = (0.8, 0.1)) -> dict[str, str]:
    """train, valid or test for every group of photos (group name -> number of photos).

    The groups are put in a fixed shuffled order, by the hash of their name,
    and dealt out until train holds about 80% of the photos and valid 10%
    (or the shares given). The result is the same on every machine and a
    group is never cut in two.

    A set with few, large groups names the ones to train on instead, and the
    rest are test photos.
    """
    if use == "test":
        return {group: "test" for group in groups}
    if train_groups is not None:
        return {group: "train" if group in train_groups else "test" for group in groups}
    order = sorted(groups, key=lambda g: hashlib.sha1(f"{source}/{g}".encode()).hexdigest())
    total, seen, out = sum(groups.values()), 0, {}
    for group in order:
        middle = (seen + groups[group] / 2) / total
        out[group] = "train" if middle < shares[0] else "valid" if middle < shares[0] + shares[1] else "test"
        seen += groups[group]
    return out


def label_rows(path: Path) -> list[list[str]]:
    return [line.split() for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def box_of(values: list[str], width: int, height: int) -> tuple[float, float, float, float]:
    """Pixel box of one YOLO label row, either cx cy w h or an outline x1 y1 x2 y2 ..."""
    v = [float(x) for x in values]
    if len(v) == 4:
        cx, cy, w, h = v
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    else:
        x1, y1, x2, y2 = min(v[0::2]), min(v[1::2]), max(v[0::2]), max(v[1::2])
    return x1 * width, y1 * height, x2 * width, y2 * height


def find_dir(root: Path, *parts: str) -> Path:
    """The folder ending in these parts, wherever the archive put it."""
    tail = Path(*parts).as_posix().lower()
    for folder in sorted(p for p in root.rglob(parts[-1]) if p.is_dir()):
        if folder.as_posix().lower().endswith(tail):
            return folder
    raise RuntimeError(f"no {'/'.join(parts)} folder under {root}")


def photos_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES)


def no_longer_than(image: np.ndarray, side: int = LONGEST_SIDE) -> np.ndarray:
    """The photo, made smaller if its longer side is over the limit."""
    h, w = image.shape[:2]
    if max(h, w) <= side:
        return image
    s = side / max(h, w)
    return cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def commons_photos(path: Path | None = None) -> list[dict]:
    """The rows of commons_photos.csv: file, author, license, page, category."""
    with open(path or COMMONS_LIST, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Each reader yields (photo, [(class name, x1, y1, x2, y2)], group). Photos of
# one group always land in the same split. A fourth value is the photo's own
# license, for a set where that differs from photo to photo.

def read_kent(root: Path, notes: Counter):
    images, xml_dir = find_dir(root, "IMG"), find_dir(root, "XML")
    skip = left_out(KENT_LEFT_OUT)
    kept, copies = without_copies(photos_in(images))
    notes["kent: copies of another photo"] += len(copies)
    for photo in kept:
        number = int(photo.stem.rsplit("-", 1)[1])
        if number in skip:
            notes["kent: left out, " + skip[number]] += 1
            continue
        # every object in this set is a pothole (one file spells the name "o")
        boxes = [("pothole", *b[1:]) for b in read_annotation(xml_dir / f"{photo.stem}.xml")]
        yield photo, boxes, f"block{number // 10:02d}"  # the same pothole is often shot several times in a row


def read_uav_potholes(root: Path, notes: Counter):
    stamps = []
    for split in ("train", "valid", "test"):
        for photo in photos_in(find_dir(root, split, "images")):
            m = re.match(r"DJI_(\d{14})_", photo.name)
            stamps.append((m.group(1) if m else photo.stem, photo))
    flight, previous = 0, None
    for stamp, photo in sorted(stamps):
        # a new group after a pause of a minute or more: the drone has moved on to another spot
        if stamp.isdigit():
            seconds = int(stamp[8:10]) * 3600 + int(stamp[10:12]) * 60 + int(stamp[12:14])
            if previous is None or stamp[:8] != previous[0] or seconds - previous[1] >= 60:
                flight += 1
            previous = (stamp[:8], seconds)
            group = f"spot{flight:03d}"
        else:
            group = stamp
        w, h = image_size(photo)
        rows = label_rows(photo.parent.parent / "labels" / f"{photo.stem}.txt")
        yield photo, [("pothole", *box_of(r[1:], w, h)) for r in rows], group


def read_uneti(root: Path, notes: Counter):
    pothole = 2  # data.yaml: 0 bong_troc (ravelling), 1 lun_nut (rutting with cracks), 2 o_ga (pothole)
    skip = left_out(UNETI_LEFT_OUT)
    for split in ("train", "valid", "test"):
        for photo in photos_in(find_dir(root, split, "images")):
            rows = label_rows(photo.parent.parent / "labels" / f"{photo.stem}.txt")
            if any(int(r[0]) != pothole for r in rows):
                notes["uneti: has ravelling or rutting labels, not used"] += 1
                continue
            number = re.search(r"__(\d{6})__", photo.name)
            if number and int(number.group(1)) in skip:
                notes["uneti: left out, " + skip[int(number.group(1))]] += 1
                continue
            w, h = image_size(photo)
            m = re.search(r"__(\d{4}-\d{2}-\d{2}_[A-Za-z]+)_(\d+)_", photo.name)  # day, place, running number
            group = f"{m.group(1)}_{int(m.group(2)) // 10}" if m else photo.stem
            yield photo, [("pothole", *box_of(r[1:], w, h)) for r in rows], group


def read_bandung(root: Path, notes: Counter):
    for photo in photos_in(find_dir(root, "test", "images")):
        w, h = image_size(photo)
        rows = label_rows(photo.parent.parent / "labels" / f"{photo.stem}.txt")
        yield photo, [("pothole", *box_of(r[1:], w, h)) for r in rows], photo.stem


def read_albania(root: Path, notes: Counter):
    labels = find_dir(root, "yolo", "labels")
    photos = photos_in(find_dir(root, "images"))
    notes["albania: label files without a photo in the archive"] += \
        len({f.stem for f in labels.glob("*.txt")} - {p.stem for p in photos})
    for photo in photos:
        w, h = image_size(photo)
        rows = label_rows(labels / f"{photo.stem}.txt")  # classes in the same order as ours
        yield photo, [(NAMES[int(r[0])], *box_of(r[1:], w, h)) for r in rows], photo.stem


def read_india_manholes(root: Path, notes: Counter):
    """Photos whose boxes are all manhole covers, read out of the two archives. The group is the batch."""
    files = SOURCES["india_manholes"]["files"]
    skip = left_out(ROADAB_LEFT_OUT)
    first, last = ROADAB_TRAIN_BATCH
    kept = root / "manholes"
    kept.mkdir(exist_ok=True)
    with zipfile.ZipFile(root / files["photos"]["file"]) as photos, \
            zipfile.ZipFile(root / files["labels"]["file"]) as labels:
        classes = {PurePosixPath(member.filename).stem:
                   {int(line.split()[0]) for line in labels.read(member).decode().splitlines() if line.strip()}
                   for member in labels.infolist() if member.filename.endswith(".txt")}
        members = {PurePosixPath(member.filename).stem: member for member in photos.infolist()
                   if PurePosixPath(member.filename).suffix.lower() in IMAGE_TYPES}
        for key in sorted(classes):
            if classes[key] != {ROADAB_MANHOLE}:
                continue
            if key not in members:
                notes["india_manholes: skipped, not a JPEG or PNG"] += 1
                continue
            number = int(key.rsplit("_", 1)[1])
            if number in skip:
                notes["india_manholes: left out, " + skip[number]] += 1
                continue
            photo = kept / (re.sub(r"[^A-Za-z0-9_-]+", "_", key) + ".jpg")
            if not photo.is_file():
                image = cv2.imdecode(np.frombuffer(photos.read(members[key]), np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    notes["india_manholes: skipped, could not be read"] += 1
                    continue
                encoded = cv2.imencode(".jpg", no_longer_than(image), [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
                photo.write_bytes(encoded.tobytes())
            yield photo, [], f"IMG_{first:05d}-IMG_{last:05d}" if first <= number <= last else "other batches"


def read_commons(root: Path, notes: Counter):
    for row in commons_photos():
        photo = root / row["file"]
        if not photo.is_file():
            notes["commons: listed photos that could not be fetched"] += 1
            continue
        # one author's photos in one category often show the same cover
        yield photo, [], f"{row['category']}/{row['author']}", row["license"]


READERS = {"kent": read_kent, "uav_potholes": read_uav_potholes, "uneti": read_uneti,
           "india_manholes": read_india_manholes, "commons": read_commons,
           "bandung": read_bandung, "albania": read_albania}


def checksum(path: Path, kind: str) -> str:
    digest = hashlib.new(kind)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(name: str, source: dict, folder: Path) -> Path:
    """The source's archive in this folder. Downloaded if it is not there or does not match its checksum."""
    archive = folder / source["file"]
    kind = "sha256" if "sha256" in source else "md5" if "md5" in source else None
    if not archive.is_file() or (kind and checksum(archive, kind) != source[kind]):
        folder.mkdir(parents=True, exist_ok=True)
        print(f"{name}: downloading {source['file']}", flush=True)
        part = archive.with_suffix(".part")
        with requests.get(source["url"], stream=True, timeout=120,
                          headers={"User-Agent": "dataset-prep/0.1"}) as r:
            r.raise_for_status()
            with open(part, "wb") as f:
                for block in r.iter_content(1 << 20):
                    f.write(block)
        if kind and checksum(part, kind) != source[kind]:
            raise RuntimeError(f"{name}: {source['file']} does not match its published {kind} checksum")
        part.replace(archive)
    return archive


def fetch_commons(rows: list[dict], folder: Path, pause: float = 12.0) -> None:
    """Fetch the listed photos that are not in the folder yet, 1280 px wide, one at a time."""
    folder.mkdir(parents=True, exist_ok=True)
    missing = [row for row in rows if not (folder / row["file"]).is_file()]
    if not missing:
        return
    print(f"commons: fetching {len(missing)} photos", flush=True)
    session = requests.Session()
    session.headers["User-Agent"] = "dataset-prep/0.1"
    for row in missing:
        title = row["page"].split("/wiki/File:", 1)[1]
        url = f"https://commons.wikimedia.org/wiki/Special:FilePath/{title}?width=1280"
        status = "no answer"
        for attempt in range(6):
            time.sleep(pause)
            try:
                r = session.get(url, timeout=120)
            except requests.RequestException:
                continue  # a dropped connection, ask again after the pause
            status = r.status_code
            if status != 429:
                break
            asked = r.headers.get("Retry-After", "")
            wait = min(int(asked), 900) if asked.isdigit() else 60 * (attempt + 1)
            print(f"commons: asked to wait {wait} s", flush=True)
            time.sleep(wait)
        if status == 200 and r.content.startswith(b"\xff\xd8"):
            (folder / row["file"]).write_bytes(r.content)
        else:
            print(f"commons: could not fetch {row['file']} ({status})", flush=True)


def fetch(name: str, downloads: Path) -> Path:
    """Download one source, and unpack it if it is one archive. Returns the folder with its files."""
    source = SOURCES[name]
    folder = downloads / source.get("folder", name)
    if "files" in source:  # archives the reader opens itself, most of what is in them is not used
        for part in source["files"].values():
            download(name, part, folder)
        return folder
    if "list" in source:
        fetch_commons(commons_photos(), folder)
        return folder
    archive = download(name, source, folder)
    unpacked = folder / "unpacked"
    if not (unpacked / ".done").is_file():
        shutil.rmtree(unpacked, ignore_errors=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(unpacked)  # zipfile drops absolute paths and ".." from member names
        (unpacked / ".done").write_text(source["file"])
    return unpacked


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare the extra pothole datasets for MEDIC.")
    parser.add_argument("--out", default=str(ROOT / "data" / "extra"))
    parser.add_argument("--downloads", default=str(ROOT / "data" / "downloads"))
    parser.add_argument("--only", nargs="*", choices=sorted(SOURCES), help="only these sets")
    parser.add_argument("--rdd2022", default=str(ROOT / "data" / "rdd2022"),
                        help="prepared RDD2022 folder to train together with")
    parser.add_argument("--repeat", type=int, default=3,
                        help="how many times data.yaml lists the extra training photos next to RDD2022")
    args = parser.parse_args()

    out = Path(args.out)
    names = args.only or list(SOURCES)
    for split in ("train", "valid", "test"):
        for kind in ("images", "labels"):
            shutil.rmtree(out / kind / split, ignore_errors=True)  # a set left out with --only must not linger
            (out / kind / split).mkdir(parents=True)
    for cache in (out / "labels").glob("*.cache"):
        cache.unlink()  # label lists the trainer saved for the photos that were here before

    cracks = added_cracks()
    manifest, test_records = [], []
    totals, notes = Counter(), Counter()
    for name in names:
        source = SOURCES[name]
        unpacked = fetch(name, Path(args.downloads))
        found = list(READERS[name](unpacked, notes))
        splits = assign_splits(name, Counter(item[2] for item in found), source["use"],
                               source.get("train_groups"), source.get("shares", (0.8, 0.1)))
        for photo, boxes, group, *own_license in found:
            split = splits[group]
            w, h = image_size(photo)
            short = re.sub(r"[^A-Za-z0-9_-]+", "_", photo.stem)
            stem = f"{name}_{short}"
            if split != "test" and (name, short) in cracks:
                boxes = list(boxes) + cracks[name, short]
                notes[f"{name}: crack boxes added from {CRACK_LABELS.name}"] += len(cracks[name, short])
            lines, objects = [], []
            for cat, x1, y1, x2, y2 in boxes:
                area = (x2 - x1) * (y2 - y1)
                x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
                if x2 - x1 < 2 or y2 - y1 < 2 or (x2 - x1) * (y2 - y1) < area / 2:
                    notes[f"{name}: boxes thinner than 2 px or mostly outside the photo dropped"] += 1
                    continue
                lines.append(f"{NAMES.index(cat)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                             f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
                objects.append({"label": MEDIC_CLASS[cat], "subtype": cat,
                                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                                "length_px": round(max(x2 - x1, y2 - y1), 1)})
                totals[f"{name} {split} {MEDIC_CLASS[cat]}s"] += 1
            target = out / "images" / split / f"{stem}{photo.suffix.lower()}"
            shutil.copy2(photo, target)
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
            totals[f"{name} {split} photos"] += 1
            conditions = [name] + ([] if objects else ["defect_free"])
            manifest.append([f"images/{split}/{target.name}", name, (own_license or [source["license"]])[0], split,
                             sum(o["label"] == "pothole" for o in objects),
                             sum(o["label"] == "crack" for o in objects), ";".join(conditions)])
            if split == "test":
                test_records.append({"image": f"images/test/{target.name}", "conditions": conditions,
                                     "objects": objects})

    manifest.sort()
    test_records.sort(key=lambda r: r["image"])
    (out / "test_annotations.json").write_text(json.dumps({
        "source": "extra pothole sets: " + ", ".join(names),
        "license": "; ".join(f"{n}: {SOURCES[n]['license']}" for n in names),
        "gsd_m": None,
        "classes": ["pothole", "crack"],
        "images": test_records,
    }, indent=1))
    with open(out / "manifest.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "origin", "license", "partition", "potholes", "cracks", "conditions"])
        writer.writerows(manifest)
    (out / "ATTRIBUTION.txt").write_text("\n\n".join(
        f"{n}\n{SOURCES[n]['credit']}\nLicense: {SOURCES[n]['license']}.\nChanges: {SOURCES[n]['changes']}."
        for n in names) + "\n\nModels trained on this data should credit the authors above.\n")
    if "commons" in names:
        shutil.copy2(COMMONS_LIST, out / COMMONS_LIST.name)  # who took each of those photos, next to the credits

    # one data.yaml for both folders, with paths relative to the folder above them
    rdd = Path(args.rdd2022)
    together = (rdd / "images" / "train").is_dir() and rdd.resolve().parent == out.resolve().parent
    folders = ([rdd.name] if together else []) + [out.name]
    key = {"train": "train", "valid": "val", "test": "test"}
    text = f"path: {out.resolve().parent.as_posix()}\n"
    for split in ("train", "valid", "test"):
        # next to RDD2022 the extra training photos are listed --repeat times, see the note at the top
        listed = folders + [out.name] * (args.repeat - 1 if together and split == "train" else 0)
        text += f"{key[split]}:\n" + "".join(f"  - {folder}/images/{split}\n" for folder in listed)
    (out / "data.yaml").write_text(text + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))

    for line, count in sorted(totals.items()):
        print(f"  {line}: {count}")
    for line, count in sorted(notes.items()):
        print(f"  {line}: {count}")
    if not together:
        print(f"RDD2022 is not prepared in {rdd}, so data.yaml covers the extra sets only.")
    print(f"ready: {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
