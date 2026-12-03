"""The extra pothole datasets: boxes, copies, splits and the training record (data for MM-01)."""

import argparse
import csv
import hashlib
import json
import sys
import types
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import prepare_extra_datasets as extra  # noqa: E402
import train_yolo  # noqa: E402


def scene(seed: int) -> np.ndarray:
    """A blurry random picture: different for every seed, with shapes a resize keeps."""
    noise = np.random.default_rng(seed).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    return cv2.GaussianBlur(noise, (0, 0), 14)


def save(path: Path, image: np.ndarray) -> Path:
    path.write_bytes(cv2.imencode(".jpg", image)[1].tobytes())
    return path


def test_boxes_and_outlines_become_pixel_boxes():
    assert extra.box_of(["0.5", "0.5", "0.2", "0.4"], 200, 100) == pytest.approx((80, 30, 120, 70))
    outline = ["0.1", "0.2", "0.4", "0.2", "0.4", "0.6", "0.1", "0.6"]
    assert extra.box_of(outline, 200, 100) == pytest.approx((20, 20, 80, 60))


def test_copies_are_found_also_when_resized_or_turned(tmp_path):
    first, other = scene(1), scene(2)
    paths = [save(tmp_path / "a.jpg", first),
             save(tmp_path / "b.jpg", cv2.resize(first, (160, 120))),
             save(tmp_path / "c.jpg", other),
             save(tmp_path / "d.jpg", np.ascontiguousarray(np.rot90(first)))]
    kept, copies = extra.without_copies(paths)
    assert [p.name for p in kept] == ["a.jpg", "c.jpg"]
    assert [p.name for p in copies] == ["b.jpg", "d.jpg"]


def test_split_is_stable_and_never_cuts_a_group():
    groups = {f"block{i:02d}": 10 for i in range(50)}
    first = extra.assign_splits("kent", groups, "train")
    assert first == extra.assign_splits("kent", dict(reversed(list(groups.items()))), "train")
    photos = {split: sum(groups[g] for g, s in first.items() if s == split) for split in ("train", "valid", "test")}
    assert photos == {"train": 400, "valid": 50, "test": 50}
    assert first != extra.assign_splits("uneti", groups, "train")  # another set, another shuffle
    assert set(extra.assign_splits("bandung", groups, "test").values()) == {"test"}
    more_held_back = extra.assign_splits("kent", groups, "train", shares=(0.7, 0.1))
    assert sorted(more_held_back.values()).count("test") == 10
    assert all(first[g] == "train" for g, split in more_held_back.items() if split == "train")


def test_a_set_can_name_the_groups_it_trains_on():
    batches = {"IMG_00792-IMG_01018": 42, "other batches": 52}
    assert extra.assign_splits("india_manholes", batches, "train", ["IMG_00792-IMG_01018"]) == \
        {"IMG_00792-IMG_01018": "train", "other batches": "test"}
    assert set(extra.assign_splits("india_manholes", batches, "test", ["IMG_00792-IMG_01018"]).values()) == {"test"}
    assert extra.SOURCES["india_manholes"]["train_groups"] == ["IMG_{:05d}-IMG_{:05d}".format(*extra.ROADAB_TRAIN_BATCH)]


def test_no_photo_is_left_out_twice():
    for listed in (extra.KENT_LEFT_OUT, extra.UNETI_LEFT_OUT, extra.ROADAB_LEFT_OUT):
        numbers = [n for group in listed.values() for n in group]
        assert len(numbers) == len(set(numbers))
        assert extra.left_out(listed).keys() == set(numbers)


def test_our_crack_boxes_are_well_formed():
    cracks = extra.added_cracks()
    assert sum(len(boxes) for boxes in cracks.values()) == 99  # the number the note in the script gives
    for (name, photo), boxes in cracks.items():
        assert extra.SOURCES[name]["use"] == "train", photo
        assert len(set(boxes)) == len(boxes), photo
        for cat, x1, y1, x2, y2 in boxes:
            assert cat in extra.NAMES and cat != "pothole", photo
            assert 0 <= x1 < x2 and 0 <= y1 < y2, photo


def test_every_source_has_a_license_a_credit_and_a_reader():
    assert set(extra.SOURCES) == set(extra.READERS)
    for name, source in extra.SOURCES.items():
        assert source["use"] in ("train", "test"), name
        assert source["license"] and source["changes"], name
        if "list" in source:  # single photos, each with its own author and license in a list of ours
            assert "https://commons.wikimedia.org" in source["credit"], name
            assert (Path(extra.__file__).parent / source["list"]).is_file(), name
            continue
        assert "https://doi.org/" in source["credit"], name
        for part in source.get("files", {"archive": source}).values():
            assert part["url"].startswith("https://"), name


def test_the_commons_photos_are_listed_with_author_license_and_page():
    rows = extra.commons_photos()
    assert len({row["file"] for row in rows}) == len(rows) > 0
    for row in rows:
        assert row["file"].endswith(".jpg") and "/" not in row["file"] and "\\" not in row["file"], row["file"]
        assert row["author"].strip() and row["category"].strip(), row["file"]
        assert row["license"].startswith(("CC0", "CC BY", "Public domain")), row["file"]
        assert "-NC" not in row["license"] and "-ND" not in row["license"], row["file"]
        assert row["page"].startswith("https://commons.wikimedia.org/wiki/File:"), row["file"]


def test_commons_photos_are_fetched_slowly_and_only_once(tmp_path, monkeypatch):
    rows = [{"file": "here.jpg", "page": "https://commons.wikimedia.org/wiki/File:Here.jpg"},
            {"file": "cover.jpg", "page": "https://commons.wikimedia.org/wiki/File:A%26B_cover.jpg"},
            {"file": "gone.jpg", "page": "https://commons.wikimedia.org/wiki/File:Gone.jpg"}]
    (tmp_path / "here.jpg").write_bytes(b"already fetched")
    asked, waits = [], []

    class Answer:
        def __init__(self, status, content=b"", headers=None):
            self.status_code, self.content, self.headers = status, content, headers or {}

    class Session:
        headers = {}

        def get(self, url, timeout):
            asked.append(url)
            if "Gone" in url:
                return Answer(404, b"<html>no such file</html>")
            if len(asked) == 1:
                return Answer(429, headers={"Retry-After": "7"})  # too fast, wait and ask again
            if len(asked) == 2:
                raise extra.requests.ConnectionError("the connection dropped")
            return Answer(200, b"\xff\xd8 a jpeg")

    monkeypatch.setattr(extra.requests, "Session", Session)
    monkeypatch.setattr(extra.time, "sleep", waits.append)
    extra.fetch_commons(rows, tmp_path, pause=3)

    wanted = "https://commons.wikimedia.org/wiki/Special:FilePath/A%26B_cover.jpg?width=1280"
    assert asked == [wanted, wanted, wanted, "https://commons.wikimedia.org/wiki/Special:FilePath/Gone.jpg?width=1280"]
    assert waits == [3, 7, 3, 3, 3]
    assert Session.headers["User-Agent"] == "dataset-prep/0.1"  # nothing about us goes out
    assert (tmp_path / "here.jpg").read_bytes() == b"already fetched"
    assert (tmp_path / "cover.jpg").read_bytes() == b"\xff\xd8 a jpeg"
    assert not (tmp_path / "gone.jpg").exists()


def test_a_test_set_is_prepared_end_to_end(tmp_path, monkeypatch):
    archive = tmp_path / "downloads" / "bandung" / "bandung_bpid.zip"
    archive.parent.mkdir(parents=True)
    photo = cv2.imencode(".jpg", scene(3))[1].tobytes()  # 320 x 240
    with zipfile.ZipFile(archive, "w") as z:
        for name, labels in (("one", "0 0.5 0.5 0.2 0.4"),
                             ("two", ""),
                             ("three", "0 0.25 0.5 0.1 0.2\n0 1.2 0.5 0.6 0.2")):  # second box is off the photo
            z.writestr(f"Some Folder/bpid/test/images/{name}.jpeg", photo)
            z.writestr(f"Some Folder/bpid/test/labels/{name}.txt", labels)

    def no_network(*args, **kwargs):
        raise AssertionError("the archive is already there, nothing should be downloaded")

    monkeypatch.setattr(extra.requests, "get", no_network)
    out = tmp_path / "data" / "extra"
    monkeypatch.setattr(sys, "argv", ["prepare_extra_datasets.py", "--only", "bandung", "--out", str(out),
                                      "--downloads", str(tmp_path / "downloads"),
                                      "--rdd2022", str(tmp_path / "data" / "rdd2022")])
    extra.main()

    assert sorted(p.name for p in (out / "images" / "test").iterdir()) == \
        ["bandung_one.jpeg", "bandung_three.jpeg", "bandung_two.jpeg"]
    assert (out / "labels" / "test" / "bandung_one.txt").read_text() == "3 0.500000 0.500000 0.200000 0.400000"
    assert (out / "labels" / "test" / "bandung_two.txt").read_text() == ""
    assert len((out / "labels" / "test" / "bandung_three.txt").read_text().splitlines()) == 1

    records = {Path(r["image"]).stem: r for r in json.loads((out / "test_annotations.json").read_text())["images"]}
    assert records["bandung_one"]["conditions"] == ["bandung"]
    assert records["bandung_one"]["objects"][0]["label"] == "pothole"
    assert records["bandung_one"]["objects"][0]["bbox"] == [128.0, 72.0, 192.0, 168.0]
    assert records["bandung_two"] == {"image": "images/test/bandung_two.jpeg",
                                      "conditions": ["bandung", "defect_free"], "objects": []}

    with open(out / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["origin"], r["license"], r["partition"], r["potholes"]) for r in rows] == \
        [("bandung", "CC BY 4.0", "test", "1"), ("bandung", "CC BY 4.0", "test", "1"),
         ("bandung", "CC BY 4.0", "test", "0")]
    assert "Bandung Pothole Image Dataset" in (out / "ATTRIBUTION.txt").read_text()
    # RDD2022 is not prepared in this folder, so the training file lists the extra photos alone
    assert "  - extra/images/train\n" in (out / "data.yaml").read_text()
    assert "rdd2022" not in (out / "data.yaml").read_text()


def test_a_training_set_gets_our_crack_boxes_and_its_test_photos_do_not(tmp_path, monkeypatch):
    unpacked = tmp_path / "unpacked"
    for split in ("train", "valid", "test"):
        (unpacked / split / "images").mkdir(parents=True)
        (unpacked / split / "labels").mkdir(parents=True)
    photo = cv2.imencode(".jpg", scene(4))[1].tobytes()  # 320 x 240
    names = [f"SV01__train__{i:06d}__2026-08-01_Hanoi_{i * 10:03d}_jpg" for i in range(1, 11)]  # ten groups of one
    for name in names:
        (unpacked / "train" / "images" / f"{name}.jpg").write_bytes(photo)
        (unpacked / "train" / "labels" / f"{name}.txt").write_text("2 0.5 0.5 0.2 0.4")  # 2 is pothole in this set
    table = tmp_path / "cracks.csv"
    table.write_text("set,photo,class,x1,y1,x2,y2\n"
                     + "".join(f"uneti,{name},alligator_crack,10,20,110,120\n" for name in names))
    monkeypatch.setattr(extra, "CRACK_LABELS", table)
    monkeypatch.setattr(extra, "fetch", lambda name, downloads: unpacked)

    out = tmp_path / "data" / "extra"
    (tmp_path / "data" / "rdd2022" / "images" / "train").mkdir(parents=True)
    (out / "labels").mkdir(parents=True)
    (out / "labels" / "train.cache").write_text("label list the trainer saved for older photos")
    monkeypatch.setattr(sys, "argv", ["prepare_extra_datasets.py", "--only", "uneti", "--out", str(out),
                                      "--rdd2022", str(tmp_path / "data" / "rdd2022")])
    extra.main()

    labels = {split: [p.read_text() for p in sorted((out / "labels" / split).glob("*.txt"))]
              for split in ("train", "valid", "test")}
    both = "3 0.500000 0.500000 0.200000 0.400000\n2 0.187500 0.291667 0.312500 0.416667"
    assert labels == {"train": [both] * 8, "valid": [both], "test": ["3 0.500000 0.500000 0.200000 0.400000"]}
    assert not (out / "labels" / "train.cache").exists()
    tested = json.loads((out / "test_annotations.json").read_text())["images"]
    assert [[o["label"] for o in record["objects"]] for record in tested] == [["pothole"]]

    # next to RDD2022 the extra training photos are listed three times, everything else once
    text = (out / "data.yaml").read_text()
    assert text.count("  - extra/images/train\n") == 3
    assert text.count("  - extra/images/valid\n") == text.count("  - rdd2022/images/train\n") == 1
    listed = ["rdd2022/images/train"] + ["extra/images/train"] * 3
    assert train_yolo.train_entries(out / "data.yaml") == (tmp_path / "data", listed)
    assert train_yolo.dataset_folders(out / "data.yaml") == [tmp_path / "data" / "rdd2022", out]


def test_manhole_photos_come_out_of_the_india_archives_split_by_batch(tmp_path, monkeypatch):
    files = extra.SOURCES["india_manholes"]["files"]
    folder = tmp_path / "downloads" / "roadab_india"
    folder.mkdir(parents=True)
    small = cv2.imencode(".jpg", scene(5))[1].tobytes()  # 320 x 240
    large = cv2.imencode(".png", np.full((3000, 4000, 3), 90, np.uint8))[1].tobytes()
    manhole, pothole = "1 0.5 0.5 0.2 0.2\n", "3 0.2 0.2 0.1 0.1\n"
    photos = {"IMG_00013.png": (large, manhole + manhole),  # another batch: a test photo
              "IMG_00014.heic": (b"a format OpenCV does not read", manhole),
              "IMG_00796.jpg": (small, manhole),            # the batch we train on
              "IMG_00797.jpg": (small, manhole + pothole),  # a pothole next to the cover: not a photo without one
              "IMG_00798.jpg": (small, pothole),
              "IMG_00800.jpg": (small, manhole),            # in ROADAB_LEFT_OUT
              "IMG_01018.jpg": (small, manhole),            # the last photo of the batch
              "IMG_01019.jpg": (small, manhole)}
    with zipfile.ZipFile(folder / files["photos"]["file"], "w") as z, \
            zipfile.ZipFile(folder / files["labels"]["file"], "w") as labels:
        for name, (photo, rows) in photos.items():
            z.writestr(f"images/{name}", photo)
            labels.writestr(f"annotations/{Path(name).stem}.txt", rows)

    # the archives are already there, and these small ones would not match the published checksums
    monkeypatch.setattr(extra, "download", lambda name, source, where: where / source["file"])
    out = tmp_path / "data" / "extra"
    monkeypatch.setattr(sys, "argv", ["prepare_extra_datasets.py", "--only", "india_manholes", "--out", str(out),
                                      "--downloads", str(tmp_path / "downloads"),
                                      "--rdd2022", str(tmp_path / "data" / "rdd2022")])
    extra.main()

    names = {split: sorted(p.name for p in (out / "images" / split).iterdir()) for split in ("train", "valid", "test")}
    assert names == {"train": ["india_manholes_IMG_00796.jpg", "india_manholes_IMG_01018.jpg"], "valid": [],
                     "test": ["india_manholes_IMG_00013.jpg", "india_manholes_IMG_01019.jpg"]}
    assert (out / "labels" / "train" / "india_manholes_IMG_00796.txt").read_text() == ""  # nothing to find in it
    assert extra.image_size(out / "images" / "test" / "india_manholes_IMG_00013.jpg") == (1920, 1440)
    tested = json.loads((out / "test_annotations.json").read_text())["images"]
    assert tested[0] == {"image": "images/test/india_manholes_IMG_00013.jpg",
                         "conditions": ["india_manholes", "defect_free"], "objects": []}
    assert "https://doi.org/10.5281/zenodo.21701636" in (out / "ATTRIBUTION.txt").read_text()


def test_commons_photos_keep_their_own_license_and_an_author_stays_in_one_split(tmp_path, monkeypatch):
    folder = tmp_path / "downloads" / "commons"
    folder.mkdir(parents=True)
    table = tmp_path / "commons_photos.csv"
    with open(table, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "author", "license", "page", "category"])
        for i in range(40):  # ten authors with four photos each
            save(folder / f"cover_{i:02d}.jpg", scene(100 + i))
            writer.writerow([f"cover_{i:02d}.jpg", f"author {i // 4}", "CC0" if i % 2 else "CC BY-SA 4.0",
                             f"https://commons.wikimedia.org/wiki/File:Cover_{i:02d}.jpg", "Manhole covers"])
        writer.writerow(["missing.jpg", "author 0", "CC0",
                         "https://commons.wikimedia.org/wiki/File:Missing.jpg", "Manhole covers"])
    monkeypatch.setattr(extra, "COMMONS_LIST", table)
    monkeypatch.setattr(extra, "fetch_commons", lambda rows, where: None)  # no network in a test

    out = tmp_path / "data" / "extra"
    monkeypatch.setattr(sys, "argv", ["prepare_extra_datasets.py", "--only", "commons", "--out", str(out),
                                      "--downloads", str(tmp_path / "downloads"),
                                      "--rdd2022", str(tmp_path / "data" / "rdd2022")])
    extra.main()

    with open(out / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40  # the photo that could not be fetched is left out
    assert {r["license"] for r in rows} == {"CC0", "CC BY-SA 4.0"}
    assert {r["potholes"] for r in rows} == {r["cracks"] for r in rows} == {"0"}
    where = {}
    for r in rows:
        number = int(Path(r["image"]).stem.rsplit("_", 1)[1])
        where.setdefault(number // 4, set()).add(r["partition"])
        assert r["license"] == ("CC0" if number % 2 else "CC BY-SA 4.0")
    assert all(len(splits) == 1 for splits in where.values())
    assert {split: len([r for r in rows if r["partition"] == split]) for split in ("train", "valid", "test")} == \
        {"train": 28, "valid": 4, "test": 8}  # 70, 10 and 20%
    assert "commons_photos.csv" in (out / "ATTRIBUTION.txt").read_text()
    assert (out / "commons_photos.csv").read_text(encoding="utf-8") == table.read_text(encoding="utf-8")


def test_the_training_record_covers_every_dataset_folder(tmp_path):
    for name in ("rdd2022", "extra"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "manifest.csv").write_text(name)
    single = tmp_path / "rdd2022" / "data.yaml"
    single.write_text(f"path: {(tmp_path / 'rdd2022').as_posix()}\ntrain: images/train\nval: images/valid\n"
                      "names:\n  0: pothole\n")
    both = tmp_path / "extra" / "data.yaml"
    both.write_text(f"path: {tmp_path.as_posix()}\ntrain:\n  - rdd2022/images/train\n  - extra/images/train\n"
                    "val:\n  - rdd2022/images/valid\n  - extra/images/valid\nnames:\n  0: pothole\n")

    assert train_yolo.dataset_folders(single) == [tmp_path / "rdd2022"]
    assert train_yolo.dataset_fingerprint(single) == hashlib.sha256(b"rdd2022").hexdigest()
    assert train_yolo.dataset_folders(both) == [tmp_path / "rdd2022", tmp_path / "extra"]
    before = train_yolo.dataset_fingerprint(both)
    assert before != train_yolo.dataset_fingerprint(single)
    (tmp_path / "extra" / "manifest.csv").write_text("extra, with one more photo")
    assert train_yolo.dataset_fingerprint(both) != before


def test_a_dataset_without_a_manifest_has_no_fingerprint(tmp_path):
    (tmp_path / "data.yaml").write_text("train: images/train\nnames:\n  0: pothole\n")
    assert train_yolo.dataset_folders(tmp_path / "data.yaml") == [tmp_path]
    assert train_yolo.dataset_fingerprint(tmp_path / "data.yaml") is None


def test_the_record_names_the_weights_a_run_started_from(tmp_path):
    weights = tmp_path / "medic-yolov8n-v4.pt"
    weights.write_bytes(b"weights")
    assert train_yolo.base_checksum(str(weights)) == hashlib.sha256(b"weights").hexdigest()
    assert train_yolo.base_checksum("yolov8n.yaml") is None  # an architecture, no weights
    assert train_yolo.base_checksum(str(tmp_path / "missing.pt")) is None


def test_only_the_learning_rate_settings_that_were_given_reach_the_trainer():
    asked = argparse.Namespace(lr0=None, optimizer=None, warmup_epochs=None, close_mosaic=None)
    assert train_yolo.schedule(asked) == {}  # a new model trains the way it always did
    again = argparse.Namespace(lr0=0.002, optimizer="SGD", warmup_epochs=0.0, close_mosaic=4)
    assert train_yolo.schedule(again) == {"lr0": 0.002, "optimizer": "SGD", "warmup_epochs": 0.0, "close_mosaic": 4}


def test_validation_photos_can_be_loaded_without_extra_processes(monkeypatch):
    assert train_yolo.trainer_class(None) is None  # the stock trainer, nothing to load

    built = []

    class StockTrainer:
        device = "cpu"

        def build_dataset(self, path, mode, batch):
            return f"{mode} photos in {path}"

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            return "stock loader"

    def build_dataloader(dataset, **settings):
        built.append((dataset, settings))
        return "our loader"

    stand_ins = {"ultralytics": {}, "ultralytics.data": {"build_dataloader": build_dataloader},
                 "ultralytics.models": {}, "ultralytics.models.yolo": {},
                 "ultralytics.models.yolo.detect": {"DetectionTrainer": StockTrainer}}
    for name, members in stand_ins.items():  # stand-ins, so the test runs without ultralytics
        module = types.ModuleType(name)
        vars(module).update(members)
        monkeypatch.setitem(sys.modules, name, module)

    trainer = train_yolo.trainer_class(0)()
    assert trainer.get_dataloader("train", 32, mode="train") == "stock loader"  # training keeps its workers
    assert built == []
    assert trainer.get_dataloader("valid", 64, mode="val") == "our loader"
    assert built == [("val photos in valid",
                      {"batch": 64, "workers": 0, "shuffle": False, "rank": 0, "device": "cpu"})]
