"""The India check set: which boxes are kept and what is written (data for MM-01)."""

import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import prepare_india_check as india  # noqa: E402


def test_only_potholes_and_cracks_are_kept():
    rows = [["3", "0.5", "0.5", "0.2", "0.4"], ["5", "0.2", "0.2", "0.1", "0.1"],
            ["0", "0.25", "0.5", "0.1", "0.2"], ["1", "0.8", "0.8", "0.1", "0.1"]]
    objects, others = india.objects_of(rows, 200, 100)
    assert [(o["label"], o["bbox"]) for o in objects] == [("pothole", [80.0, 30.0, 120.0, 70.0]),
                                                           ("crack", [40.0, 40.0, 60.0, 60.0])]
    assert objects[0]["length_px"] == 40.0
    assert others == 2  # the surface depression and the manhole


def test_a_large_photo_is_made_smaller_and_a_small_one_is_left_alone():
    assert india.no_longer_than(np.zeros((3000, 4000, 3), np.uint8)).shape[:2] == (1440, 1920)
    small = np.zeros((480, 640, 3), np.uint8)
    assert india.no_longer_than(small) is small


def test_the_archives_have_checksums_and_the_credit_has_a_doi():
    for source in india.ARCHIVES.values():
        assert source["url"].startswith("https://")
        assert len(source["md5"]) == 32
    assert "https://doi.org/" in india.CREDIT


def test_the_check_set_is_built_from_the_two_archives(tmp_path, monkeypatch):
    folder = tmp_path / "downloads" / "roadab_india"
    folder.mkdir(parents=True)
    jpg = cv2.imencode(".jpg", np.full((240, 320, 3), 120, np.uint8))[1].tobytes()
    png = cv2.imencode(".png", np.full((240, 320, 3), 90, np.uint8))[1].tobytes()
    with zipfile.ZipFile(folder / india.ARCHIVES["photos"]["file"], "w") as z:
        z.writestr("images/IMG_00001.jpg", jpg)
        z.writestr("images/IMG_00002.png", png)
        z.writestr("images/IMG_00003.jpg", jpg)
        z.writestr("images/IMG_00004.heic", b"a format OpenCV does not read")
    with zipfile.ZipFile(folder / india.ARCHIVES["labels"]["file"], "w") as z:
        z.writestr("annotations/IMG_00001.txt", "3 0.5 0.5 0.2 0.4\n5 0.2 0.2 0.1 0.1\n")  # pothole, depression
        z.writestr("annotations/IMG_00002.txt", "3 0.25 0.5 0.1 0.2\n")
        z.writestr("annotations/IMG_00003.txt", "1 0.5 0.5 0.2 0.2\n")  # a manhole alone: not in the check
        z.writestr("annotations/IMG_00004.txt", "3 0.5 0.5 0.2 0.2\n")

    # the archives are already there, and these small ones would not match the published checksums
    monkeypatch.setattr(india, "download", lambda name, source, where: where / source["file"])
    out = tmp_path / "data" / "india_check"
    monkeypatch.setattr(sys, "argv", ["prepare_india_check.py", "--out", str(out),
                                      "--downloads", str(tmp_path / "downloads")])
    india.main()

    assert sorted(p.name for p in (out / "images" / "test").iterdir()) == \
        ["roadab_IMG_00001.jpg", "roadab_IMG_00002.jpg"]
    data = json.loads((out / "test_annotations.json").read_text())
    assert data["license"] == "CC BY 4.0"
    records = {Path(r["image"]).stem: r for r in data["images"]}
    assert set(records) == {"roadab_IMG_00001", "roadab_IMG_00002"}
    assert [o["label"] for o in records["roadab_IMG_00001"]["objects"]] == ["pothole"]  # the depression is left out
    assert records["roadab_IMG_00001"]["objects"][0]["bbox"] == [128.0, 72.0, 192.0, 168.0]
    assert records["roadab_IMG_00002"]["conditions"] == ["roadab"]
    assert "https://doi.org/10.5281/zenodo.21701636" in (out / "ATTRIBUTION.txt").read_text()
