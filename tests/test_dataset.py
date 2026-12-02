"""Dataset export: reviewed photos become YOLO labels (data collection for MM-01)."""

import csv
import io
import json
from pathlib import Path

from backend.dataset import collect, export_dataset


def upload(client, inspection_id, image_bytes, **fields):
    data = {k: str(v) for k, v in fields.items()}
    data["image"] = (io.BytesIO(image_bytes), "frame.jpg")
    resp = client.post(f"/inspections/{inspection_id}/images", data=data,
                       content_type="multipart/form-data")
    assert resp.status_code == 201
    return resp.get_json()


def new_inspection(client, name):
    return client.post("/inspections", json={"location": name}).get_json()["id"]


def review_all(client, inspection_id, status):
    for h in client.get(f"/inspections/{inspection_id}/hazards").get_json():
        assert client.patch(f"/hazards/{h['id']}", json={"review_status": status}).status_code == 200


def pothole_scene(make_scene, jpeg_bytes, seed=11, potholes=2):
    return jpeg_bytes(make_scene(seed, potholes=potholes, cracks=0, shadow=False, paint=False).image)


def test_only_reviewed_photos_are_exported(client, app, make_scene, jpeg_bytes, tmp_path):
    scene = pothole_scene(make_scene, jpeg_bytes)
    confirmed = new_inspection(client, "confirmed street")
    waiting = new_inspection(client, "waiting street")
    upload(client, confirmed, scene, altitude_m=6, latitude=40.7449, longitude=-74.0256)
    upload(client, waiting, scene, altitude_m=6, latitude=40.7460, longitude=-74.0256)
    review_all(client, confirmed, "confirmed")

    picked = collect(app.config["DATABASE"])
    assert len(picked["images"]) == 1 and picked["left_out"] == {"waiting for review": 1}

    out = tmp_path / "out"
    summary = export_dataset(app.config["DATABASE"], app.config["UPLOAD_DIR"], out)
    assert summary["photos"] == 1 and summary["labels"]["pothole"] == 2
    labels = list((out / "labels").rglob("*.txt"))
    assert len(labels) == 1
    rows = [line.split() for line in labels[0].read_text().splitlines()]
    assert len(rows) == 2 and all(r[0] == "1" for r in rows)  # class 1 is pothole
    assert all(0.0 <= float(v) <= 1.0 for r in rows for v in r[1:])
    assert (out / "data.yaml").is_file()
    assert len(list((out / "images").rglob("*.jpg"))) == 1


def test_dismissed_boxes_are_not_labels(client, app, make_scene, jpeg_bytes, tmp_path):
    iid = new_inspection(client, "false alarm street")
    upload(client, iid, pothole_scene(make_scene, jpeg_bytes), altitude_m=6,
           latitude=40.7449, longitude=-74.0256)
    review_all(client, iid, "dismissed")

    out = tmp_path / "out"
    summary = export_dataset(app.config["DATABASE"], app.config["UPLOAD_DIR"], out)
    assert summary["photos"] == 1 and summary["photos_with_no_defects"] == 1
    assert sum(summary["labels"].values()) == 0
    assert next((out / "labels").rglob("*.txt")).read_text() == ""
    annotations = json.loads((out / "annotations.json").read_text())
    assert annotations["images"][0]["objects"] == []


def test_unreviewed_boxes_only_on_request(client, app, make_scene, jpeg_bytes, tmp_path):
    iid = new_inspection(client, "unchecked street")
    upload(client, iid, pothole_scene(make_scene, jpeg_bytes), altitude_m=6,
           latitude=40.7449, longitude=-74.0256)
    db, uploads = app.config["DATABASE"], app.config["UPLOAD_DIR"]
    assert export_dataset(db, uploads, tmp_path / "a")["photos"] == 0
    summary = export_dataset(db, uploads, tmp_path / "b", include_unreviewed=True)
    assert summary["photos"] == 1 and summary["labels"]["pothole"] == 2


def test_split_is_stable_and_keeps_inspections_together(client, app, make_scene, jpeg_bytes, tmp_path):
    for n in range(8):
        iid = new_inspection(client, f"street {n}")
        for k in range(2):
            upload(client, iid, pothole_scene(make_scene, jpeg_bytes, seed=20 + n * 2 + k, potholes=1),
                   altitude_m=6, latitude=40.70 + n * 0.01, longitude=-74.0 + k * 0.001)
        review_all(client, iid, "confirmed")

    db, uploads = app.config["DATABASE"], app.config["UPLOAD_DIR"]
    first = export_dataset(db, uploads, tmp_path / "a")
    export_dataset(db, uploads, tmp_path / "b")
    assert first["split_by"] == "inspection" and first["train"] and first["val"]

    def names(root):
        return sorted(str(p.relative_to(root)) for p in Path(root).rglob("*.jpg"))
    assert names(tmp_path / "a") == names(tmp_path / "b")

    split_of = {}
    with open(tmp_path / "a" / "manifest.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            split_of.setdefault(row["inspection_uuid"], set()).add(row["split"])
    assert len(split_of) == 8 and all(len(s) == 1 for s in split_of.values())
