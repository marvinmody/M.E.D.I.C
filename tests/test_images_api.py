"""Image upload endpoint: SG-12/SG-13 through the API, MM-07 to MM-09, JA-12 checksums."""

import hashlib
import io
from pathlib import Path

import cv2
import pytest

LAT0, LON0 = 40.7449, -74.0256


@pytest.fixture
def inspection(client):
    return client.post("/inspections", json={"location": "Castle Point Ave"}).get_json()["id"]


def upload(client, inspection_id, image_bytes, name="frame.jpg", **fields):
    data = {k: str(v) for k, v in fields.items()}
    data["image"] = (io.BytesIO(image_bytes), name)
    return client.post(f"/inspections/{inspection_id}/images", data=data,
                       content_type="multipart/form-data")


def telemetry(**extra):
    base = dict(captured_at=1_800_000_000.0, latitude=LAT0, longitude=LON0, altitude_m=6.0,
                heading_deg=0.0, tilt_deg=0.0)
    base.update(extra)
    return base


def test_upload_runs_pipeline_and_stores_hazards(client, inspection, make_scene, jpeg_bytes, app):
    scene = make_scene(11, potholes=2, cracks=1, shadow=False, paint=False)
    data = jpeg_bytes(scene.image)
    resp = upload(client, inspection, data, **telemetry())
    assert resp.status_code == 201
    body = resp.get_json()
    assert body["image"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert body["image"]["location_quality"] == "good"
    assert body["frame"]["defects"]

    hazards = client.get(f"/inspections/{inspection}/hazards").get_json()
    assert len(hazards) == len(body["frame"]["defects"])
    for h in hazards:
        assert h["source"] == "detector" and h["image_id"] == body["image"]["id"]
        assert h["latitude"] is not None and h["severity"] in ("low", "moderate", "high")
        assert len(h["bbox"]) == 4

    # both files are kept, the original byte-for-byte (JA-12)
    folder = Path(app.config["UPLOAD_DIR"]) / str(inspection)
    original = folder / body["image"]["stored_name"]
    assert hashlib.sha256(original.read_bytes()).hexdigest() == body["image"]["sha256"]
    assert (folder / body["image"]["annotated_name"]).is_file()
    assert client.get(f"/inspections/{inspection}").get_json()["status"] == "in_progress"


def test_repeat_sighting_is_merged_not_duplicated(client, inspection, make_scene, jpeg_bytes):
    data = jpeg_bytes(make_scene(11, potholes=2, cracks=0, shadow=False, paint=False).image)
    upload(client, inspection, data, **telemetry())
    first = client.get(f"/inspections/{inspection}/hazards").get_json()
    upload(client, inspection, data, **telemetry(captured_at=1_800_000_002.0))
    second = client.get(f"/inspections/{inspection}/hazards").get_json()
    assert len(second) == len(first)
    assert all(h["observations"] == 2 for h in second)


def test_upload_without_telemetry_flags_location(client, inspection, make_scene, jpeg_bytes):
    resp = upload(client, inspection, jpeg_bytes(make_scene(5, potholes=1, cracks=0).image))
    assert resp.status_code == 201
    for h in client.get(f"/inspections/{inspection}/hazards").get_json():
        assert h["latitude"] is None and h["longitude"] is None
        assert h["location_quality"] == "unavailable"
        assert h["review_status"] == "needs_review"


def test_stale_telemetry_is_flagged(client, inspection, make_scene, jpeg_bytes):
    resp = upload(client, inspection, jpeg_bytes(make_scene(5, potholes=1, cracks=0).image),
                  **telemetry(telemetry_timestamp=1_800_000_000.9))
    body = resp.get_json()
    assert body["image"]["location_quality"] == "stale"
    assert body["image"]["telemetry_delta_ms"] == pytest.approx(900, abs=1)


def test_blurry_frame_kept_but_not_processed(client, inspection, make_scene, jpeg_bytes):
    blurred = cv2.GaussianBlur(make_scene(2).image, (0, 0), 4)
    body = upload(client, inspection, jpeg_bytes(blurred), **telemetry()).get_json()
    assert body["image"]["skipped_reason"] == "blurry"
    assert body["hazards"] == []
    summary = client.get(f"/inspections/{inspection}").get_json()["summary"]
    assert summary["images"] == 1 and summary["images_skipped"] == 1


@pytest.mark.parametrize("payload,name", [
    (b"", "empty.jpg"),
    (b"\xff\xd8\xff garbage", "broken.jpg"),
    (b"GIF89a", "anim.gif"),
])
def test_invalid_uploads_rejected_and_nothing_stored(client, inspection, payload, name, app):
    resp = upload(client, inspection, payload, name=name)
    assert resp.status_code == 400
    assert client.get(f"/inspections/{inspection}/images").get_json() == []
    folder = Path(app.config["UPLOAD_DIR"]) / str(inspection)
    assert not folder.exists() or not any(folder.iterdir())


def test_missing_file_field_and_unknown_inspection(client, inspection, make_scene, jpeg_bytes):
    resp = client.post(f"/inspections/{inspection}/images", data={}, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert upload(client, 999, jpeg_bytes(make_scene(1).image)).status_code == 404


def test_bad_telemetry_field_rejected(client, inspection, make_scene, jpeg_bytes):
    resp = upload(client, inspection, jpeg_bytes(make_scene(1).image), latitude="north")
    assert resp.status_code == 400


def test_mm09_storage_failure_reported_without_partial_records(client, inspection, make_scene,
                                                              jpeg_bytes, monkeypatch):
    def full_disk(self, data):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(Path, "write_bytes", full_disk)
    resp = upload(client, inspection, jpeg_bytes(make_scene(1).image), **telemetry())
    assert resp.status_code == 507
    monkeypatch.undo()
    assert client.get(f"/inspections/{inspection}/images").get_json() == []
    assert client.get(f"/inspections/{inspection}/hazards").get_json() == []


def test_image_files_served(client, inspection, make_scene, jpeg_bytes):
    body = upload(client, inspection, jpeg_bytes(make_scene(3).image), **telemetry()).get_json()
    image_id = body["image"]["id"]
    for variant in ("annotated", "original"):
        resp = client.get(f"/images/{image_id}/file?variant={variant}")
        assert resp.status_code == 200 and resp.mimetype == "image/jpeg"
    assert client.get(f"/images/{image_id}/file?variant=../../etc").status_code == 400
    assert client.get("/images/999/file").status_code == 404
    hazards = client.get(f"/inspections/{inspection}/hazards").get_json()
    if hazards:
        crop = client.get(f"/hazards/{hazards[0]['id']}/crop.jpg")
        assert crop.status_code == 200 and crop.data[:2] == b"\xff\xd8"


def test_operator_review_updates_hazard(client, inspection, make_scene, jpeg_bytes):
    upload(client, inspection, jpeg_bytes(make_scene(11, potholes=1, cracks=0).image), **telemetry())
    hazard = client.get(f"/inspections/{inspection}/hazards").get_json()[0]
    resp = client.patch(f"/hazards/{hazard['id']}", json={"review_status": "dismissed"})
    assert resp.status_code == 200 and resp.get_json()["review_status"] == "dismissed"
    resp = client.patch(f"/hazards/{hazard['id']}", json={"severity": "high"})
    assert resp.get_json()["severity"] == "high"
    assert resp.get_json()["severity_reason"] == "set by operator"
    assert client.patch(f"/hazards/{hazard['id']}", json={"review_status": "maybe"}).status_code == 400
    summary = client.get(f"/inspections/{inspection}").get_json()["summary"]
    assert summary["hazards"] == 0  # dismissed hazards are not counted


# ---- data collection: every sighting kept, uploads safe to repeat

def test_every_sighting_is_stored(client, inspection, make_scene, jpeg_bytes):
    data = jpeg_bytes(make_scene(11, potholes=2, cracks=0, shadow=False, paint=False).image)
    first = upload(client, inspection, data, **telemetry()).get_json()
    upload(client, inspection, data, **telemetry(captured_at=1_800_000_002.0))
    hazard = client.get(f"/inspections/{inspection}/hazards").get_json()[0]
    detail = client.get(f"/hazards/{hazard['id']}").get_json()
    assert detail["observations"] == 2 and len(detail["sightings"]) == 2
    assert len({s["image_id"] for s in detail["sightings"]}) == 2

    boxes = client.get(f"/images/{first['image']['id']}").get_json()["detections"]
    assert len(boxes) == first["image"]["defect_count"]
    assert all(len(b["bbox"]) == 4 and b["hazard_id"] for b in boxes)


def test_photo_list_carries_the_boxes_found_in_each_photo(client, inspection, make_scene, jpeg_bytes):
    found = jpeg_bytes(make_scene(11, potholes=2, cracks=0, shadow=False, paint=False).image)
    clean = jpeg_bytes(make_scene(12, potholes=0, cracks=0, shadow=False, paint=False).image)
    first = upload(client, inspection, found, **telemetry()).get_json()["image"]
    second = upload(client, inspection, clean, **telemetry(captured_at=1_800_000_002.0)).get_json()["image"]
    photos = {p["id"]: p for p in client.get(f"/inspections/{inspection}/images").get_json()}
    boxes = photos[first["id"]]["detections"]
    assert len(boxes) == first["defect_count"] > 0
    assert all(len(b["bbox"]) == 4 and b["hazard_id"] and b["review_status"] for b in boxes)
    assert photos[second["id"]]["detections"] == [] and second["defect_count"] == 0

    # dismissing the hazard shows on its box, so the page can stop outlining it
    client.patch(f"/hazards/{boxes[0]['hazard_id']}", json={"review_status": "dismissed"})
    again = client.get(f"/inspections/{inspection}/images").get_json()[0]["detections"]
    assert again[0]["review_status"] == "dismissed"


def test_report_says_which_photo_first_saw_each_hazard(client, inspection, make_scene, jpeg_bytes):
    data = jpeg_bytes(make_scene(11, potholes=2, cracks=0, shadow=False, paint=False).image)
    first = upload(client, inspection, data, **telemetry()).get_json()["image"]["id"]
    second = upload(client, inspection, data, **telemetry(captured_at=1_800_000_002.0)).get_json()["image"]["id"]
    hazards = client.get(f"/inspections/{inspection}/report?format=json").get_json()["hazards"]
    assert hazards and second > first
    assert all(h["first_image_id"] == first and h["observations"] == 2 for h in hazards)


def test_repeated_upload_with_frame_uuid_stores_once(client, inspection, make_scene, jpeg_bytes, app):
    data = jpeg_bytes(make_scene(11, potholes=2, cracks=0, shadow=False, paint=False).image)
    frame = "6f0d3c1e-8a52-4b7a-9d55-0c3a5b1e2f10"
    first = upload(client, inspection, data, frame_uuid=frame, **telemetry())
    again = upload(client, inspection, data, frame_uuid=frame, **telemetry())
    assert first.status_code == 201 and again.status_code == 200
    assert again.get_json()["duplicate"] is True
    assert again.get_json()["image"]["id"] == first.get_json()["image"]["id"]
    assert len(again.get_json()["hazards"]) == len(first.get_json()["hazards"])

    assert len(client.get(f"/inspections/{inspection}/images").get_json()) == 1
    hazards = client.get(f"/inspections/{inspection}/hazards").get_json()
    assert all(h["observations"] == 1 for h in hazards)
    files = list((Path(app.config["UPLOAD_DIR"]) / str(inspection)).iterdir())
    assert len(files) == 2  # one original, one annotated


def test_bad_frame_uuid_rejected(client, inspection, make_scene, jpeg_bytes):
    data = jpeg_bytes(make_scene(11).image)
    assert upload(client, inspection, data, frame_uuid="not-a-uuid").status_code == 400


def test_stats_counts_what_is_stored(client, inspection, make_scene, jpeg_bytes):
    upload(client, inspection, jpeg_bytes(make_scene(11, potholes=2, cracks=0).image), **telemetry())
    hazards = client.get(f"/inspections/{inspection}/hazards").get_json()
    client.patch(f"/hazards/{hazards[0]['id']}", json={"review_status": "confirmed"})
    stats = client.get("/stats").get_json()
    assert stats["images"]["total"] == 1 and stats["images"]["with_gps"] == 1
    assert stats["detections"] == len(hazards)
    assert stats["hazards"]["by_review_status"]["confirmed"] == 1
    assert stats["training_labels"]["confirmed_sightings"] == 1
