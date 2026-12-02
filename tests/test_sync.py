"""MM-10 (remote synchronization), JA-09 (latency), JA-10 (offline recovery),
JA-12 (integrity and access)."""

import io
import json
import time
from pathlib import Path

import pytest

from backend.database import connect
from backend.sync import push_images, push_pending, verify_remote


@pytest.fixture
def pair(app_factory, tmp_path):
    """An aircraft-side app and a remote app, each with its own database."""
    local = app_factory(DATABASE=str(tmp_path / "edge.db"))
    remote = app_factory(DATABASE=str(tmp_path / "cloud.db"), API_KEY="cloud-key")
    remote_client = remote.test_client()

    def transport(url, payload, headers):
        resp = remote_client.post("/sync/records", json=payload, headers=headers)
        return resp.status_code, resp.get_json() or {}

    return local, remote, transport


def seed(client, n=100):
    iid = client.post("/inspections", json={"location": "Hudson St"}).get_json()["id"]
    for i in range(n):
        client.post("/hazards", json={"inspection_id": iid, "category": "pothole" if i % 2 else "crack",
                                      "severity": ("low", "moderate", "high")[i % 3],
                                      "latitude": 40.743 + i * 1e-5, "longitude": -74.028})
    return iid


def comparable(hazards):
    keys = ("uuid", "category", "severity", "latitude", "longitude", "review_status")
    return sorted((tuple(h[k] for k in keys) for h in hazards))


def test_mm10_hundred_records_synced_and_identical(pair):
    local, remote, transport = pair
    seed(local.test_client())
    summary = push_pending(local.config["DATABASE"], "http://cloud", "cloud-key", transport=transport)
    assert summary["confirmed"] == 100 and summary["pending"] == 0 and summary["error"] is None
    assert summary["max_latency_s"] is not None and summary["max_latency_s"] < 30  # SYS-NFR-4
    local_h = local.test_client().get("/hazards").get_json()
    remote_h = remote.test_client().get("/hazards").get_json()
    assert comparable(local_h) == comparable(remote_h)
    assert all(h["source"] == "sync" for h in remote_h)
    assert len(remote.test_client().get("/inspections").get_json()) == 1


def test_mm10_retries_do_not_create_duplicates(pair, monkeypatch):
    local, remote, transport = pair
    seed(local.test_client(), 20)
    push_pending(local.config["DATABASE"], "http://cloud", "cloud-key", transport=transport)
    # mark everything pending again and resend, the remote must not grow
    from backend.database import connect
    with connect(local.config["DATABASE"]) as conn:
        conn.execute("UPDATE hazards SET sync_status = 'pending'")
    summary = push_pending(local.config["DATABASE"], "http://cloud", "cloud-key", transport=transport)
    assert summary["confirmed"] == 20
    assert len(remote.test_client().get("/hazards").get_json()) == 20


def test_mm10_lost_acknowledgement_then_retry(pair):
    local, remote, transport = pair
    seed(local.test_client(), 10)

    def delivered_but_no_reply(url, payload, headers):
        transport(url, payload, headers)       # remote stores the batch
        raise ConnectionError("reply lost")    # but the edge never hears back
    first = push_pending(local.config["DATABASE"], "http://cloud", "cloud-key", transport=delivered_but_no_reply)
    assert first["error"] and first["pending"] == 10   # nothing falsely marked synced
    second = push_pending(local.config["DATABASE"], "http://cloud", "cloud-key", transport=transport)
    assert second["confirmed"] == 10 and second["pending"] == 0
    assert len(remote.test_client().get("/hazards").get_json()) == 10


def test_ja10_offline_records_wait_and_recover(pair):
    local, remote, transport = pair
    client = local.test_client()
    seed(client, 20)  # four records a minute for five minutes in the test plan

    def offline(url, payload, headers):
        raise ConnectionError("network down")
    summary = push_pending(local.config["DATABASE"], "http://cloud", "cloud-key", transport=offline)
    assert summary["pending"] == 20 and "not reachable" in summary["error"]
    assert len(client.get("/hazards").get_json()) == 20  # still preserved locally

    summary = push_pending(local.config["DATABASE"], "http://cloud", "cloud-key", transport=transport)
    assert summary["confirmed"] == 20 and summary["pending"] == 0


def test_ja12_unauthorized_push_rejected_and_kept(pair):
    local, remote, transport = pair
    seed(local.test_client(), 5)
    summary = push_pending(local.config["DATABASE"], "http://cloud", None, transport=transport)
    assert "401" in summary["error"] and summary["pending"] == 5
    assert remote.test_client().get("/hazards").get_json() == []


def test_local_changes_are_sent_again(pair):
    local, remote, transport = pair
    client = local.test_client()
    seed(client, 3)
    push_pending(local.config["DATABASE"], "http://cloud", "cloud-key", transport=transport)
    hid = client.get("/hazards").get_json()[0]["id"]
    client.patch(f"/hazards/{hid}", json={"review_status": "dismissed"})
    summary = push_pending(local.config["DATABASE"], "http://cloud", "cloud-key", transport=transport)
    assert summary["confirmed"] == 1
    statuses = [h["review_status"] for h in remote.test_client().get("/hazards").get_json()]
    assert statuses.count("dismissed") == 1


def test_receiver_rejects_bad_records_but_keeps_good_ones(pair):
    _, remote, _ = pair
    good = {"uuid": "r-1", "category": "crack", "severity": "low",
            "inspection": {"uuid": "i-1", "location": "Hudson St"}}
    bad = [dict(good, uuid="r-2", category="manhole"), dict(good, uuid=""),
           {"uuid": "r-3", "category": "crack", "severity": "low"}, "not a record"]
    resp = remote.test_client().post("/sync/records", json={"records": [good] + bad},
                                     headers={"X-API-Key": "cloud-key"})
    body = resp.get_json()
    assert resp.status_code == 200 and body["created"] == 1 and body["rejected"] == 4


def test_push_endpoint_and_status(app_factory, tmp_path, pair):
    local, remote, transport = pair
    edge = app_factory(DATABASE=local.config["DATABASE"], REMOTE_URL="http://cloud",
                       REMOTE_API_KEY="cloud-key", SYNC_TRANSPORT=transport)
    client = edge.test_client()
    seed(client, 4)
    assert client.get("/sync/status").get_json()["pending"] == 4
    resp = client.post("/sync/push", json={})
    assert resp.status_code == 200 and resp.get_json()["confirmed"] == 4
    status = client.get("/sync/status").get_json()
    assert status["pending"] == 0 and status["synced"] == 4 and status["last_push"]["confirmed"] == 4


# ---- photos, timestamps and integrity checks

@pytest.fixture
def photo_pair(app_factory, tmp_path):
    """Like pair, but each side has its own photo folder and the transports
    cover photos and checksums as well."""
    local = app_factory(DATABASE=str(tmp_path / "edge.db"), UPLOAD_DIR=str(tmp_path / "edge_photos"))
    remote = app_factory(DATABASE=str(tmp_path / "cloud.db"), UPLOAD_DIR=str(tmp_path / "cloud_photos"),
                         API_KEY="cloud-key")
    rc = remote.test_client()

    def records(url, payload, headers):
        resp = rc.post(url.replace("http://cloud", ""), json=payload, headers=headers)
        return resp.status_code, resp.get_json() or {}

    def photos(url, meta, filename, data, headers):
        resp = rc.post("/sync/images", headers=headers, content_type="multipart/form-data",
                       data={"meta": json.dumps(meta), "image": (io.BytesIO(data), filename)})
        return resp.status_code, resp.get_json() or {}

    return local, remote, records, photos


def fly(client, make_scene, jpeg_bytes, frames=2):
    iid = client.post("/inspections", json={"location": "Hudson St"}).get_json()["id"]
    for k in range(frames):
        image = jpeg_bytes(make_scene(11, potholes=2, cracks=0, shadow=False, paint=False).image)
        resp = client.post(f"/inspections/{iid}/images", content_type="multipart/form-data", data={
            "image": (io.BytesIO(image), f"frame_{k}.jpg"), "captured_at": str(1_800_000_000.0 + k),
            "latitude": "40.7449", "longitude": "-74.0256", "altitude_m": "6", "heading_deg": "0"})
        assert resp.status_code == 201
    return iid


def push_everything(local, records, photos):
    db, uploads = local.config["DATABASE"], local.config["UPLOAD_DIR"]
    first = push_pending(db, "http://cloud", "cloud-key", transport=records)
    second = push_images(db, uploads, "http://cloud", "cloud-key", transport=photos)
    return first, second


def test_ja12_photos_arrive_intact_with_their_detections(photo_pair, make_scene, jpeg_bytes):
    local, remote, records, photos = photo_pair
    iid = fly(local.test_client(), make_scene, jpeg_bytes)
    _, sent = push_everything(local, records, photos)
    assert sent["confirmed"] == 2 and sent["pending"] == 0 and sent["error"] is None

    lc, rc = local.test_client(), remote.test_client()
    remote_iid = rc.get("/inspections").get_json()[0]["id"]
    local_images = lc.get(f"/inspections/{iid}/images").get_json()
    remote_images = rc.get(f"/inspections/{remote_iid}/images").get_json()
    assert sorted(i["sha256"] for i in local_images) == sorted(i["sha256"] for i in remote_images)
    assert sorted(i["uuid"] for i in local_images) == sorted(i["uuid"] for i in remote_images)

    # the remote hazard points at its photo, has every sighting and can serve a close-up
    hazard = rc.get(f"/inspections/{remote_iid}/hazards").get_json()[0]
    assert hazard["image_id"] and hazard["observations"] == 2
    assert len(rc.get(f"/hazards/{hazard['id']}").get_json()["sightings"]) == 2
    assert rc.get(f"/hazards/{hazard['id']}/crop.jpg").status_code == 200
    assert rc.get(f"/images/{remote_images[0]['id']}/file?variant=annotated").status_code == 200


def test_mm10_photo_retries_do_not_create_duplicates(photo_pair, make_scene, jpeg_bytes):
    local, remote, records, photos = photo_pair
    fly(local.test_client(), make_scene, jpeg_bytes)
    push_everything(local, records, photos)
    with connect(local.config["DATABASE"]) as conn:  # as if the acknowledgements were lost
        conn.execute("UPDATE images SET sync_status = 'pending'")
    again = push_images(local.config["DATABASE"], local.config["UPLOAD_DIR"], "http://cloud",
                        "cloud-key", transport=photos)
    assert again["confirmed"] == 2
    stats = remote.test_client().get("/stats").get_json()
    assert stats["images"]["total"] == 2 and stats["detections"] == 4
    assert len(list(Path(remote.config["UPLOAD_DIR"]).rglob("*_annotated.jpg"))) == 2


def test_ja12_damaged_photo_is_refused_and_stays_pending(photo_pair, make_scene, jpeg_bytes):
    local, remote, records, photos = photo_pair
    fly(local.test_client(), make_scene, jpeg_bytes, frames=1)

    def damaged(url, meta, filename, data, headers):
        return photos(url, meta, filename, data[:-200] + bytes(200), headers)

    push_pending(local.config["DATABASE"], "http://cloud", "cloud-key", transport=records)
    sent = push_images(local.config["DATABASE"], local.config["UPLOAD_DIR"], "http://cloud",
                       "cloud-key", transport=damaged)
    assert sent["rejected"] == 1 and sent["pending"] == 1
    assert remote.test_client().get("/stats").get_json()["images"]["total"] == 0


def test_ja09_four_timestamps_and_latency(photo_pair, make_scene, jpeg_bytes):
    local, remote, records, photos = photo_pair
    before = time.time()
    fly(local.test_client(), make_scene, jpeg_bytes)
    summary, _ = push_everything(local, records, photos)
    assert summary["latency_s"]["n"] == summary["confirmed"] and summary["over_30s"] == 0

    with connect(local.config["DATABASE"]) as conn:
        rows = conn.execute("SELECT classified_at, stored_at, upload_started_at, confirmed_at, "
                            "transmission_s FROM hazards").fetchall()
    assert rows
    for r in rows:
        assert before <= r["classified_at"] <= r["stored_at"] <= r["upload_started_at"] <= r["confirmed_at"]
        assert r["transmission_s"] == pytest.approx(r["confirmed_at"] - r["classified_at"], abs=1e-6)
        assert r["transmission_s"] < 30  # SYS-NFR-4
    status = local.test_client().get("/sync/status").get_json()
    assert status["transmission_s"]["over_30s"] == 0 and status["images_synced"] == 2


def test_ja09_operator_edit_resends_without_new_latency(photo_pair, make_scene, jpeg_bytes):
    local, remote, records, photos = photo_pair
    iid = fly(local.test_client(), make_scene, jpeg_bytes, frames=1)
    push_everything(local, records, photos)
    hazard = local.test_client().get(f"/inspections/{iid}/hazards").get_json()[0]
    local.test_client().patch(f"/hazards/{hazard['id']}", json={"review_status": "confirmed"})
    summary = push_pending(local.config["DATABASE"], "http://cloud", "cloud-key", transport=records)
    assert summary["confirmed"] == 1 and summary["latency_s"] is None


def test_ja12_verify_finds_a_changed_record_and_a_changed_file(photo_pair, make_scene, jpeg_bytes):
    local, remote, records, photos = photo_pair
    fly(local.test_client(), make_scene, jpeg_bytes)
    push_everything(local, records, photos)
    db, uploads = local.config["DATABASE"], local.config["UPLOAD_DIR"]

    clean = verify_remote(db, uploads, "http://cloud", "cloud-key", transport=records)
    assert clean["error"] is None
    for kind in ("records", "images"):
        assert clean[kind]["checked"] and clean[kind]["matching"] == clean[kind]["checked"]

    with connect(remote.config["DATABASE"]) as conn:
        conn.execute("UPDATE hazards SET severity = 'low' WHERE id = (SELECT MIN(id) FROM hazards)")
    stored = next(p for p in Path(remote.config["UPLOAD_DIR"]).rglob("*.jpg") if "_annotated" not in p.name)
    stored.write_bytes(stored.read_bytes()[:-10])

    after = verify_remote(db, uploads, "http://cloud", "cloud-key", transport=records)
    assert len(after["records"]["mismatched"]) == 1 and len(after["images"]["mismatched"]) == 1


def test_older_hazards_get_their_photo_reference_on_upgrade(photo_pair, make_scene, jpeg_bytes):
    from backend.database import initialize_database
    local = photo_pair[0]
    fly(local.test_client(), make_scene, jpeg_bytes, frames=1)
    db = local.config["DATABASE"]
    with connect(db) as conn:  # what a database from before photo sync looks like
        conn.execute("UPDATE hazards SET image_uuid = NULL, image_sha256 = NULL")
    initialize_database(db)
    with connect(db) as conn:
        rows = conn.execute("SELECT h.image_uuid, h.image_sha256, m.uuid, m.sha256 FROM hazards h "
                            "JOIN images m ON m.id = h.image_id").fetchall()
    assert rows and all(r["image_uuid"] == r["uuid"] and r["image_sha256"] == r["sha256"] for r in rows)
