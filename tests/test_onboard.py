"""On-board loop: SG-14 (bounded queue, skips logged), SG-15 (faults, no silent loss)."""

import csv
import io
import json
import threading
import time

import cv2
import pytest

from medic.geo import TelemetrySample
from medic.onboard import (FolderSource, Frame, JsonlTelemetry, OnboardRunner, Rejected, Spool,
                           upload_fields)


@pytest.fixture
def frames_dir(tmp_path, make_scene):
    folder = tmp_path / "frames"
    folder.mkdir()
    for k in range(6):
        cv2.imwrite(str(folder / f"frame_{k:02d}.jpg"),
                    make_scene(30 + k, potholes=1, cracks=0, shadow=False, paint=False).image)
    return folder


@pytest.fixture
def backend(client):
    """A sender that posts to the in-process backend, like scripts/onboard.py does over HTTP."""
    iid = client.post("/inspections", json={"location": "Bench"}).get_json()["id"]

    def send(fields, name, data):
        resp = client.post(f"/inspections/{iid}/images", content_type="multipart/form-data",
                           data={**fields, "image": (io.BytesIO(data), name)})
        if resp.status_code not in (200, 201):
            raise (Rejected if resp.status_code < 500 else RuntimeError)(resp.get_json().get("error"))
        return resp.get_json()

    return client, iid, send


def test_frame_ids_are_stable():
    a, b = Frame(1_800_000_000.0, "a.jpg", b"same bytes"), Frame(1_800_000_000.0, "b.jpg", b"same bytes")
    assert a.frame_uuid == b.frame_uuid
    assert a.frame_uuid != Frame(1_800_000_001.0, "a.jpg", b"same bytes").frame_uuid


def test_sg14_frames_reach_the_database_with_telemetry(backend, frames_dir, tmp_path):
    client, iid, send = backend
    feed = tmp_path / "telemetry.jsonl"
    now = time.time()
    feed.write_text("".join(json.dumps({"timestamp": now + k * 0.1, "lat": 40.7449 + k * 1e-5,
                                        "lon": -74.0256, "alt_m": 6.0, "heading_deg": 0.0,
                                        "tilt_deg": 0.0}) + "\n" for k in range(-20, 60)))
    log_path = tmp_path / "MEDIC_SG-14_Trial01_ProcessingLog.csv"
    runner = OnboardRunner(FolderSource(frames_dir, fps=20), send, telemetry=JsonlTelemetry(feed),
                           log_path=log_path, spool=Spool(tmp_path / "spool"), report_every=0.1)
    summary = runner.run()

    assert summary["frames_in"] == 6 and summary["processed"] == 6
    assert summary["skipped"] == 0 and summary["failed"] == 0 and summary["waiting_in_spool"] == 0
    images = client.get(f"/inspections/{iid}/images").get_json()
    assert len(images) == 6
    assert all(i["latitude"] is not None and i["altitude_m"] == 6.0 for i in images)
    assert all(i["location_quality"] == "good" for i in images)

    rows = list(csv.DictReader(open(log_path, newline="", encoding="utf-8")))
    assert rows and rows[-1]["processed"] == "6" and rows[-1]["queue_depth"] == "0"
    assert {"frames_in", "skipped", "latency_ms_mean", "ram_percent", "cpu_percent"} <= set(rows[0])


def test_sg14_full_queue_skips_and_counts(frames_dir):
    release = threading.Event()

    def slow_send(fields, name, data):
        release.wait(2)

    runner = OnboardRunner(FolderSource(frames_dir, fps=200), slow_send, queue_size=2)
    threading.Timer(0.4, release.set).start()
    summary = runner.run()
    assert summary["frames_in"] == 6
    assert summary["skipped"] >= 1 and summary["max_queue_depth"] <= 2
    assert summary["processed"] + summary["skipped"] == 6  # every frame is accounted for


def test_sg15_undelivered_frames_are_spooled_then_sent_once(backend, frames_dir, tmp_path):
    client, iid, send = backend
    spool = Spool(tmp_path / "spool")

    def offline(fields, name, data):
        raise ConnectionError("backend not reachable")

    down = OnboardRunner(FolderSource(frames_dir, fps=100), offline, spool=spool, retries=1, retry_wait=0.01)
    summary = down.run()
    assert summary["processed"] == 0 and summary["spooled"] == 6 and len(spool) == 6
    assert client.get(f"/inspections/{iid}/images").get_json() == []

    # the next run starts by sending what was left behind, and a repeat changes nothing
    assert spool.drain(send) == 6 and len(spool) == 0
    assert len(client.get(f"/inspections/{iid}/images").get_json()) == 6
    again = Spool(tmp_path / "again")
    frame = Frame(1_800_000_000.0, "frame.jpg", (frames_dir / "frame_00.jpg").read_bytes())
    for _ in range(2):
        again.put(frame, upload_fields(frame, None))
        again.drain(send)
    assert len(client.get(f"/inspections/{iid}/images").get_json()) == 7


def test_sg15_refused_frames_are_not_retried(backend, tmp_path):
    client, iid, send = backend
    folder = tmp_path / "bad"
    folder.mkdir()
    (folder / "broken.jpg").write_bytes(b"not an image at all")
    calls = []

    def counting(fields, name, data):
        calls.append(name)
        return send(fields, name, data)

    spool = Spool(tmp_path / "spool")
    summary = OnboardRunner(FolderSource(folder, fps=50), counting, spool=spool, retries=3).run()
    assert summary["failed"] == 1 and summary["spooled"] == 0 and len(calls) == 1


def test_upload_fields_leave_out_what_is_not_known():
    frame = Frame(1_800_000_000.0, "f.jpg", b"x")
    assert set(upload_fields(frame, None)) == {"captured_at", "frame_uuid"}
    no_fix = upload_fields(frame, TelemetrySample(1_800_000_000.0, None, None, alt_m=8.0, fix=False))
    assert "latitude" not in no_fix and no_fix["gps_fix"] == "0" and no_fix["altitude_m"] == "8.00"


def test_telemetry_file_is_followed_as_it_grows(tmp_path):
    feed = tmp_path / "t.jsonl"
    feed.write_text('{"timestamp": 100.0, "lat": 1.0, "lon": 2.0}\n{"timestamp": 101.0, "lat"')
    telemetry = JsonlTelemetry(feed)
    assert telemetry.sample_for(101.0).timestamp == 100.0  # the half-written line is not used yet
    with open(feed, "a") as f:
        f.write(': 1.5, "lon": 2.5}\nnot json\n')
    assert telemetry.sample_for(101.0).lat == 1.5
