"""Simulated mission: geometry checks and an end-to-end run (SYS-03/SYS-04 style, synthetic)."""

import time

import pytest

from backend.database import connect
from backend.missions import run_mission
from medic.geo import Fix, haversine_m, locate_defect
from medic.quality import assess_quality
from medic.simulation import MissionSimulator, compare_with_truth

SMALL = dict(frame_size=(960, 540), altitude_m=6.0, length_m=50.0, potholes=5, cracks=4)


@pytest.fixture(scope="module")
def clean_sim():
    return MissionSimulator(gps_noise_m=0.0, faults=False, seed=3, **SMALL)


def test_true_defect_positions_match_camera_geometry(clean_sim):
    """Pixel -> ground projection from each frame lands on the planted defect."""
    truth = clean_sim.ground_truth()
    checked = 0
    for frame in clean_sim.frames():
        x0, y0 = frame.crop_origin
        frame.telemetry.lat, frame.telemetry.lon = frame.true_lat, frame.true_lon
        frame.telemetry.alt_m = clean_sim.altitude
        for ann, t in zip(clean_sim.scene.annotations, truth):
            x1, y1, x2, y2 = ann.bbox
            cx, cy = (x1 + x2) / 2 - x0, (y1 + y2) / 2 - y0
            if not (0 <= cx < 960 and 0 <= cy < 540):
                continue
            est = locate_defect((cx, cy), clean_sim.camera, Fix(frame.telemetry, 0.0, "good"))
            assert haversine_m(est.lat, est.lon, t.lat, t.lon) < 0.05
            checked += 1
    assert checked >= len(truth)


def test_injected_faults_are_present():
    sim = MissionSimulator(seed=3, **SMALL)
    notes = {}
    for frame in sim.frames():
        if frame.note:
            notes[frame.note] = frame
    assert set(notes) == {"motion blur", "gps dropout", "stale telemetry"}
    assert "blurry" in assess_quality(notes["motion blur"].image).issues
    assert notes["gps dropout"].telemetry.lat is None and not notes["gps dropout"].telemetry.fix
    stale = notes["stale telemetry"]
    assert stale.captured_at - stale.telemetry.timestamp == pytest.approx(0.8)


def test_mission_end_to_end_through_backend(app):
    with connect(app.config["DATABASE"]) as conn:
        iid = conn.execute("INSERT INTO inspections (location, uuid) VALUES ('sim', 'sim-1')").lastrowid
    status = {}
    run_mission(app.config, app.extensions["medic_pipeline"], iid, status, seed=3, delay_s=0, **SMALL)
    assert status["state"] == "complete" and status["frames_done"] == status["frames_total"]

    client = app.test_client()
    images = client.get(f"/inspections/{iid}/images").get_json()
    hazards = client.get(f"/inspections/{iid}/hazards").get_json()
    assert sum(i["skipped_reason"] == "blurry" for i in images) == 1
    assert sum(i["location_quality"] == "unavailable" for i in images) == 1
    assert sum(i["location_quality"] == "stale" for i in images) == 1
    assert client.get(f"/inspections/{iid}").get_json()["status"] == "complete"

    geo = status["geolocation"]
    assert geo["matched"] >= 0.7 * geo["true_defects"]
    assert geo["mean_error_m"] <= 1.5 and geo["max_error_m"] <= 5.0  # SYS-NFR-2 limit is 5 m
    # repeat sightings were merged: not many more hazards than real defects
    assert len(hazards) <= geo["true_defects"] + 3
    assert compare_with_truth([], hazards)["true_defects"] == 0


def test_demo_mission_endpoint(app_factory):
    app = app_factory(DEMO_FRAME_DELAY=0, DEMO_SIM_OPTIONS=dict(SMALL, length_m=20.0))
    client = app.test_client()
    resp = client.post("/missions/demo", json={"seed": 5})
    assert resp.status_code == 202
    iid = resp.get_json()["inspection_id"]
    deadline = time.time() + 60
    while time.time() < deadline:
        status = client.get(f"/missions/{iid}").get_json()
        if status["state"] in ("complete", "failed"):
            break
        time.sleep(0.2)
    assert status["state"] == "complete", status
    assert client.get(f"/inspections/{iid}/images").get_json()
    assert client.get("/missions/9999").status_code == 404
