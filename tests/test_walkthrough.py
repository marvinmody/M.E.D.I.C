"""Frame walkthrough page and its step data."""

import io

import cv2

LAT0, LON0 = 40.7436, -74.0279


def upload(client, iid, image_bytes, **fields):
    data = {k: str(v) for k, v in fields.items()}
    data["image"] = (io.BytesIO(image_bytes), "frame.jpg")
    resp = client.post(f"/inspections/{iid}/images", data=data, content_type="multipart/form-data")
    assert resp.status_code == 201
    return resp.get_json()["image"]["id"]


def test_walkthrough_explains_every_step(client, make_scene, jpeg_bytes):
    iid = client.post("/inspections", json={"location": "Hudson St"}).get_json()["id"]
    scene = make_scene(11, potholes=2, cracks=1, shadow=False, paint=True)
    first = upload(client, iid, jpeg_bytes(scene.image), captured_at=100, latitude=LAT0, longitude=LON0,
                   altitude_m=6, heading_deg=13, tilt_deg=0)
    second = upload(client, iid, jpeg_bytes(make_scene(3).image))

    assert client.get(f"/frames/{first}").status_code == 200
    d = client.get(f"/images/{first}/walkthrough").get_json()
    assert d["frame"]["index"] == 1 and d["frame"]["count"] == 2 and d["frame"]["next_id"] == second
    assert d["detector"]["has_maps"] is True
    assert d["quality"]["ok"] and d["surface"]["pavement_pct"] > 50
    assert d["potholes"]["found"] >= 2
    assert any(x["outcome"] == "reported" for x in d["decisions"])
    assert len(d["footprint"]) == 4 and d["aircraft"] == [LAT0, LON0]

    # same defects the upload stored, each linked to its database record
    stored = client.get(f"/inspections/{iid}/hazards").get_json()
    located = [h for h in stored if h["latitude"] is not None]
    assert len(d["defects"]) == len(located)
    for x in d["defects"]:
        assert x["record"] is not None and x["m_per_px"] > 0 and x["offset"] is not None

    for name in d["stages"]:
        resp = client.get(f"/images/{first}/stage/{name}.jpg")
        assert resp.status_code == 200 and resp.data[:2] == b"\xff\xd8", name
    assert client.get(f"/images/{first}/defect/0.jpg").status_code == 200
    assert client.get(f"/images/{first}/defect/99.jpg").status_code == 404
    assert client.get(f"/images/{first}/stage/secret.jpg").status_code == 404


def test_walkthrough_for_frame_without_gps_or_skipped(client, make_scene, jpeg_bytes):
    iid = client.post("/inspections", json={"location": "Hudson St"}).get_json()["id"]
    no_gps = upload(client, iid, jpeg_bytes(make_scene(5, potholes=1, cracks=0).image), altitude_m=6)
    d = client.get(f"/images/{no_gps}/walkthrough").get_json()
    assert d["aircraft"] is None and d["footprint"] is None
    assert all(x["location"]["latitude"] is None for x in d["defects"])
    assert all(x["record"] is not None for x in d["defects"])  # matched by frame and box

    blurred = cv2.GaussianBlur(make_scene(2).image, (0, 0), 4)
    skipped = upload(client, iid, jpeg_bytes(blurred))
    d = client.get(f"/images/{skipped}/walkthrough").get_json()
    assert d["frame"]["skipped_reason"] == "blurry" and not d["quality"]["ok"]


def test_walkthrough_unknown_frame_404(client):
    assert client.get("/frames/42").status_code == 404
    assert client.get("/images/42/walkthrough").status_code == 404
