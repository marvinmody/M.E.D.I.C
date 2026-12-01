"""MM-12 (reports and exports) and JY-11 (geospatial report consistency)."""

import xml.etree.ElementTree as ET

import pytest

KML = "{http://www.opengis.net/kml/2.2}"


@pytest.fixture
def populated(client):
    iid = client.post("/inspections", json={"location": "Hudson St, Hoboken"}).get_json()["id"]
    known = [
        ("pothole", "high", 40.74501, -74.02701),
        ("pothole", "low", 40.74512, -74.02705),
        ("crack", "moderate", 40.74530, -74.02712),
        ("crack", "low", None, None),            # no location, must be counted but not mapped
        ("pothole", "moderate", 40.74540, -74.02720),
    ]
    ids = []
    for cat, sev, lat, lon in known:
        body = {"inspection_id": iid, "category": cat, "severity": sev}
        if lat is not None:
            body.update(latitude=lat, longitude=lon)
        ids.append(client.post("/hazards", json=body).get_json()["id"])
    client.patch(f"/hazards/{ids[4]}", json={"review_status": "dismissed"})
    return iid, ids, known


def test_mm12_json_report_counts_match_records(client, populated):
    iid, ids, _ = populated
    report = client.get(f"/inspections/{iid}/report?format=json").get_json()
    s = report["summary"]
    assert s["hazards"] == 4 and s["dismissed"] == 1
    assert s["by_category"] == {"pothole": 2, "crack": 2}
    assert s["by_severity"] == {"high": 1, "moderate": 1, "low": 2, "uncertain": 0}
    assert s["without_location"] == 1
    # worst first
    assert report["hazards"][0]["id"] == ids[0]
    assert [h["severity"] for h in report["hazards"]] == ["high", "moderate", "low", "low"]


def test_mm12_html_report_lists_every_active_hazard(client, populated):
    iid, ids, _ = populated
    resp = client.get(f"/inspections/{iid}/report")
    assert resp.status_code == 200 and resp.mimetype == "text/html"
    html = resp.get_data(as_text=True)
    for hid in ids[:4]:
        assert f"#{hid}" in html
    assert f"#{ids[4]}<" not in html  # dismissed
    assert "no usable location" in html


def test_jy11_geojson_coordinates_are_lon_lat(client, populated):
    iid, ids, known = populated
    resp = client.get(f"/inspections/{iid}/export.geojson")
    assert resp.mimetype == "application/geo+json"
    assert "attachment" in resp.headers["Content-Disposition"]
    data = resp.get_json()
    assert data["type"] == "FeatureCollection"
    assert data["medic"]["skipped_without_location"] == 1
    by_id = {f["properties"]["id"]: f for f in data["features"]}
    assert set(by_id) == {ids[0], ids[1], ids[2]}
    for hid, (cat, sev, lat, lon) in zip(ids[:3], known[:3]):
        f = by_id[hid]
        assert f["geometry"]["coordinates"] == [lon, lat]
        assert f["properties"]["category"] == cat and f["properties"]["severity"] == sev


def test_jy11_kml_parses_and_matches_records(client, populated):
    iid, ids, known = populated
    resp = client.get(f"/inspections/{iid}/export.kml")
    assert resp.mimetype == "application/vnd.google-earth.kml+xml"
    root = ET.fromstring(resp.data)
    placemarks = root.findall(f".//{KML}Placemark")
    assert len(placemarks) == 3
    for pm in placemarks:
        hid = int(pm.find(f"{KML}name").text.split("#")[1])
        lon, lat, _ = (float(v) for v in pm.find(f".//{KML}coordinates").text.split(","))
        _, _, exp_lat, exp_lon = known[ids.index(hid)]
        assert lat == pytest.approx(exp_lat, abs=1e-7) and lon == pytest.approx(exp_lon, abs=1e-7)


def test_reports_for_unknown_inspection_404(client):
    for path in ("report", "export.geojson", "export.kml"):
        assert client.get(f"/inspections/77/{path}").status_code == 404


def test_kml_escapes_text(client):
    iid = client.post("/inspections", json={"location": "Main St & 5th <test>"}).get_json()["id"]
    client.post("/hazards", json={"inspection_id": iid, "category": "crack", "severity": "low",
                                  "latitude": 40.7, "longitude": -74.0})
    ET.fromstring(client.get(f"/inspections/{iid}/export.kml").data)  # must still be valid XML
