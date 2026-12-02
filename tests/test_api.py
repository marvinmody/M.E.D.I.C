"""Backend API: Table XXXVII acceptance specs, MM-06 to MM-09, MM-13 and MM-14."""

import sqlite3
import uuid

import pytest

from backend.database import connect


def make_inspection(client, location="Castle Point Ave, Hoboken"):
    resp = client.post("/inspections", json={"location": location})
    assert resp.status_code == 201
    return resp.get_json()["id"]


# ---- Table XXXVII: existing endpoint acceptance specifications

def test_health_returns_200_and_status(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "ok" and body["project"] == "MEDIC"
    assert body["detector"]["name"] == "baseline-opencv"


def test_list_inspections_returns_200(client):
    make_inspection(client)
    resp = client.get("/inspections")
    assert resp.status_code == 200 and len(resp.get_json()) == 1


def test_create_inspection_valid_location_returns_201(client):
    resp = client.post("/inspections", json={"location": "Hudson St, Hoboken"})
    assert resp.status_code == 201
    body = resp.get_json()
    assert body["status"] == "pending" and uuid.UUID(body["uuid"])


def test_create_inspection_missing_location_returns_400(client):
    assert client.post("/inspections", json={}).status_code == 400
    assert client.post("/inspections", json={"location": "   "}).status_code == 400


def test_list_hazards_returns_200(client):
    assert client.get("/hazards").status_code == 200


def test_create_hazard_valid_returns_201(client):
    iid = make_inspection(client)
    resp = client.post("/hazards", json={"inspection_id": iid, "category": "pothole",
                                         "severity": "medium", "latitude": 40.744,
                                         "longitude": -74.0324})
    assert resp.status_code == 201
    stored = client.get(f"/hazards/{resp.get_json()['id']}").get_json()
    assert stored["severity"] == "moderate"  # "medium" from the old README is accepted


def test_create_hazard_missing_field_returns_400(client):
    iid = make_inspection(client)
    assert client.post("/hazards", json={"inspection_id": iid, "category": "crack"}).status_code == 400


def test_create_hazard_unknown_inspection_returns_404(client):
    resp = client.post("/hazards", json={"inspection_id": 999, "category": "crack", "severity": "low"})
    assert resp.status_code == 404


# ---- MM-06: validation

@pytest.mark.parametrize("body,status", [
    ("{not json", 400),
    ({"inspection_id": 1, "category": "manhole", "severity": "low"}, 400),
    ({"inspection_id": 1, "category": "pothole", "severity": "extreme"}, 400),
    ({"inspection_id": "abc", "category": "pothole", "severity": "low"}, 400),
    ({"inspection_id": True, "category": "pothole", "severity": "low"}, 400),
    ({"inspection_id": 1, "category": "pothole", "severity": "low", "latitude": 95, "longitude": 0}, 400),
    ({"inspection_id": 1, "category": "pothole", "severity": "low", "latitude": 40.7}, 400),
])
def test_mm06_invalid_hazard_requests_rejected(client, body, status):
    make_inspection(client)
    if isinstance(body, str):
        resp = client.post("/hazards", data=body, content_type="application/json")
    else:
        resp = client.post("/hazards", json=body)
    assert resp.status_code == status
    assert "error" in resp.get_json()
    assert client.get("/hazards").get_json() == []  # nothing was stored


def test_mm06_unknown_ids_return_404(client):
    assert client.get("/inspections/42").status_code == 404
    assert client.get("/inspections/42/hazards").status_code == 404
    assert client.get("/hazards/42").status_code == 404
    assert client.get("/no/such/route").status_code == 404


# ---- MM-07: relationships

def test_mm07_hundred_records_keep_their_relationships(client):
    a, b = make_inspection(client, "A"), make_inspection(client, "B")
    for i in range(100):
        client.post("/hazards", json={"inspection_id": a if i % 2 else b,
                                      "category": "pothole" if i % 3 else "crack", "severity": "low"})
    hazards_a = client.get(f"/inspections/{a}/hazards").get_json()
    hazards_b = client.get(f"/inspections/{b}/hazards").get_json()
    assert len(hazards_a) == 50 and len(hazards_b) == 50
    assert all(h["inspection_id"] == a for h in hazards_a)
    assert len({h["uuid"] for h in hazards_a + hazards_b}) == 100


def test_mm07_duplicate_uuid_rejected(client):
    iid = make_inspection(client)
    body = {"inspection_id": iid, "category": "crack", "severity": "low", "uuid": "fixed-id-1"}
    assert client.post("/hazards", json=body).status_code == 201
    assert client.post("/hazards", json=body).status_code == 409
    assert len(client.get("/hazards").get_json()) == 1


def test_mm07_foreign_keys_enforced(app):
    with pytest.raises(sqlite3.IntegrityError):
        with connect(app.config["DATABASE"]) as conn:
            conn.execute("INSERT INTO hazards (inspection_id, category, severity, uuid) "
                         "VALUES (777, 'crack', 'low', 'x')")


# ---- MM-08: persistence across a restart

def test_mm08_records_survive_restart(app_factory):
    first = app_factory().test_client()
    iid = make_inspection(first)
    for i in range(100):
        first.post("/hazards", json={"inspection_id": iid, "category": "crack", "severity": "high",
                                     "latitude": 40.74 + i * 1e-5, "longitude": -74.03,
                                     "description": f"record {i}"})
    before = first.get("/hazards").get_json()

    restarted = app_factory().test_client()  # same database file, new app
    after = restarted.get("/hazards").get_json()
    assert after == before and len(after) == 100


# ---- MM-09: failure handling

def test_mm09_failed_transaction_leaves_no_partial_record(app):
    with pytest.raises(sqlite3.IntegrityError):
        with connect(app.config["DATABASE"]) as conn:
            conn.execute("INSERT INTO inspections (location, uuid) VALUES ('half done', 'u-1')")
            conn.execute("INSERT INTO inspections (location, uuid) VALUES ('dup', 'u-1')")
    with connect(app.config["DATABASE"]) as conn:
        assert conn.execute("SELECT COUNT(*) FROM inspections").fetchone()[0] == 0


def test_mm09_database_unavailable_is_reported_not_hidden(app, tmp_path):
    client = app.test_client()
    app.config["DATABASE"] = str(tmp_path / "missing-dir" / "nested" / "x.db")
    resp = client.post("/inspections", json={"location": "somewhere"})
    assert resp.status_code == 500
    assert resp.get_json()["error"] == "internal error"


def test_legacy_database_is_upgraded_in_place(app_factory, tmp_path):
    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE inspections (id INTEGER PRIMARY KEY AUTOINCREMENT, location TEXT NOT NULL,
            inspected_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, status TEXT NOT NULL DEFAULT 'pending');
        CREATE TABLE hazards (id INTEGER PRIMARY KEY AUTOINCREMENT, inspection_id INTEGER NOT NULL,
            category TEXT NOT NULL, severity TEXT NOT NULL, description TEXT DEFAULT '',
            latitude REAL, longitude REAL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        INSERT INTO inspections (location) VALUES ('Hoboken, NJ');
        INSERT INTO hazards (inspection_id, category, severity) VALUES (1, 'pothole', 'medium');
    """)
    conn.commit()
    conn.close()
    client = app_factory(DATABASE=str(path)).test_client()
    hazards = client.get("/hazards").get_json()
    assert len(hazards) == 1 and hazards[0]["uuid"] and hazards[0]["category"] == "pothole"


# ---- MM-13 and MM-14: logging, access control and configuration

def test_mm14_api_key_protects_writes(app_factory):
    client = app_factory(API_KEY="s3cret-key").test_client()
    assert client.post("/inspections", json={"location": "x"}).status_code == 401
    assert client.post("/inspections", json={"location": "x"},
                       headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/inspections", json={"location": "x"},
                       headers={"X-API-Key": "s3cret-key"}).status_code == 201
    assert client.get("/inspections").status_code == 200
    assert client.get("/health").get_json()["auth_required"] is True


def test_mm13_errors_logged_without_secrets(app_factory, tmp_path):
    app = app_factory(API_KEY="s3cret-key")
    client = app.test_client()
    client.post("/inspections", json={"location": "x"}, headers={"X-API-Key": "guess-123"})
    client.post("/hazards", json={"inspection_id": 5}, headers={"X-API-Key": "s3cret-key"})
    log_text = (tmp_path / "logs" / "medic.log").read_text()
    assert "401" in log_text and "400" in log_text
    assert "s3cret-key" not in log_text and "guess-123" not in log_text


def test_mm14_debug_mode_off_by_default(app):
    assert app.debug is False


def test_mm13_unexpected_errors_hide_details(app):
    @app.get("/boom")
    def boom():
        raise RuntimeError("database password is hunter2")

    resp = app.test_client().get("/boom")
    assert resp.status_code == 500
    assert "hunter2" not in resp.get_data(as_text=True)
    assert "error_id" in resp.get_json()


def test_dashboard_page_served(client):
    resp = client.get("/")
    assert resp.status_code == 200 and b"MEDIC" in resp.data
    assert client.get("/static/js/dashboard.js").status_code == 200
    assert client.get("/static/css/dashboard.css").status_code == 200
    assert client.get("/static/js/severity.js").status_code == 200


def test_inspections_say_whether_they_are_a_demo_flight_or_photos(client):
    iid = make_inspection(client)
    demo = client.post("/missions/demo", json={"seed": 5}).get_json()["inspection_id"]
    kinds = {i["id"]: i["kind"] for i in client.get("/inspections").get_json()}
    assert kinds[iid] == "photos" and kinds[demo] == "demo"
    assert client.get(f"/inspections/{iid}").get_json()["kind"] == "photos"
    assert client.get(f"/inspections/{demo}").get_json()["kind"] == "demo"


def test_inspection_list_counts_high_severity(client):
    iid = make_inspection(client)
    for severity in ("high", "high", "low"):
        resp = client.post("/hazards", json={"inspection_id": iid, "category": "pothole",
                                             "severity": severity, "description": "test"})
        assert resp.status_code == 201
    row = client.get("/inspections").get_json()[0]
    assert row["hazard_count"] == 3 and row["high_count"] == 2


def test_demo_flight_shares_the_detector_unless_told_otherwise(app_factory):
    app = app_factory(DEMO_DETECTOR="same")
    assert app.extensions["medic_demo_pipeline"] is app.extensions["medic_pipeline"]
    body = app.test_client().get("/health").get_json()
    assert body["demo_detector"]["name"] == body["detector"]["name"] == "baseline-opencv"
