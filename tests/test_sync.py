"""MM-10 (remote synchronization), JA-10 (offline recovery), JA-12 (integrity and access)."""

import pytest

from backend.sync import push_pending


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
