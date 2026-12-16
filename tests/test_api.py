import json
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from src.deployment import serve


@pytest.fixture
def client(monkeypatch):
    # serve.py normally starts the real scoring server when the app starts.
    # This variable tells it to skip that, we only test the endpoints here
    monkeypatch.setenv("SKIP_SCORING_SERVER", "1")
    with TestClient(serve.app) as c:
        yield c


def test_health_is_loading_without_scoring_server(client):
    # nothing is running on the scoring port, so health should say loading
    r = client.get("/health")
    assert r.status_code == 503
    assert r.json() == {"status": "loading"}


def test_version_unknown_without_version_file(client, monkeypatch, tmp_path):
    # point the model folder to an empty temp folder
    monkeypatch.setattr(serve, "MODEL_PATH", str(tmp_path))
    r = client.get("/version")
    assert r.status_code == 200
    assert r.json() == {"model_version": "unknown", "trained_at": None}


def test_version_reads_version_file(client, monkeypatch, tmp_path):
    # write a fake version.json in the temp folder and see if it gets returned
    info = {"model_version": "2", "trained_at": "2026-12-16T10:00:00+00:00"}
    (tmp_path / "version.json").write_text(json.dumps(info))
    monkeypatch.setattr(serve, "MODEL_PATH", str(tmp_path))
    r = client.get("/version")
    assert r.status_code == 200
    assert r.json() == info


def test_drift_without_logs(client, monkeypatch, tmp_path):
    # point the log and baseline to files that don't exist
    monkeypatch.setattr(serve, "inference_log_path", str(tmp_path / "no_log.json"))
    monkeypatch.setattr(serve, "drift_baseline_stats_path", str(tmp_path / "no_baseline.json"))
    r = client.get("/drift")
    assert r.status_code == 200
    body = r.json()
    assert body["overall_drift_detected"] is False
    assert body["num_samples"] == 0
    assert body["error"] == "No logs found"


def test_drift_counts_logged_requests(client, monkeypatch, tmp_path):
    # 3 fake requests in the log, there is no baseline so it can only count them.
    # The drift logic itself is tested in test_drift.py
    now = datetime.now(timezone.utc).isoformat()
    logs = [{"timestamp": now, "prediction": 1, "confidence": 0.9} for _ in range(3)]
    log_file = tmp_path / "inference_log.json"
    log_file.write_text(json.dumps(logs))
    monkeypatch.setattr(serve, "inference_log_path", str(log_file))
    monkeypatch.setattr(serve, "drift_baseline_stats_path", str(tmp_path / "no_baseline.json"))
    r = client.get("/drift")
    assert r.status_code == 200
    assert r.json()["num_samples"] == 3


def test_infer_returns_502_without_scoring_server(client):
    # /infer forwards to the scoring server, with none running it should fail with 502
    r = client.post("/infer", json={"instances": []})
    assert r.status_code == 502
    assert r.json()["status"] == "error"