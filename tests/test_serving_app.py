"""Tests for the FastAPI serving app.

The MLflow scoring server is never started: the app's calls to it (urllib) are faked,
and the TestClient is used without its context manager unless a test is about startup,
so the lifespan does not launch the subprocess.
"""

from email.message import Message
import io
import json
import sys
import urllib.error
import urllib.request

from fastapi.testclient import TestClient
import pytest

from vial_classifier import config
from vial_classifier.serving import app as serving

UPSTREAM = f"http://{config.UPSTREAM_HOST}:{config.UPSTREAM_PORT}"


class FakeResponse:
    """What urllib.request.urlopen returns: a context manager with status, headers, body."""

    def __init__(self, body=b"{}", status=200, content_type="application/json"):
        self.body = body
        self.status = status
        self.headers = Message()
        self.headers["Content-Type"] = content_type

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeProcess:
    """Stands in for the scoring server subprocess."""

    def __init__(self, exit_code=None):
        self.exit_code = exit_code
        self.terminated = False

    def poll(self):
        return self.exit_code

    def terminate(self):
        self.terminated = True
        self.exit_code = -15

    def wait(self, timeout=None):
        return self.exit_code


def http_error(url, code, body=b"", content_type="application/json"):
    headers = Message()
    headers["Content-Type"] = content_type
    return urllib.error.HTTPError(url, code, "error", headers, io.BytesIO(body))


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(serving, "scoring_proc", None)
    return TestClient(serving.app)


class FakeUpstream:
    """The scoring server as seen through urlopen: records each request (a URL or a
    urllib Request) and answers with `answer`, raising it if it is an exception."""

    def __init__(self):
        self.requests: list = []
        self.answer: object = FakeResponse()

    def urlopen(self, request, timeout=None):
        self.requests.append(request)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def upstream(monkeypatch):
    fake = FakeUpstream()
    monkeypatch.setattr(serving.urllib.request, "urlopen", fake.urlopen)
    return fake


# --- /health -----------------------------------------------------------------------


def test_health_is_loading_until_the_scoring_server_answers(client, monkeypatch):
    monkeypatch.setattr(serving, "_upstream_health", lambda: None)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "loading"}


def test_health_is_ok_once_the_scoring_server_answers(client, monkeypatch):
    monkeypatch.setattr(serving, "_upstream_health", lambda: 200)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_is_an_error_when_the_scoring_server_has_exited(client, monkeypatch):
    monkeypatch.setattr(serving, "scoring_proc", FakeProcess(exit_code=1))
    monkeypatch.setattr(serving, "_upstream_health", lambda: 200)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "error"}


def test_upstream_health_returns_the_status_code(upstream):
    upstream.answer = FakeResponse(status=200)

    assert serving._upstream_health() == 200
    assert upstream.requests == [f"{UPSTREAM}/health"]


def test_upstream_health_returns_the_code_of_an_http_error(upstream):
    upstream.answer = http_error(f"{UPSTREAM}/health", 503)

    assert serving._upstream_health() == 503


def test_upstream_health_is_none_when_the_scoring_server_is_unreachable(upstream):
    upstream.answer = urllib.error.URLError("connection refused")

    assert serving._upstream_health() is None


# --- /version ----------------------------------------------------------------------


def test_version_reads_the_exported_version_file(client, monkeypatch, tmp_path):
    version = {"model_version": "3", "trained_at": "2026-11-30T17:00:00+00:00"}
    (tmp_path / "version.json").write_text(json.dumps(version))
    monkeypatch.setattr(config, "EXPORT_DIR", tmp_path)

    assert client.get("/version").json() == version


def test_version_is_unknown_without_an_exported_model(client, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "EXPORT_DIR", tmp_path / "missing")

    response = client.get("/version")

    assert response.status_code == 200
    assert response.json() == {"model_version": "unknown", "trained_at": None}


# --- /invocations and /infer -------------------------------------------------------


@pytest.mark.parametrize("path", ["/invocations", "/infer"])
def test_requests_are_forwarded_unchanged_to_the_scoring_server(client, upstream, path):
    predictions = {"predictions": [1], "confidences": [0.5144], "num_samples": 1}
    upstream.answer = FakeResponse(json.dumps(predictions).encode())
    body = json.dumps({"instances": ["aGVsbG8="]})

    response = client.post(path, content=body, headers={"Content-Type": "application/json"})

    assert response.status_code == 200
    assert response.json() == predictions
    [request] = upstream.requests
    assert request.full_url == f"{UPSTREAM}/invocations"
    assert request.get_method() == "POST"
    assert request.data == body.encode()
    assert request.get_header("Content-type") == "application/json"


def test_raw_image_bodies_keep_their_content_type(client, upstream):
    client.post("/invocations", content=b"\xff\xd8jpeg", headers={"Content-Type": "image/jpeg"})

    [request] = upstream.requests
    assert request.data == b"\xff\xd8jpeg"
    assert request.get_header("Content-type") == "image/jpeg"


def test_scoring_server_errors_are_passed_through(client, upstream):
    upstream.answer = http_error(f"{UPSTREAM}/invocations", 400, b'{"error_code": "BAD_REQUEST"}')

    response = client.post("/invocations", json={"instances": []})

    assert response.status_code == 400
    assert response.json() == {"error_code": "BAD_REQUEST"}


def test_unreachable_scoring_server_is_a_bad_gateway(client, upstream):
    upstream.answer = urllib.error.URLError("connection refused")

    response = client.post("/infer", json={"instances": []})

    assert response.status_code == 502
    assert response.json()["status"] == "error"


# --- /drift ------------------------------------------------------------------------


@pytest.fixture
def drift_calls(monkeypatch):
    calls = {}

    def load_inference_logs(path):
        calls["log_path"] = path
        return []

    monkeypatch.setattr(serving, "load_inference_logs", load_inference_logs)
    monkeypatch.setattr(serving, "load_baseline_stats", lambda: {"baseline": True})

    def detect_drift(logs, days, baseline_stats):
        calls.update(days=days, baseline=baseline_stats)
        return {"overall_drift_detected": False, "num_samples": 0}

    monkeypatch.setattr(serving, "detect_drift", detect_drift)
    return calls


def test_drift_checks_the_inference_log_against_the_baseline(client, drift_calls):
    response = client.get("/drift")

    assert response.status_code == 200
    assert response.json() == {"overall_drift_detected": False, "num_samples": 0}
    assert drift_calls == {
        "log_path": config.INFERENCE_LOG_PATH,
        "days": config.DRIFT_DEFAULT_DAYS,
        "baseline": {"baseline": True},
    }


def test_drift_window_can_be_chosen(client, drift_calls):
    client.get("/drift", params={"days": 30})

    assert drift_calls["days"] == 30


def test_drift_window_must_be_at_least_one_day(client, drift_calls):
    assert client.get("/drift", params={"days": 0}).status_code == 422


# --- the scoring server subprocess ---------------------------------------------------


def test_scoring_server_serves_the_exported_model_on_the_internal_port(monkeypatch, tmp_path):
    started = {}
    registered = []

    def popen(cmd, env):
        started.update(cmd=cmd, env=env)
        return FakeProcess()

    monkeypatch.setattr(serving.subprocess, "Popen", popen)
    monkeypatch.setattr(serving.atexit, "register", registered.append)

    serving.start_scoring_server(tmp_path)

    cmd = started["cmd"]
    assert cmd[:5] == [sys.executable, "-m", "mlflow", "models", "serve"]
    assert cmd[5:7] == ["-m", str(tmp_path)]  # the model to serve
    assert cmd[cmd.index("-p") + 1] == str(config.UPSTREAM_PORT)
    assert cmd[cmd.index("--host") + 1] == config.UPSTREAM_HOST
    assert "--no-conda" in cmd
    # the scoring server finds uvicorn through PATH, so the interpreter's folder leads it
    interpreter_bin = started["env"]["PATH"].split(serving.os.pathsep)[0]
    assert interpreter_bin == serving.os.path.dirname(serving.os.path.abspath(sys.executable))
    assert len(registered) == 1  # stopped at exit even if the app is killed


def test_scoring_server_is_started_with_the_app_and_stopped_with_it(monkeypatch):
    process = FakeProcess()
    monkeypatch.setattr(serving, "start_scoring_server", lambda: process)
    monkeypatch.setattr(serving, "_upstream_health", lambda: 200)

    with TestClient(serving.app) as client:
        assert serving.scoring_proc is process
        assert client.get("/health").status_code == 200
        assert not process.terminated

    assert process.terminated
