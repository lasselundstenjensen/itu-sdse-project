"""Tests for the endpoint checker (requests is faked, no server needed)."""

import base64
import json

import pytest
import requests

from vial_classifier import config
from vial_classifier.serving import check_endpoint

BASE_URL = "http://localhost:5001"


class FakeHTTPResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self.payload = payload if payload is not None else {}
        self.text = json.dumps(self.payload)

    def json(self):
        return self.payload


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(check_endpoint.time, "sleep", sleeps.append)
    return sleeps


@pytest.fixture
def http(monkeypatch):
    """Fake requests.get/post: answers are queued per URL, every call is recorded."""

    class FakeHTTP:
        def __init__(self):
            self.calls = []
            self.answers = {}

        def answer(self, url, *responses):
            self.answers[url] = list(responses)

        def _respond(self, url):
            queue = self.answers[url]
            response = queue.pop(0) if len(queue) > 1 else queue[0]
            if isinstance(response, Exception):
                raise response
            return response

        def get(self, url, timeout=None):
            self.calls.append(("GET", url, None))
            return self._respond(url)

        def post(self, url, json=None, timeout=None):
            self.calls.append(("POST", url, json))
            return self._respond(url)

    fake = FakeHTTP()
    monkeypatch.setattr(check_endpoint.requests, "get", fake.get)
    monkeypatch.setattr(check_endpoint.requests, "post", fake.post)
    return fake


@pytest.fixture
def test_images(tmp_path, monkeypatch):
    """A test-image folder with metadata.csv listing two images."""
    (tmp_path / "first.jpg").write_bytes(b"first-image")
    (tmp_path / "second.jpg").write_bytes(b"second-image")
    metadata = tmp_path / "metadata.csv"
    metadata.write_text("filename,class\nfirst.jpg,0\nsecond.jpg,1\n")
    monkeypatch.setattr(config, "TEST_DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "TEST_METADATA_PATH", metadata)
    return tmp_path


# --- waiting for the server ----------------------------------------------------------


def test_wait_returns_as_soon_as_health_is_ok(http, no_sleep):
    http.answer(
        f"{BASE_URL}/health",
        FakeHTTPResponse(503, {"status": "loading"}),
        FakeHTTPResponse(200, {"status": "ok"}),
    )

    check_endpoint.wait_for_server(BASE_URL)

    assert len(http.calls) == 2
    assert len(no_sleep) == 1  # no sleep after the successful check


def test_wait_keeps_trying_while_the_server_is_unreachable(http):
    http.answer(
        f"{BASE_URL}/health",
        requests.ConnectionError("refused"),
        FakeHTTPResponse(200, {"status": "ok"}),
    )

    check_endpoint.wait_for_server(BASE_URL)

    assert len(http.calls) == 2


def test_wait_gives_up_after_max_attempts_without_raising(http):
    # It only reports: the checks that follow show what is wrong
    http.answer(f"{BASE_URL}/health", FakeHTTPResponse(503, {"status": "loading"}))

    check_endpoint.wait_for_server(BASE_URL, max_attempts=3)

    assert len(http.calls) == 3


# --- the requests it sends ------------------------------------------------------------


def test_sample_image_is_the_first_test_image_sent_as_base64(http, test_images):
    http.answer(f"{BASE_URL}/infer", FakeHTTPResponse(200, {"predictions": [1]}))

    check_endpoint.send_sample_image(BASE_URL)

    [(method, url, payload)] = http.calls
    assert (method, url) == ("POST", f"{BASE_URL}/infer")
    assert payload == {"instances": [base64.b64encode(b"first-image").decode()]}


def test_version_health_and_drift_are_requested(http):
    for path in ("/version", "/health", "/drift"):
        http.answer(f"{BASE_URL}{path}", FakeHTTPResponse(200, {"path": path}))

    check_endpoint.show_version_and_health(BASE_URL)
    check_endpoint.show_drift(BASE_URL)

    assert [url for _, url, _ in http.calls] == [
        f"{BASE_URL}/version",
        f"{BASE_URL}/health",
        f"{BASE_URL}/drift",
    ]


def test_main_runs_the_checks_in_order(monkeypatch):
    calls = []
    for step in ("wait_for_server", "send_sample_image", "show_version_and_health", "show_drift"):
        monkeypatch.setattr(check_endpoint, step, lambda url, step=step: calls.append((step, url)))

    check_endpoint.main(base_url="https://example.test")

    assert calls == [
        ("wait_for_server", "https://example.test"),
        ("send_sample_image", "https://example.test"),
        ("show_version_and_health", "https://example.test"),
        ("show_drift", "https://example.test"),
    ]
