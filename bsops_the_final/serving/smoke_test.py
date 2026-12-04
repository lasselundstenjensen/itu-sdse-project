"""Smoke test against a running serving API (local by default).

Waits for /health, sends one test image to /infer as base64 (the portable contract -
the server can also take file paths, but those only work when the file is on the
server's machine), checks /version and /health, then runs the drift check both
locally and via the /drift endpoint.

Start the API first (python -m bsops_the_final.serving), then from the project root:
    python -m bsops_the_final.serving.smoke_test [BASE_URL]
"""

import base64
from pathlib import Path
from pprint import pprint
import sys
import time
from urllib.parse import urlparse

import pandas as pd
import requests

from ..cfg import drift_default_days, inference_log_path, port, test_data_dir, test_metadata_path
from .drift import detect_drift, load_baseline_stats, load_inference_logs


def wait_until_ready(base_url):
    # Wait for the scoring server to come up (loading torch takes a while)
    for attempt in range(120):
        try:
            r = requests.get(f"{base_url}/health", timeout=5)
            print(f"[{attempt}] /health -> {r.status_code} {r.text.strip()}")
            if r.status_code == 200:
                print("Model server is ready!")
                return
            if r.status_code == 503 and r.headers.get("content-type", "").startswith(
                "application/json"
            ):
                if r.json().get("status") == "error":
                    raise RuntimeError(f"Scoring server failed to start: {r.text.strip()}")
        except requests.RequestException:
            print(f"[{attempt}] waiting for the API server...")
        time.sleep(2)
    raise TimeoutError(f"Model server at {base_url} did not become ready in time")


def test_endpoint(base_url, expected_tag=None):
    test_metadata = pd.read_csv(test_metadata_path)
    sample_file = test_metadata.iloc[0]["filename"]
    sample_label = int(test_metadata.iloc[0]["class"])
    print(f"Sample image: {sample_file} (label={sample_label})")

    with open(Path(test_data_dir) / sample_file, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()

    payload = {"instances": [img_b64]}

    r = requests.post(f"{base_url}/infer", json=payload, timeout=60)
    print("POST /infer ->", r.status_code)
    r.raise_for_status()
    infer_data = r.json()
    pprint(infer_data)
    preds = infer_data.get("predictions") if isinstance(infer_data, dict) else None
    # The server nests the result: {"predictions": {"predictions": [...], "confidences": [...], ...}}
    if isinstance(preds, dict):
        preds = preds.get("predictions")
    if not isinstance(preds, list) or len(preds) != 1:
        raise AssertionError(f"Unexpected /infer response: {infer_data}")

    r_ver = requests.get(f"{base_url}/version", timeout=10)
    r_ver.raise_for_status()
    ver_data = r_ver.json()
    print("GET /version ->", ver_data)
    if not isinstance(ver_data, dict) or "model_version" not in ver_data:
        raise AssertionError(f"Unexpected /version response: {ver_data}")
    if expected_tag and ver_data.get("image_tag") != expected_tag:
        raise AssertionError(
            f"Image tag mismatch: expected {expected_tag!r}, got {ver_data.get('image_tag')!r}"
        )

    r_health = requests.get(f"{base_url}/health", timeout=10)
    r_health.raise_for_status()
    health_data = r_health.json()
    print("GET /health  ->", health_data)
    if health_data != {"status": "ok"}:
        raise AssertionError(f"Unexpected /health response: {health_data}")


def is_local(base_url):
    return urlparse(base_url).hostname in {"localhost", "127.0.0.1", "::1"}


def check_drift(base_url):
    # The inference log lives on the server's disk, so the local check only makes
    # sense when the server runs on this machine
    if is_local(base_url):
        logs = load_inference_logs(inference_log_path)
        print(f"Logged requests: {len(logs)}")
        pprint(logs[-3:])

        baseline = load_baseline_stats()
        drift_results = detect_drift(logs, days=drift_default_days, baseline_stats=baseline)
        print("\nDrift check results:")
        pprint(drift_results)

        if drift_results["overall_drift_detected"]:
            print("\n!! Drift detected - time to retrain and redeploy")
        else:
            print("\nNo drift detected")
    else:
        print("Remote target: skipping local drift check (inference log is not on this machine)")

    # The endpoint does the same check over HTTP
    r_drift = requests.get(f"{base_url}/drift", timeout=30)
    r_drift.raise_for_status()
    drift_http = r_drift.json()
    print("\nGET /drift ->")
    pprint(drift_http)
    if not isinstance(drift_http, dict) or "overall_drift_detected" not in drift_http:
        raise AssertionError(f"Unexpected /drift response: {drift_http}")


def main(base_url=f"http://localhost:{port}", expected_tag=None):
    wait_until_ready(base_url)
    test_endpoint(base_url, expected_tag=expected_tag)
    check_drift(base_url)


if __name__ == "__main__":
    main(*sys.argv[1:3])
