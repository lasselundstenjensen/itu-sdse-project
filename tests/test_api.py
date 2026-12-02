import json

from fastapi import Response

from vial_classifier.serving import api


def test_root_returns_current_get_endpoint_results(monkeypatch):
    results = {
        "health": {"status": "loading"},
        "version": {"model_version": "1.2.3", "trained_at": "2025-01-01"},
        "drift": {"overall_drift_detected": True, "num_samples": 5},
    }
    calls = []

    def fake_health():
        calls.append("health")
        return Response(
            content=json.dumps(results["health"]),
            status_code=503,
            media_type="application/json",
        )

    def fake_version():
        calls.append("version")
        return results["version"]

    def fake_drift():
        calls.append("drift")
        return results["drift"]

    monkeypatch.setattr(api, "health", fake_health)
    monkeypatch.setattr(api, "version", fake_version)
    monkeypatch.setattr(api, "drift", fake_drift)

    response = api.root()

    assert response["endpoints"] == results
    assert response["prediction_endpoints"] == {
        "predictions": "POST /invocations",
        "inference": "POST /infer",
    }
    assert calls == ["health", "version", "drift"]
