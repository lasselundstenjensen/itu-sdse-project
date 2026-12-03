from fastapi.testclient import TestClient
from vial_classifier.serve import app
from unittest.mock import patch


def test_health_ok():
 client= TestClient(app)
 with patch("vial_classifier.serve._upstream_health", return_value=200):
    response = client.get("/health")
 assert response.status_code == 200
 assert response.json() == {"status": "ok"}

def test_health_loading():
  client= TestClient(app)
  with patch("vial_classifier.serve._scoring_proc", None):
   with patch("vial_classifier.serve._upstream_health", return_value=None):
      response = client.get("/health")
  assert response.status_code == 503
  assert response.json() == {"status": "loading"} 

def test_health_error():
    client = TestClient(app)

    with patch("vial_classifier.serve._scoring_proc") as fake_proc:
        fake_proc.poll.return_value = 1
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "error"}

