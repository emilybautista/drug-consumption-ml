"""Tests for the API routes."""

from drugml.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_metrics():
    response = client.get("/api/metrics")
    assert response.status_code == 200
    data = response.json()
    assert len(data["substances"]) == 18
    first_model = data["substances"][0]["models"][0]
    assert len(data["substances"][0]["models"]) == 9
    assert "cvError" in first_model
    assert "cv_error" not in first_model
    assert data["substances"][0]["label"] == "Alcohol"


def test_profiles():
    response = client.get("/api/profiles")
    assert response.status_code == 200
    data = response.json()
    assert len(data["substances"]) == 10
    assert len(data["distances"]) == 10
    assert len(data["distances"][0]) == 10
    assert data["labels"]["meth"] == "Methadone"