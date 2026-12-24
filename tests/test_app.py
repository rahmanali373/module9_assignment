import pytest
from fastapi.testclient import TestClient

from app.main import app
from scripts.evaluate import evaluate


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_VERSION", "1.1.0")
    monkeypatch.setenv("LOG_PATH", str(tmp_path / "test.jsonl"))
    return TestClient(app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "version": "1.1.0"}


def test_valid_request(client):
    response = client.post("/predict", json={"text": "I forgot my password"})
    assert response.status_code == 200
    assert response.json()["label"] == "account"
    assert response.json()["request_id"] == response.headers["X-Request-ID"]


@pytest.mark.parametrize("body", [{}, {"text": ""}, {"text": "  a "}, {"text": "x" * 1001}, {"text": 5}])
def test_invalid_request(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_unknown_version(client, monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "9.9.9")
    assert client.get("/health").status_code == 503


def test_gate_passes_good_candidate():
    assert evaluate("1.1.0")["passed"]


def test_gate_blocks_bad_candidate():
    assert not evaluate("2.0.0")["passed"]
