"""Integration tests for FastAPI webhook endpoints."""

from fastapi.testclient import TestClient

from app import main
from app.config import Settings
from app.storage import CallbackStorage, normalize_database_url


def test_health_endpoint():
    client = TestClient(main.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_schedule_context_webhook():
    client = TestClient(main.app)
    resp = client.post(
        "/webhook/schedule-context",
        json={"timestamp": "2026-12-04T10:15:00+05:30"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["state"] == "office"
    assert "at work" in data["reason_summary"]
    assert "Spait Infotech" not in data["system_prompt"]
    assert "system_prompt" in data


def test_schedule_context_invalid_timestamp():
    client = TestClient(main.app)
    resp = client.post(
        "/webhook/schedule-context",
        json={"timestamp": "not-a-timestamp"},
    )
    assert resp.status_code == 400


def test_log_callback_webhook(tmp_path, monkeypatch):
    db_file = tmp_path / "callbacks.db"
    json_file = tmp_path / "callbacks.json"

    monkeypatch.setattr(
        main,
        "get_storage",
        lambda: CallbackStorage(
            sqlite_path=str(db_file),
            json_path=str(json_file),
            google_sheets_webhook_url="",
        ),
    )

    client = TestClient(main.app)
    resp = client.post(
        "/webhook/log-callback",
        json={
            "caller_name": "Arun",
            "reason": "Project sync",
            "caller_phone": "+919876543210",
            "notes": "Call back after 7 PM",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "saved"
    assert body["tool"] == "log_callback_note"
    assert body["callback"]["caller_name"] == "Arun"
    assert body["callback"]["reason"] == "Project sync"

    list_resp = client.get("/callbacks")
    assert list_resp.status_code == 200
    callbacks = list_resp.json()["callbacks"]
    assert len(callbacks) == 1
    assert callbacks[0]["caller_name"] == "Arun"


def test_webhook_secret_enforcement(monkeypatch):
    monkeypatch.setattr(main, "settings", Settings(webhook_secret="super-secret-123"))

    client = TestClient(main.app)

    # Missing secret -> 401
    resp_missing = client.post("/webhook/schedule-context", json={})
    assert resp_missing.status_code == 401

    # Invalid secret -> 401
    resp_invalid = client.post(
        "/webhook/schedule-context",
        json={},
        headers={"X-Webhook-Secret": "wrong"},
    )
    assert resp_invalid.status_code == 401

    # Valid X-Webhook-Secret -> 200
    resp_header = client.post(
        "/webhook/schedule-context",
        json={"timestamp": "2026-12-04T10:15:00+05:30"},
        headers={"X-Webhook-Secret": "super-secret-123"},
    )
    assert resp_header.status_code == 200

    # Valid Authorization: Bearer <secret> -> 200
    resp_bearer = client.post(
        "/webhook/schedule-context",
        json={"timestamp": "2026-12-04T10:15:00+05:30"},
        headers={"Authorization": "Bearer super-secret-123"},
    )
    assert resp_bearer.status_code == 200


def test_database_url_normalization():
    assert (
        normalize_database_url("postgres://user:pass@host:5432/db")
        == "postgresql://user:pass@host:5432/db"
    )
    assert (
        normalize_database_url("postgresql://user:pass@host:5432/db")
        == "postgresql://user:pass@host:5432/db"
    )
    assert normalize_database_url("") is None
    assert normalize_database_url(None) is None
