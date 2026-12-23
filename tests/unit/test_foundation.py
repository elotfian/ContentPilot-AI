from dataclasses import FrozenInstanceError

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings
from app.adapters.sqlite_store import SQLiteContextStore
from app.domain import Page
from app.main import create_app


def test_default_settings():
    settings = Settings()
    assert settings.external_processing_allowed is False
    assert settings.context_ttl_seconds == 86400
    assert settings.sqlite_path.name == "contexts-dev.sqlite3"


def test_distinct_mode_paths():
    assert Settings().sqlite_path != Settings(app_mode="test").sqlite_path


@pytest.mark.parametrize("value", [0, -1, 86401])
def test_invalid_ttl(value):
    with pytest.raises(ValidationError):
        Settings(context_ttl_seconds=value)


def test_release_is_disabled():
    with pytest.raises(ValidationError):
        Settings(app_mode="release")


def test_env_external_processing_denied(monkeypatch):
    monkeypatch.setenv("EXTERNAL_PROCESSING_ALLOWED", "true")
    with pytest.raises(ValueError):
        Settings.from_env()


def test_env_override(monkeypatch):
    monkeypatch.setenv("APP_MODE", "test")
    monkeypatch.setenv("APP_SCOPE", "synthetic-test")
    monkeypatch.setenv("CONTEXT_TTL_SECONDS", "60")
    monkeypatch.setenv("EXTERNAL_PROCESSING_ALLOWED", "false")
    settings = Settings.from_env()
    assert settings.app_mode == "test"
    assert settings.app_scope == "synthetic-test"
    assert settings.context_ttl_seconds == 60


def test_immutable_page():
    page = Page(1, "Synthetic text")
    with pytest.raises(FrozenInstanceError):
        page.text = "Changed"


def test_openapi_two_business_routes(tmp_path):
    store = SQLiteContextStore(tmp_path / "contexts.sqlite3")
    with TestClient(create_app(Settings(app_mode="test"), store=store), base_url="http://127.0.0.1") as client:
        response = client.get("/openapi.json")
        assert response.status_code == 200
        assert set(response.json()["paths"]) == {"/contexts", "/articles"}
        assert client.post("/contexts").status_code == 415
        assert client.post("/articles").status_code == 415


def test_host_rejected(tmp_path):
    store = SQLiteContextStore(tmp_path / "contexts.sqlite3")
    with TestClient(create_app(Settings(app_mode="test"), store=store), base_url="http://untrusted.example") as client:
        assert client.get("/openapi.json").status_code == 400
