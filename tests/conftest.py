"""Shared pytest fixtures enforcing strict COLAB_MOCK_MODE=1 and isolated temp SQLite DBs.

NEVER allocates real Google Colab compute units during automated testing.
"""

from __future__ import annotations

import inspect
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

_BACKEND_DIR = str(Path(__file__).resolve().parents[1] / "backend")
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from colab_easy2use.config import Settings

_ISOLATED_ENV_KEYS: tuple[str, ...] = (
    "COLAB_AUTH_MODE",
    "COLAB_AUTH_TOKEN",
    "COLAB_AUTH_PLUGIN",
    "COLAB_SESSION_SECRET",
    "COLAB_FORWARD_AUTH_HEADER",
    "COLAB_TRUSTED_PROXIES",
    "COLAB_HOST",
    "COLAB_PORT",
    "COLAB_DATA_DIR",
    "COLAB_DB_PATH",
    "COLAB_CONFIG_DIR",
    "COLAB_HTTP_PROXY",
    "COLAB_HTTPS_PROXY",
    "COLAB_DAILY_CU_CAP",
    "COLAB_SESSION_CU_CAP",
    "COLAB_IDLE_MINUTES",
    "COLAB_GPU_BUSY_PCT",
    "COLAB_MAX_RUNTIME_MINUTES",
    "COLAB_MAX_RETRIES",
    "COLAB_FALLBACK_CHAIN",
    "COLAB_TELEMETRY_INTERVAL",
    "COLAB_TELEMETRY_STALE_S",
    "COLAB_WATCHDOG_INTERVAL",
    "COLAB_SCHEDULER_INTERVAL",
)


@pytest.fixture(autouse=True)
def enforce_mock_and_isolation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Hard safety rail: force COLAB_MOCK_MODE=1 and temp data paths for every test."""
    for key in _ISOLATED_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("COLAB_MOCK_MODE", "1")
    monkeypatch.setenv("COLAB_AUTH_MODE", "none")
    monkeypatch.setenv("COLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("COLAB_DB_PATH", str(tmp_path / "colab_test.db"))


@pytest.fixture
def tmp_db_path(tmp_path: Path) -> Path:
    return tmp_path / "colab_test.db"


@pytest.fixture
def make_settings(tmp_path: Path) -> Callable[..., Settings]:
    def _factory(**overrides: Any) -> Settings:
        data_dir = Path(overrides.pop("data_dir", tmp_path / "data"))
        db_path = Path(overrides.pop("db_path", tmp_path / "colab_test.db"))
        defaults: dict[str, Any] = {
            "host": "127.0.0.1",
            "port": 18990,
            "data_dir": data_dir,
            "db_path": db_path,
            "mock_mode": True,
            "auth_mode": "none",
            "state_cache_ttl_s": 1.0,
            "telemetry_interval_s": 60.0,
            "telemetry_stale_s": 30.0,
            "watchdog_interval_s": 60.0,
            "scheduler_interval_s": 60.0,
            "max_retries": 3,
            "default_daily_cu_cap": 100.0,
            "default_session_cu_cap": 40.0,
            "default_idle_minutes": 45,
            "default_gpu_busy_pct": 5,
            "default_max_runtime_minutes": 720,
        }
        defaults.update(overrides)
        # Never allow tests to disable mock_mode accidentally.
        defaults["mock_mode"] = True
        return Settings(**defaults)

    return _factory


def create_isolated_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    env_overrides: dict[str, str] | None = None,
    settings_overrides: dict[str, Any] | None = None,
    db_path: Path | None = None,
) -> FastAPI:
    """Build a FastAPI app guaranteed to use MockColabProvider + temp SQLite DB."""
    from colab_easy2use.main import create_app

    target_db = db_path or (tmp_path / "colab_test.db")
    target_data = tmp_path / "data"

    env_map: dict[str, str] = {
        "COLAB_MOCK_MODE": "1",
        "COLAB_DATA_DIR": str(target_data),
        "COLAB_DB_PATH": str(target_db),
        # Long background loop intervals so tests drive ticks deterministically.
        "COLAB_TELEMETRY_INTERVAL": "60",
        "COLAB_WATCHDOG_INTERVAL": "60",
        "COLAB_SCHEDULER_INTERVAL": "60",
    }
    if env_overrides:
        env_map.update(env_overrides)
    env_map["COLAB_MOCK_MODE"] = "1"

    for key, value in env_map.items():
        monkeypatch.setenv(key, value)

    sig = inspect.signature(create_app)
    if len(sig.parameters) >= 1:
        settings = Settings.from_env()
        settings.mock_mode = True
        settings.db_path = target_db
        settings.data_dir = target_data
        if settings_overrides:
            for k, v in settings_overrides.items():
                if k == "mock_mode":
                    continue
                setattr(settings, k, v)
        first_param = next(iter(sig.parameters.values()))
        if first_param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            return create_app(settings)
        return create_app(**{first_param.name: settings})
    return create_app()


@dataclass
class RunningAppContext:
    app: FastAPI
    state: Any
    provider: Any
    client: httpx.AsyncClient
    db_path: Path


@pytest.fixture
def app_context_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Async context manager factory yielding a started FastAPI app + MockColabProvider + AsyncClient."""

    @asynccontextmanager
    async def _open(
        *,
        env_overrides: dict[str, str] | None = None,
        settings_overrides: dict[str, Any] | None = None,
        db_path: Path | None = None,
        headers: dict[str, str] | None = None,
    ) -> AsyncIterator[RunningAppContext]:
        resolved_db = db_path or (tmp_path / "colab_test.db")
        app = create_isolated_app(
            tmp_path,
            monkeypatch,
            env_overrides=env_overrides,
            settings_overrides=settings_overrides,
            db_path=resolved_db,
        )
        async with app.router.lifespan_context(app):
            state = app.state.app_state
            provider = state.provider
            assert getattr(provider, "is_mock", False) is True, (
                "SAFETY ABORT: test attempted to run without MockColabProvider!"
            )
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://127.0.0.1:18990",
                headers=headers or {},
            ) as client:
                yield RunningAppContext(
                    app=app,
                    state=state,
                    provider=provider,
                    client=client,
                    db_path=resolved_db,
                )

    return _open


@pytest.fixture
def sync_client_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Sync TestClient factory (useful for WebSocket handshake & pre-accept close code tests)."""

    def _build(
        *,
        env_overrides: dict[str, str] | None = None,
        settings_overrides: dict[str, Any] | None = None,
        db_path: Path | None = None,
    ) -> TestClient:
        app = create_isolated_app(
            tmp_path,
            monkeypatch,
            env_overrides=env_overrides,
            settings_overrides=settings_overrides,
            db_path=db_path,
        )
        return TestClient(app)

    return _build
