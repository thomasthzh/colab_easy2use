"""Shared strictly 0-CU in-process Mock Server fixture helpers for Playwright E2E (G3/G4)."""

from __future__ import annotations

import os
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI

from colab_easy2use.config import Settings
from colab_easy2use.main import create_app


def launch_browser(playwright: Any) -> Any:
    """Launch headless Chromium, falling back cleanly to installed system Chrome/Edge if bundled shell is absent."""
    last_exc: Exception | None = None
    for kwargs in (
        {"headless": True},
        {"channel": "chrome", "headless": True},
        {"channel": "msedge", "headless": True},
    ):
        try:
            return playwright.chromium.launch(**kwargs)
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"Unable to launch Playwright Chromium/Chrome/Edge: {last_exc}") from last_exc


def _find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class LiveMockServer:
    base_url: str
    port: int
    app: FastAPI
    state: Any
    provider: Any
    db_path: Path


@contextmanager
def run_mock_server(
    tmp_path: Path,
    *,
    env_overrides: dict[str, str] | None = None,
    initial_balance: float = 1000.00,
) -> Iterator[LiveMockServer]:
    """Start a real FastAPI + uvicorn server on 127.0.0.1:<ephemeral> in strict COLAB_MOCK_MODE=1."""
    port = _find_free_loopback_port()
    db_path = tmp_path / f"e2e_{port}.db"
    data_dir = tmp_path / f"data_{port}"

    saved_env = dict(os.environ)
    try:
        for key in list(os.environ.keys()):
            if key.startswith("COLAB_"):
                os.environ.pop(key, None)

        env_map: dict[str, str] = {
            "COLAB_MOCK_MODE": "1",
            "COLAB_AUTH_MODE": "none",
            "COLAB_HOST": "127.0.0.1",
            "COLAB_PORT": str(port),
            "COLAB_DATA_DIR": str(data_dir),
            "COLAB_DB_PATH": str(db_path),
            "COLAB_TELEMETRY_INTERVAL": "60",
            "COLAB_WATCHDOG_INTERVAL": "60",
            "COLAB_SCHEDULER_INTERVAL": "60",
        }
        if env_overrides:
            env_map.update(env_overrides)
        env_map["COLAB_MOCK_MODE"] = "1"
        os.environ.update(env_map)

        settings = Settings.from_env()
        settings.mock_mode = True
        settings.host = "127.0.0.1"
        settings.port = port
        settings.db_path = db_path
        settings.data_dir = data_dir
        app = create_app(settings)

        ready = False
        server = None
        thread = None
        base_url = ""
        for _attempt in range(3):
            port = _find_free_loopback_port()
            settings.port = port
            config = uvicorn.Config(
                app,
                host="127.0.0.1",
                port=port,
                log_level="warning",
                access_log=False,
            )
            server = uvicorn.Server(config)
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()

            base_url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if not thread.is_alive():
                    break
                try:
                    resp = httpx.get(f"{base_url}/api/v1/health/live", timeout=1.0)
                    if resp.status_code == 200:
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(0.05)
            if ready:
                break
            server.should_exit = True
            thread.join(timeout=2.0)

        if not ready or server is None or thread is None:
            raise RuntimeError(f"Mock E2E server failed to start on {base_url}")

        state = app.state.app_state
        provider = state.provider
        assert getattr(provider, "is_mock", False) is True, (
            "SAFETY ABORT: E2E attempted to run without MockColabProvider!"
        )
        if hasattr(provider, "balance"):
            provider.balance = round(float(initial_balance), 4)

        try:
            yield LiveMockServer(
                base_url=base_url,
                port=port,
                app=app,
                state=state,
                provider=provider,
                db_path=db_path,
            )
        finally:
            server.should_exit = True
            thread.join(timeout=5.0)
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
