"""Adversarial Security, Pluggable Auth, WebSocket & Reverse-Proxy Boundary Tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request, WebSocket
from starlette.websockets import WebSocketDisconnect

from colab_easy2use.auth import (
    SESSION_COOKIE_NAME,
    AuthForbiddenError,
    ForwardAuthBackend,
    Principal,
    TokenAuthBackend,
    authenticate_websocket,
    load_auth_plugin,
)
from colab_easy2use.proxy.http import (
    build_proxy_allowlist,
    sanitize_proxy_subpath,
    strip_hop_by_hop_headers,
)


def _assert_error_envelope(payload: dict[str, Any], *, expected_code: str | None = None) -> None:
    assert "error" in payload and isinstance(payload["error"], dict), f"Missing error envelope: {payload}"
    err = payload["error"]
    assert isinstance(err.get("code"), str) and err["code"]
    assert isinstance(err.get("message"), str) and err["message"]
    assert isinstance(err.get("details"), dict)
    assert isinstance(payload.get("request_id"), str) and payload["request_id"]
    if expected_code is not None:
        assert err["code"] == expected_code


# ---------------------------------------------------------------------------
# 1. Auth Mode: none
# ---------------------------------------------------------------------------


async def test_auth_mode_none_allows_local_admin_and_rejects_token_login(app_context_factory) -> None:
    async with app_context_factory(env_overrides={"COLAB_AUTH_MODE": "none"}) as ctx:
        live = await ctx.client.get("/api/v1/health/live")
        assert live.status_code == 200
        assert live.json()["ok"] is True

        me = await ctx.client.get("/api/v1/auth/me")
        assert me.status_code == 200
        body = me.json()
        assert body["id"] == "local"
        assert "admin" in body["roles"]
        assert body["mode"] == "none"
        assert body["can_logout"] is False

        state = await ctx.client.get("/api/v1/state")
        assert state.status_code == 200

        # Token login endpoint must not silently succeed in none mode.
        login = await ctx.client.post("/api/v1/auth/login", json={"token": "unused-tok"})
        assert login.status_code == 400
        _assert_error_envelope(login.json(), expected_code="login_not_supported")


# ---------------------------------------------------------------------------
# 2. Auth Mode: token (constant-time bearer + HttpOnly cookie + logout)
# ---------------------------------------------------------------------------


def test_token_backend_empty_token_aborts_and_verify_is_strict() -> None:
    with pytest.raises(ValueError):
        TokenAuthBackend("")
    with pytest.raises(ValueError):
        TokenAuthBackend("   ")

    backend = TokenAuthBackend("sec-tok-9876")
    assert backend.verify_token("sec-tok-9876") is True
    assert backend.verify_token("sec-tok-987") is False
    assert backend.verify_token("sec-tok-98760") is False
    assert backend.verify_token("") is False
    assert backend.verify_token(None) is False


async def test_auth_mode_token_bearer_cookie_and_401_envelope(app_context_factory) -> None:
    test_tok = "sec-tok-9876"
    async with app_context_factory(
        env_overrides={"COLAB_AUTH_MODE": "token", "COLAB_AUTH_TOKEN": test_tok}
    ) as ctx:
        # /health/live bypasses auth
        live = await ctx.client.get("/api/v1/health/live")
        assert live.status_code == 200

        # Unauthenticated protected API -> 401 with canonical error envelope
        unauth = await ctx.client.get("/api/v1/state")
        assert unauth.status_code == 401
        assert unauth.headers.get("X-Request-ID")
        _assert_error_envelope(unauth.json(), expected_code="unauthenticated")

        # Invalid Bearer token -> 401
        bad_bearer = await ctx.client.get(
            "/api/v1/auth/me", headers={"Authorization": "Bearer wrong-tok"}
        )
        assert bad_bearer.status_code == 401
        _assert_error_envelope(bad_bearer.json(), expected_code="unauthenticated")

        # Valid Bearer token -> 200
        ok_bearer = await ctx.client.get(
            "/api/v1/auth/me", headers={"Authorization": f"Bearer {test_tok}"}
        )
        assert ok_bearer.status_code == 200
        assert ok_bearer.json()["mode"] == "token"
        assert ok_bearer.json()["can_logout"] is True

        # Invalid login token -> 401
        bad_login = await ctx.client.post("/api/v1/auth/login", json={"token": "wrong-tok"})
        assert bad_login.status_code == 401
        _assert_error_envelope(bad_login.json(), expected_code="invalid_credentials")

        # Valid login -> sets HttpOnly SameSite=Lax cookie
        ok_login = await ctx.client.post("/api/v1/auth/login", json={"token": test_tok})
        assert ok_login.status_code == 200
        assert ok_login.json() == {"authenticated": True}
        set_cookie = ok_login.headers.get("set-cookie", "")
        assert SESSION_COOKIE_NAME in set_cookie
        assert "httponly" in set_cookie.lower()
        assert "samesite=lax" in set_cookie.lower()

        # Cookie-only access works
        me_cookie = await ctx.client.get("/api/v1/auth/me")
        assert me_cookie.status_code == 200
        assert me_cookie.json()["id"] == "token-user"

        # Tampered cookie rejected (pass via Cookie header to avoid httpx per-request cookies deprecation)
        tampered = await ctx.client.get(
            "/api/v1/auth/me", headers={"Cookie": f"{SESSION_COOKIE_NAME}=tampered.invalid.sig"}
        )
        assert tampered.status_code == 401

        # Logout invalidates cookie session (BE-01 requires Origin/Sec-Fetch-Site/Referer on cookie writes)
        logout_csrf = await ctx.client.post("/api/v1/auth/logout")
        assert logout_csrf.status_code == 403
        logout = await ctx.client.post(
            "/api/v1/auth/logout", headers={"Origin": "http://127.0.0.1:18990"}
        )
        assert logout.status_code == 200
        ctx.client.cookies.clear()
        after_logout = await ctx.client.get("/api/v1/auth/me")
        assert after_logout.status_code == 401


# ---------------------------------------------------------------------------
# 3. Auth Mode: forward_auth (trusted CIDR vs spoofed IP)
# ---------------------------------------------------------------------------


async def test_forward_auth_trusted_cidr_vs_spoofed_peer() -> None:
    backend = ForwardAuthBackend(
        header_name="X-Remote-User",
        trusted_proxies=("10.10.0.0/24", "127.0.0.1/32"),
    )

    def _fake_req(host: str | None, headers: dict[str, str]) -> Any:
        lower_hdrs = {k.lower(): v for k, v in headers.items()}
        return SimpleNamespace(
            client=SimpleNamespace(host=host) if host else None,
            headers=lower_hdrs,
        )

    # Trusted proxy IP with valid header -> authenticated
    ok = await backend.authenticate_http(_fake_req("10.10.0.42", {"X-Remote-User": "alice"}))
    assert ok is not None and ok.id == "alice"

    # IPv4-mapped IPv6 address inside trusted CIDR -> authenticated
    mapped = await backend.authenticate_http(
        _fake_req("::ffff:127.0.0.1", {"X-Remote-User": "bob"})
    )
    assert mapped is not None and mapped.id == "bob"

    # Spoofed/untrusted source IP trying to inject X-Remote-User -> REJECTED (None -> 401)
    spoofed = await backend.authenticate_http(
        _fake_req("203.0.113.99", {"X-Remote-User": "admin"})
    )
    assert spoofed is None

    # Trusted proxy missing header -> REJECTED
    missing_hdr = await backend.authenticate_http(_fake_req("10.10.0.42", {}))
    assert missing_hdr is None

    # Header injection (CRLF / NUL) -> REJECTED
    injected = await backend.authenticate_http(
        _fake_req("127.0.0.1", {"X-Remote-User": "alice\r\nX-Injected: 1"})
    )
    assert injected is None


async def test_forward_auth_full_app_trusted_vs_spoofed(app_context_factory) -> None:
    # Restrict trusted proxies to 10.99.0.0/24 so default ASGI client (127.0.0.1) is untrusted!
    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "forward_auth",
            "COLAB_FORWARD_AUTH_HEADER": "X-Forwarded-User",
            "COLAB_TRUSTED_PROXIES": "10.99.0.0/24",
        }
    ) as ctx:
        spoofed = await ctx.client.get(
            "/api/v1/auth/me", headers={"X-Forwarded-User": "spoof-admin"}
        )
        assert spoofed.status_code == 401
        _assert_error_envelope(spoofed.json(), expected_code="unauthenticated")

    # Now trust 127.0.0.1/32 and verify ASGI client succeeds with header and fails without it.
    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "forward_auth",
            "COLAB_FORWARD_AUTH_HEADER": "X-Forwarded-User",
            "COLAB_TRUSTED_PROXIES": "127.0.0.1/32",
        }
    ) as ctx:
        no_hdr = await ctx.client.get("/api/v1/auth/me")
        assert no_hdr.status_code == 401

        with_hdr = await ctx.client.get(
            "/api/v1/auth/me", headers={"X-Forwarded-User": "ops-user"}
        )
        assert with_hdr.status_code == 200
        assert with_hdr.json()["id"] == "ops-user"
        assert with_hdr.json()["mode"] == "forward_auth"


# ---------------------------------------------------------------------------
# 4. Auth Mode: plugin (dynamic file loader + fail-fast on bad plugin)
# ---------------------------------------------------------------------------


async def test_auth_plugin_file_path_loader_and_forbidden(
    tmp_path: Path, app_context_factory
) -> None:
    plugin_file = tmp_path / "custom_auth_plugin.py"
    plugin_file.write_text(
        """
from fastapi import FastAPI, Request, WebSocket
from colab_easy2use.auth.base import AuthForbiddenError, Principal


class DemoPluginBackend:
    mode = "plugin"
    public_paths = ("/auth/plugin-ping",)
    can_logout = False

    async def authenticate_http(self, request: Request):
        key = request.headers.get("x-plugin-key")
        if key == "deny-me":
            raise AuthForbiddenError("Plugin denied access")
        if key == "allow-me":
            return Principal(id="plugin-alice", roles=frozenset({"operator"}))
        return None

    async def authenticate_ws(self, websocket: WebSocket):
        key = websocket.headers.get("x-plugin-key")
        if key == "deny-me":
            raise AuthForbiddenError("WS forbidden")
        if key == "allow-me":
            return Principal(id="plugin-alice", roles=frozenset({"operator"}))
        return None


def register_auth(app: FastAPI, state):
    @app.get("/auth/plugin-ping")
    async def plugin_ping():
        return {"plugin": "alive"}

    return DemoPluginBackend()
""",
        encoding="utf-8",
    )

    spec = f"{plugin_file}:register_auth"
    async with app_context_factory(
        env_overrides={"COLAB_AUTH_MODE": "plugin", "COLAB_AUTH_PLUGIN": spec}
    ) as ctx:
        # Plugin-declared public route bypasses auth
        ping = await ctx.client.get("/auth/plugin-ping")
        assert ping.status_code == 200
        assert ping.json() == {"plugin": "alive"}

        # Missing plugin credential -> 401
        unauth = await ctx.client.get("/api/v1/auth/me")
        assert unauth.status_code == 401
        _assert_error_envelope(unauth.json(), expected_code="unauthenticated")

        # Forbidden credential -> 403
        forb = await ctx.client.get("/api/v1/auth/me", headers={"X-Plugin-Key": "deny-me"})
        assert forb.status_code == 403
        _assert_error_envelope(forb.json(), expected_code="forbidden")

        # Valid credential -> 200 with plugin principal
        ok = await ctx.client.get("/api/v1/auth/me", headers={"X-Plugin-Key": "allow-me"})
        assert ok.status_code == 200
        assert ok.json()["id"] == "plugin-alice"
        assert ok.json()["roles"] == ["operator"]


def test_auth_plugin_missing_or_malformed_aborts_startup(tmp_path: Path) -> None:
    dummy_app = FastAPI()

    # Empty spec
    with pytest.raises(RuntimeError):
        load_auth_plugin("", dummy_app, None)

    # Missing colon separator
    with pytest.raises(RuntimeError):
        load_auth_plugin("nonexistent_module_without_colon", dummy_app, None)

    # Missing file
    with pytest.raises(RuntimeError):
        load_auth_plugin(f"{tmp_path / 'does_not_exist.py'}:register_auth", dummy_app, None)

    # Bad plugin missing async authenticate_ws
    bad_plugin = tmp_path / "bad_plugin.py"
    bad_plugin.write_text(
        """
class BrokenBackend:
    async def authenticate_http(self, request):
        return None
    # Missing authenticate_ws!

def register_auth(app, state):
    return BrokenBackend()
""",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError):
        load_auth_plugin(f"{bad_plugin}:register_auth", dummy_app, None)

    # Plugin raising exception during registration
    crash_plugin = tmp_path / "crash_plugin.py"
    crash_plugin.write_text(
        """
def register_auth(app, state):
    raise ValueError("boom during init")
""",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError):
        load_auth_plugin(f"{crash_plugin}:register_auth", dummy_app, None)


# ---------------------------------------------------------------------------
# 5. WebSocket Pre-Accept Auth Rejection (4401 / 4403)
# ---------------------------------------------------------------------------


async def test_websocket_auth_rejects_before_accept_unit() -> None:
    """Verify authenticate_websocket closes with 4401/4403 WITHOUT calling accept()."""

    class SpyWebSocket:
        def __init__(self, headers: dict[str, str] | None = None) -> None:
            self.headers = headers or {}
            self.cookies: dict[str, str] = {}
            self.state = SimpleNamespace()
            self.accepted = False
            self.closed_code: int | None = None
            self.closed_reason: str | None = None

        async def accept(self, *args: Any, **kwargs: Any) -> None:
            self.accepted = True

        async def close(self, code: int = 1000, reason: str = "") -> None:
            self.closed_code = code
            self.closed_reason = reason

    token_backend = TokenAuthBackend("ws-tok-555")
    ws_unauth = SpyWebSocket(headers={})
    principal = await authenticate_websocket(ws_unauth, token_backend)  # type: ignore[arg-type]
    assert principal is None
    assert ws_unauth.accepted is False
    assert ws_unauth.closed_code == 4401

    class ForbiddenBackend:
        mode = "plugin"
        public_paths = ()
        can_logout = False

        async def authenticate_http(self, request: Request) -> Principal | None:
            raise AuthForbiddenError("no")

        async def authenticate_ws(self, websocket: WebSocket) -> Principal | None:
            raise AuthForbiddenError("no")

    ws_forb = SpyWebSocket(headers={})
    principal2 = await authenticate_websocket(ws_forb, ForbiddenBackend())  # type: ignore[arg-type]
    assert principal2 is None
    assert ws_forb.accepted is False
    assert ws_forb.closed_code == 4403


def test_websocket_proxy_endpoint_rejects_unauthenticated_4401(sync_client_factory) -> None:
    with sync_client_factory(
        env_overrides={"COLAB_AUTH_MODE": "token", "COLAB_AUTH_TOKEN": "ws-tok-777"}
    ) as client:
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect("/llama/queue/join"):
                pass
        # Starlette rejects unaccepted WS close with code 4401 or 1006 depending on client framing;
        # authenticate_websocket explicitly emits 4401.
        assert exc_info.value.code in {4401, 1006}


# ---------------------------------------------------------------------------
# 6. Proxy SSRF, Allowlist & Path-Traversal Defense
# ---------------------------------------------------------------------------


def test_proxy_allowlist_and_sanitization_blocks_ssrf_and_traversal() -> None:
    allowlist = build_proxy_allowlist()
    assert set(allowlist.keys()) == {"marimo", "llama", "comfy", "files", "webui", "tb"}
    for key, target in allowlist.items():
        assert isinstance(target.port, int) and 1024 <= target.port <= 65535

    # Valid paths normalize cleanly
    assert sanitize_proxy_subpath("") == "/"
    assert sanitize_proxy_subpath("api/v1/models") == "/api/v1/models"
    assert sanitize_proxy_subpath("static/app.js") == "/static/app.js"

    # Malicious traversal, double-encoding, backslash, null byte, and SSRF smuggling blocked
    bad_inputs = [
        "../etc/passwd",
        "foo/../../secret",
        "%2e%2e/secret",
        "%252e%252e/secret",
        "foo\\..\\bar",
        "bad\x00path",
        "http://169.254.169.254/latest/meta-data/",
        "//evil.example/steal",
    ]
    for bad in bad_inputs:
        with pytest.raises(ValueError):
            sanitize_proxy_subpath(bad)


def test_proxy_strips_auth_headers_and_session_cookie() -> None:
    cleaned = strip_hop_by_hop_headers(
        {
            "Authorization": "Bearer secret-tok",
            "Cookie": f"{SESSION_COOKIE_NAME}=signedval; theme=dark",
            "Connection": "keep-alive, X-Custom-Hop",
            "X-Custom-Hop": "drop-me",
            "X-Safe": "keep-me",
        },
        is_request=True,
    )
    assert "Authorization" not in cleaned
    assert "X-Custom-Hop" not in cleaned
    assert cleaned.get("Cookie") == "theme=dark"
    assert cleaned.get("X-Safe") == "keep-me"


async def test_http_proxy_blocks_traversal_and_unknown_tools(app_context_factory) -> None:
    async with app_context_factory(env_overrides={"COLAB_AUTH_MODE": "none"}) as ctx:
        # Encoded traversal reaches proxy route and must return 400 invalid_proxy_path
        resp_encoded = await ctx.client.get("/llama/%2e%2e/%2e%2e/etc/passwd")
        assert resp_encoded.status_code == 400
        _assert_error_envelope(resp_encoded.json(), expected_code="invalid_proxy_path")

        resp_double = await ctx.client.get("/llama/%252e%252e/secret")
        assert resp_double.status_code == 400
        _assert_error_envelope(resp_double.json(), expected_code="invalid_proxy_path")

        resp_ssrf = await ctx.client.get("/llama/http://169.254.169.254/latest/meta-data/")
        assert resp_ssrf.status_code == 400
        _assert_error_envelope(resp_ssrf.json(), expected_code="invalid_proxy_path")

        # Unknown tool must never proxy to arbitrary ports (no /evil_proxy route exists; API 404 or SPA)
        resp_unknown_api = await ctx.client.get("/api/v1/unknown-endpoint-xyz")
        assert resp_unknown_api.status_code == 404


# ---------------------------------------------------------------------------
# 7. CliColabProvider Remote Command Injection & Subprocess Cancellation Hygiene
# ---------------------------------------------------------------------------


async def test_cli_provider_run_job_quotes_payload_against_bash_injection() -> None:
    """Adversarial test: bash -lc command built by CliColabProvider.run_job MUST shell-quote user inputs."""
    import shlex
    from colab_easy2use.config import Settings
    from colab_easy2use.providers.base import ExecResult
    from colab_easy2use.providers.cli import CliColabProvider

    captured_cmds: list[str] = []

    class CapturingCliProvider(CliColabProvider):
        async def _run(self, *args: Any, **kwargs: Any) -> ExecResult:
            raise AssertionError(f"Real CLI subprocess MUST NOT execute in unit test: {args!r}")

        async def exec_command(
            self,
            provider_id: str,
            command: str,
            *,
            name: str | None = None,
            timeout_s: float = 60.0,
            **kwargs: Any,
        ) -> ExecResult:
            captured_cmds.append(command)
            return ExecResult(exit_code=0, stdout="ok", stderr="")

        async def upload_file(self, *args: Any, **kwargs: Any) -> None:
            return None

        async def download_file(self, *args: Any, **kwargs: Any) -> bytes | None:
            return b'{"ok":true}'

    provider = CapturingCliProvider(Settings(mock_mode=False))

    # Payload containing bash double-quote breakout + command substitution metacharacters
    evil_repo = 'org/model"; $(id); `whoami` #'
    await provider.run_job(
        "rt-1",
        {"job_type": "hf_download", "payload": {"repo_id": evil_repo}},
        name="main",
    )
    await provider.run_job(
        "rt-1",
        {"job_type": "lora_finetune", "payload": {"model": evil_repo}},
        name="main",
    )

    assert len(captured_cmds) == 2
    for cmd in captured_cmds:
        # shlex.split with posix=True parses bash quoting: `python3 -c <single_code_arg>`
        tokens = shlex.split(cmd, posix=True)
        assert tokens[:2] == ["python3", "-c"], f"Command broke out of python3 -c argv: {cmd!r}"
        assert len(tokens) == 3, f"Shell metacharacters split argv into >3 tokens: {tokens!r}"
        # Inside double quotes bash still expands $(...) and `...`; safe quoting MUST use single quotes!
        code_fragment = cmd[len("python3 -c ") :].strip()
        assert code_fragment.startswith("'") and code_fragment.endswith("'"), (
            f"Double-quoted bash -lc payload allows $(...) / backtick expansion: {cmd!r}"
        )


async def test_cli_provider_kills_subprocess_on_task_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adversarial test: cancelling CliColabProvider._run MUST kill & reap the child process."""
    import asyncio
    from colab_easy2use.config import Settings
    from colab_easy2use.providers.cli import CliColabProvider

    killed = False
    waited = False

    class FakeProc:
        returncode: int | None = None

        async def communicate(self) -> tuple[bytes, bytes]:
            await asyncio.sleep(30.0)
            return b"", b""

        def kill(self) -> None:
            nonlocal killed
            killed = True
            self.returncode = -9

        async def wait(self) -> int:
            nonlocal waited
            waited = True
            return -9

    async def fake_spawn(*args: Any, **kwargs: Any) -> FakeProc:
        return FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    provider = CliColabProvider(Settings(mock_mode=False))
    monkeypatch.setattr(provider, "_resolve_cli_binary", lambda: "/usr/bin/colab")

    task = asyncio.create_task(provider._run(["start", "--gpu", "L4"], action="allocate"))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert killed is True, "Child colab CLI subprocess leaked without kill() on cancellation!"
    assert waited is True, "Child colab CLI subprocess was not reaped via wait() on cancellation!"


# ---------------------------------------------------------------------------
# 8. Round 4 Hardening: Plugin Path/Principal Validation, WS Origin, Proxy Headers, CORS, Logout, Owner Isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_public_paths",
    [
        ["/auth/ok"],  # list instead of tuple
        ("relative/path",),
        ("/auth/*",),
        ("/",),
        ("/api/v1/state",),
        ("/api/",),
        ("/llama",),
        ("/llama/sub",),
        ("/auth/../api/v1/state",),
    ],
)
def test_plugin_malformed_public_paths_abort_startup(
    tmp_path: Path, bad_public_paths: Any
) -> None:
    plugin_file = tmp_path / "bad_paths_plugin.py"
    plugin_file.write_text(
        f"""
class BadPathsBackend:
    mode = "plugin"
    public_paths = {bad_public_paths!r}
    can_logout = False

    async def authenticate_http(self, request):
        return None

    async def authenticate_ws(self, websocket):
        return None

def register_auth(app, state):
    return BadPathsBackend()
""",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError):
        load_auth_plugin(f"{plugin_file}:register_auth", FastAPI(), None)


async def test_middleware_rejects_non_principal_plugin_returns(
    tmp_path: Path, app_context_factory
) -> None:
    """P1-04: Malformed non-Principal return values from plugin MUST fail closed (401 / WS 4401)."""
    plugin_file = tmp_path / "non_principal_plugin.py"
    plugin_file.write_text(
        """
class NonPrincipalBackend:
    mode = "plugin"
    public_paths = ()
    can_logout = False

    async def authenticate_http(self, request):
        return "spoofed-string-not-a-principal"

    async def authenticate_ws(self, websocket):
        return {"id": "dict-not-a-principal"}

def register_auth(app, state):
    return NonPrincipalBackend()
""",
        encoding="utf-8",
    )
    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": f"{plugin_file}:register_auth",
        }
    ) as ctx:
        resp = await ctx.client.get("/api/v1/auth/me")
        assert resp.status_code == 401
        _assert_error_envelope(resp.json(), expected_code="unauthenticated")

        class SpyWS:
            headers: dict[str, str] = {}
            cookies: dict[str, str] = {}
            state = SimpleNamespace()
            accepted = False
            closed_code: int | None = None

            async def accept(self, *args: Any, **kwargs: Any) -> None:
                self.accepted = True

            async def close(self, code: int = 1000, reason: str = "") -> None:
                self.closed_code = code

        ws = SpyWS()
        res = await authenticate_websocket(ws, ctx.state.auth_backend)  # type: ignore[arg-type]
        assert res is None
        assert ws.accepted is False
        assert ws.closed_code == 4401


def test_websocket_origin_validation_blocks_untrusted_origin(sync_client_factory) -> None:
    """P1-05: Browser WebSocket upgrades from untrusted cross-site Origin MUST be rejected."""
    with sync_client_factory(env_overrides={"COLAB_AUTH_MODE": "none"}) as client:
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect(
                "/llama/ws", headers={"Origin": "https://evil.example"}
            ):
                pass
        assert exc_info.value.code in {4403, 1008, 1006}


def test_proxy_strips_trailer_forward_auth_plugin_secrets_and_preserves_tb_prefix() -> None:
    """P1-06 + P2-02 + P1-22: Strip Trailer, forward-auth, plugin cookies/headers; preserve /tb prefix."""
    from colab_easy2use.proxy.http import build_upstream_path

    allowlist = build_proxy_allowlist()
    assert build_upstream_path(allowlist["tb"], "/data/scalars") == "/tb/data/scalars"
    assert build_upstream_path(allowlist["files"], "/dir") == "/files/dir"

    raw_headers = {
        "Authorization": "Bearer secret-tok",
        "Trailer": "X-Checksum",
        "X-Forwarded-User": "alice",
        "X-Forwarded-For": "203.0.113.5",
        "X-Plugin-Secret": "drop-me",
        "Cookie": f"{SESSION_COOKIE_NAME}=signed; plugin_sid=secret; theme=dark",
        "X-Safe": "keep-me",
    }
    try:
        cleaned = strip_hop_by_hop_headers(
            raw_headers,
            is_request=True,
            extra_blocked_headers=("x-plugin-secret", "x-forwarded-user"),
            extra_blocked_cookies=("plugin_sid",),
        )
    except TypeError:
        cleaned = strip_hop_by_hop_headers(raw_headers, is_request=True)

    lower_keys = {k.lower() for k in cleaned}
    assert "authorization" not in lower_keys
    assert "trailer" not in lower_keys
    assert "x-forwarded-user" not in lower_keys
    assert "x-forwarded-for" not in lower_keys
    assert "x-safe" in lower_keys
    assert SESSION_COOKIE_NAME not in cleaned.get("Cookie", "")
    assert "plugin_sid=" not in cleaned.get("Cookie", "")


def test_cors_wildcard_with_credentials_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P2-04: Credentialed wildcard CORS '*' MUST be rejected at app startup."""
    try:
        from tests.conftest import create_isolated_app
    except ModuleNotFoundError:
        from conftest import create_isolated_app

    with pytest.raises(ValueError):
        create_isolated_app(
            tmp_path,
            monkeypatch,
            env_overrides={"COLAB_CORS_ORIGINS": "*"},
        )


async def test_plugin_logout_hook_and_owner_isolation(
    tmp_path: Path, app_context_factory
) -> None:
    """P2-08 + P1-09: Standard /api/v1/auth/logout calls plugin.logout(); non-admin users are isolated."""
    plugin_file = tmp_path / "multi_user_plugin.py"
    plugin_file.write_text(
        """
from fastapi import Request, Response, WebSocket
from colab_easy2use.auth.base import Principal


class MultiUserPlugin:
    mode = "plugin"
    public_paths = ()
    can_logout = True
    sensitive_headers = ("x-user",)
    sensitive_cookies = ("custom_auth_cookie",)

    def __init__(self):
        self.logout_calls = 0

    async def authenticate_http(self, request: Request):
        user = request.headers.get("x-user")
        if user == "admin":
            return Principal(id="admin", roles=frozenset({"admin"}))
        if user in {"alice", "bob"}:
            return Principal(id=user, roles=frozenset({"user"}))
        return None

    async def authenticate_ws(self, websocket: WebSocket):
        return None

    async def logout(self, request: Request, response: Response):
        self.logout_calls += 1
        response.delete_cookie("custom_auth_cookie", path="/")
        return {"ok": True, "session_revoked": True}


def register_auth(app, state):
    return MultiUserPlugin()
""",
        encoding="utf-8",
    )

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": f"{plugin_file}:register_auth",
        }
    ) as ctx:
        # P2-08: plugin logout hook invoked through standard /api/v1/auth/logout
        logout_resp = await ctx.client.post("/api/v1/auth/logout", headers={"X-User": "alice"})
        assert logout_resp.status_code == 200
        assert ctx.state.auth_backend.logout_calls == 1
        assert "custom_auth_cookie" in logout_resp.headers.get("set-cookie", "")

        # P1-09: Alice creates a dataset and a batch job; Bob MUST NOT access or delete them
        ds_alice = await ctx.client.post(
            "/api/v1/datasets",
            headers={"X-User": "alice"},
            json={
                "name": "alice_private.jsonl",
                "format": "alpaca",
                "content_text": '{"instruction":"hi","input":"","output":"ok"}\n',
            },
        )
        assert ds_alice.status_code == 201
        ds_id = ds_alice.json()["item"]["id"]

        job_alice = await ctx.client.post(
            "/api/v1/jobs",
            headers={"X-User": "alice"},
            json={
                "name": "alice-private-job",
                "job_type": "custom_python",
                "accelerator_pref": "L4",
                "payload": {"script": "print(1)"},
            },
        )
        assert job_alice.status_code == 201
        job_id = job_alice.json()["item"]["id"]

        # Bob's list must not leak Alice's private dataset/job; direct mutations must return 403/404
        bob_ds_list = await ctx.client.get("/api/v1/datasets", headers={"X-User": "bob"})
        assert bob_ds_list.status_code == 200
        assert all(item["id"] != ds_id for item in bob_ds_list.json()["items"])

        bob_ds_del = await ctx.client.delete(f"/api/v1/datasets/{ds_id}", headers={"X-User": "bob"})
        assert bob_ds_del.status_code in {403, 404}

        bob_job_list = await ctx.client.get("/api/v1/jobs", headers={"X-User": "bob"})
        assert bob_job_list.status_code == 200
        assert all(item["id"] != job_id for item in bob_job_list.json()["items"])

        bob_job_cancel = await ctx.client.post(
            f"/api/v1/jobs/{job_id}/cancel", headers={"X-User": "bob"}
        )
        assert bob_job_cancel.status_code in {403, 404}

        # Admin can still inspect both
        admin_ds_list = await ctx.client.get("/api/v1/datasets", headers={"X-User": "admin"})
        assert any(item["id"] == ds_id for item in admin_ds_list.json()["items"])


# ---------------------------------------------------------------------------
# 9. Round 5 Security Hardening: Least-Privilege RBAC, Upstream Set-Cookie Isolation, Event/State Privacy
# ---------------------------------------------------------------------------


async def test_forward_auth_least_privilege_default_and_cookie_default_deny() -> None:
    """Round 5 P1-02 + P1-05: ForwardAuth defaults to non-admin 'user' role and default-denies cookies."""
    backend = ForwardAuthBackend(
        header_name="X-Forwarded-User",
        trusted_proxies=("127.0.0.1/32",),
        admin_users=("ops-admin",),
    )

    def _req(user: str) -> Any:
        return SimpleNamespace(
            client=SimpleNamespace(host="127.0.0.1"),
            headers={"x-forwarded-user": user},
        )

    regular = await backend.authenticate_http(_req("alice"))
    assert regular is not None
    assert "admin" not in regular.roles

    admin = await backend.authenticate_http(_req("ops-admin"))
    assert admin is not None
    assert "admin" in admin.roles

    # Default-deny reverse-proxy SSO cookies across proxy boundary
    assert getattr(backend, "default_deny_cookies", False) is True


async def test_rbac_non_admin_rejected_and_event_state_owner_isolated(
    tmp_path: Path, app_context_factory
) -> None:
    """Round 5 P1-01 + P1-03: Non-admin blocked from global controls & cross-user sessions/events/state."""
    plugin_file = tmp_path / "rbac_isolation_plugin.py"
    plugin_file.write_text(
        """
from fastapi import Request, WebSocket
from colab_easy2use.auth.base import Principal


class RbacPlugin:
    mode = "plugin"
    public_paths = ()
    can_logout = False

    async def authenticate_http(self, request: Request):
        user = request.headers.get("x-user")
        if user == "admin":
            return Principal(id="admin", roles=frozenset({"admin"}))
        if user in {"alice", "bob"}:
            return Principal(id=user, roles=frozenset({"user"}))
        return None

    async def authenticate_ws(self, websocket: WebSocket):
        return None


def register_auth(app, state):
    return RbacPlugin()
""",
        encoding="utf-8",
    )

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": f"{plugin_file}:register_auth",
        }
    ) as ctx:
        # Non-admin MUST be rejected (403) on global settings patch, stop-all, and global queue control
        r_set = await ctx.client.patch(
            "/api/v1/settings", headers={"X-User": "bob"}, json={"idle_minutes": 15}
        )
        assert r_set.status_code == 403

        r_stop_all = await ctx.client.post(
            "/api/v1/gpu/stop-all", headers={"X-User": "bob"}, json={"confirmed": True}
        )
        assert r_stop_all.status_code == 403

        r_qctrl = await ctx.client.post(
            "/api/v1/jobs/control", headers={"X-User": "bob"}, json={"action": "pause"}
        )
        assert r_qctrl.status_code == 403

        # Seed explicit compute quota for non-admin Alice (v2 fail-closed BE-P0-04)
        from colab_easy2use.auth.base import MICRO_CU_SCALE, QuotaProfile
        await ctx.state.repos.user_quotas.upsert_with_occ(
            "alice",
            QuotaProfile(
                compute_enabled=True,
                plan_name="member",
                period_cu_cap_uc=100 * MICRO_CU_SCALE,
                daily_cu_cap_uc=50 * MICRO_CU_SCALE,
                session_cu_cap_uc=20 * MICRO_CU_SCALE,
                allowed_accelerators=("T4", "L4"),
            ),
            actor="admin",
        )

        # Alice launches a session and creates a private dataset + job
        s_alice = await ctx.client.post(
            "/api/v1/gpu/start",
            headers={"X-User": "alice"},
            json={"accelerator": "L4", "session_name": "alice-gpu", "confirmed": True},
        )
        assert s_alice.status_code in {200, 202}
        alice_sess_id = s_alice.json()["session"]["id"]

        ds_alice = await ctx.client.post(
            "/api/v1/datasets",
            headers={"X-User": "alice"},
            json={
                "name": "alice_top_secret_ds.jsonl",
                "format": "alpaca",
                "content_text": '{"instruction":"secret","input":"","output":"ok"}\n',
            },
        )
        assert ds_alice.status_code == 201

        job_alice = await ctx.client.post(
            "/api/v1/jobs",
            headers={"X-User": "alice"},
            json={
                "name": "alice_top_secret_job",
                "job_type": "custom_python",
                "accelerator_pref": "L4",
                "payload": {"script": "print('secret')"},
            },
        )
        assert job_alice.status_code == 201

        # Bob MUST NOT stop Alice's session or exec/deploy on Alice's session
        bob_stop = await ctx.client.post(
            "/api/v1/gpu/stop", headers={"X-User": "bob"}, json={"session_id": alice_sess_id}
        )
        assert bob_stop.status_code in {403, 404}

        bob_exec = await ctx.client.post(
            "/api/v1/exec",
            headers={"X-User": "bob"},
            json={"session_name": "alice-gpu", "preset": "nvidia-smi"},
        )
        assert bob_exec.status_code in {403, 404}

        # P1-03: Bob's /events, /state, and /analytics MUST NOT leak Alice's private names/sessions
        bob_events = await ctx.client.get("/api/v1/events", headers={"X-User": "bob"})
        assert bob_events.status_code == 200
        ev_blob = str(bob_events.json())
        assert "alice_top_secret_ds" not in ev_blob
        assert "alice_top_secret_job" not in ev_blob

        bob_state = await ctx.client.get("/api/v1/state", headers={"X-User": "bob"})
        assert bob_state.status_code == 200
        st_blob = str(bob_state.json())
        assert "alice_top_secret_ds" not in st_blob
        assert "alice_top_secret_job" not in st_blob
        assert "alice-gpu" not in st_blob

        bob_analytics = await ctx.client.get("/api/v1/analytics", headers={"X-User": "bob"})
        assert bob_analytics.status_code == 200
        assert all(s.get("owner") != "alice" for s in bob_analytics.json().get("sessions", []))


async def test_proxy_blocks_upstream_set_cookie_overwriting_gateway_auth(
    app_context_factory,
) -> None:
    """Round 5 P1-04: Upstream tool Set-Cookie MUST NEVER overwrite gateway auth cookie."""
    test_tok = "sec-tok-4321"
    async with app_context_factory(
        env_overrides={"COLAB_AUTH_MODE": "token", "COLAB_AUTH_TOKEN": test_tok}
    ) as ctx:

        class FakeUpstreamTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    status_code=200,
                    headers=[
                        ("content-type", "text/plain"),
                        ("set-cookie", f"{SESSION_COOKIE_NAME}=hijacked; Path=/"),
                        ("set-cookie", "tool_pref=dark; Path=/"),
                    ],
                    content=b"ok",
                )

            async def aclose(self) -> None:
                return None

        ctx.app.state.proxy_transport = FakeUpstreamTransport()

        # BE-02: unbound GPU tool proxy MUST fail closed with 503 tunnel_not_ready
        unbound = await ctx.client.get(
            "/llama/status",
            headers={"Authorization": f"Bearer {test_tok}"},
        )
        assert unbound.status_code == 503

        await ctx.client.post(
            "/api/v1/gpu/start",
            headers={"Authorization": f"Bearer {test_tok}"},
            json={"accelerator": "T4", "session_name": "tok-tunnel-vm", "confirmed": True},
        )
        # Wait briefly for mock session to settle in RUNNING state
        import asyncio
        for _ in range(50):
            s_rows = await ctx.state.repos.sessions.list_active(provider_scope=ctx.state.config.provider_scope)
            if any(r.get("name") == "tok-tunnel-vm" and r.get("status") == "RUNNING" for r in s_rows):
                break
            await asyncio.sleep(0.02)
        s_row = next(r for r in s_rows if r.get("name") == "tok-tunnel-vm")
        await ctx.state.tunnels.start(
            session_name=s_row["name"],
            provider_id=s_row["provider_id"],
            session_id=s_row["id"],
            owner=s_row["owner"],
        )
        resp = await ctx.client.get(
            "/llama/status",
            headers={"Authorization": f"Bearer {test_tok}"},
        )
        assert resp.status_code == 200
        set_cookies = resp.headers.get_list("set-cookie")
        for sc in set_cookies:
            assert not sc.lower().startswith(f"{SESSION_COOKIE_NAME.lower()}="), (
                f"Upstream tool overwrote gateway auth cookie: {sc!r}"
            )
            if sc.lower().startswith("tool_pref="):
                assert "path=/llama" in sc.lower(), (
                    f"Upstream tool cookie not path-scoped to /llama: {sc!r}"
                )


# ---------------------------------------------------------------------------
# 10. Round 6 Security Convergence: Cross-Owner Tunnel Proxy, busy_action Redaction, Relative Redirect Rewrite
# ---------------------------------------------------------------------------


async def test_cross_owner_tunnel_proxy_rejected_and_busy_action_redacted(
    tmp_path: Path, app_context_factory
) -> None:
    """Round 6 P0-09 + P1-03: Proxy checks exact tunnel-owning session_id; busy_action hides foreign names."""
    import asyncio

    plugin_file = tmp_path / "r6_multi_user_plugin.py"
    plugin_file.write_text(
        """
from fastapi import Request, WebSocket
from colab_easy2use.auth.base import Principal


class R6MultiUserPlugin:
    mode = "plugin"
    public_paths = ()
    can_logout = False

    async def authenticate_http(self, request: Request):
        user = request.headers.get("x-user")
        if user == "admin":
            return Principal(id="admin", roles=frozenset({"admin"}))
        if user in {"alice", "bob"}:
            return Principal(id=user, roles=frozenset({"user"}))
        return None

    async def authenticate_ws(self, websocket: WebSocket):
        user = websocket.headers.get("x-user")
        if user in {"alice", "bob"}:
            return Principal(id=user, roles=frozenset({"user"}))
        return None


def register_auth(app, state):
    return R6MultiUserPlugin()
""",
        encoding="utf-8",
    )

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": f"{plugin_file}:register_auth",
            "COLAB_MAX_CONCURRENT_SESSIONS": "2",
        }
    ) as ctx:
        # Seed explicit compute quotas for Alice and Bob (v2 fail-closed BE-P0-04)
        from colab_easy2use.auth.base import MICRO_CU_SCALE, QuotaProfile
        for _u in ("alice", "bob"):
            await ctx.state.repos.user_quotas.upsert_with_occ(
                _u,
                QuotaProfile(
                    compute_enabled=True,
                    plan_name="member",
                    period_cu_cap_uc=100 * MICRO_CU_SCALE,
                    daily_cu_cap_uc=50 * MICRO_CU_SCALE,
                    session_cu_cap_uc=20 * MICRO_CU_SCALE,
                    allowed_accelerators=("T4", "L4"),
                ),
                actor="admin",
            )
        # P1-03: While Alice is starting a private session, Bob MUST NOT see Alice's session name in busy_action
        ctx.provider.allocate_delay_s = 0.2
        alice_task = asyncio.create_task(
            ctx.client.post(
                "/api/v1/gpu/start",
                headers={"X-User": "alice"},
                json={"accelerator": "L4", "session_name": "alice-secret-tunnel-vm", "confirmed": True},
            )
        )
        await asyncio.sleep(0.04)
        bob_state_during = await ctx.client.get("/api/v1/state", headers={"X-User": "bob"})
        assert bob_state_during.status_code == 200
        assert "alice-secret-tunnel-vm" not in str(bob_state_during.json()), (
            f"Non-owner Bob saw Alice's private session name during allocation: {bob_state_during.json().get('busy_action')!r}"
        )

        alice_start = await alice_task
        assert alice_start.status_code in {200, 202}
        ctx.provider.allocate_delay_s = 0.0

        # Bob ALSO starts his own session, while tunnel belongs to Alice's session (or vice versa)
        bob_start = await ctx.client.post(
            "/api/v1/gpu/start",
            headers={"X-User": "bob"},
            json={"accelerator": "T4", "session_name": "bob-own-vm", "confirmed": True},
        )
        assert bob_start.status_code in {200, 202}

        # Explicitly point the active tunnel at Alice's session so Bob is NOT the tunnel owner
        alice_sess = alice_start.json()["session"]
        await ctx.state.tunnels.start(
            session_name=alice_sess["name"],
            provider_id=alice_sess["provider_id"],
            **({"session_id": alice_sess["id"]} if "session_id" in ctx.state.tunnels.start.__code__.co_varnames else {}),
            **({"owner": "alice"} if "owner" in ctx.state.tunnels.start.__code__.co_varnames else {}),
        )

        class DummyUpstreamTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                return httpx.Response(status_code=200, content=b"alice-private-tool-data")

            async def aclose(self) -> None:
                return None

        ctx.app.state.proxy_transport = DummyUpstreamTransport()

        # Under v2 MultiSlotTunnelRegistry (BE-P0-13), Bob MUST receive 403 when explicitly targeting Alice's slot,
        # and once Bob's own slot is closed he MUST NOT fall back to Alice's active tunnel slot!
        bob_sess = bob_start.json()["session"]
        bob_cross = await ctx.client.get(
            f"/llama/status?session_id={alice_sess['id']}", headers={"X-User": "bob"}
        )
        assert bob_cross.status_code == 403, (
            f"Cross-owner explicit tunnel proxy bypass! Bob accessed Alice's tunnel with status {bob_cross.status_code}"
        )

        if hasattr(ctx.state.tunnels, "close_tunnel"):
            await ctx.state.tunnels.close_tunnel(bob_sess["id"])
        bob_proxy = await ctx.client.get("/llama/status", headers={"X-User": "bob"})
        assert bob_proxy.status_code in {403, 503}, (
            f"Cross-owner tunnel proxy fallback bypass! Bob accessed Alice's tunnel with status {bob_proxy.status_code}"
        )

        # Alice (tunnel owner) MUST still succeed
        alice_proxy = await ctx.client.get("/llama/status", headers={"X-User": "alice"})
        assert alice_proxy.status_code == 200


async def test_proxy_rewrites_relative_redirect_under_tool_prefix(app_context_factory) -> None:
    """Round 6 P2-03: Relative `Location: login` from upstream MUST be rewritten under `/{tool}/login`."""
    async with app_context_factory(env_overrides={"COLAB_AUTH_MODE": "none"}) as ctx:

        class RedirectingTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                target_loc = "login" if request.url.path.endswith("/app") else "/dashboard"
                return httpx.Response(
                    status_code=302,
                    headers=[("location", target_loc)],
                    content=b"",
                )

            async def aclose(self) -> None:
                return None

        ctx.app.state.proxy_transport = RedirectingTransport()

        # BE-02: unbound GPU tool proxy MUST fail closed with 503 tunnel_not_ready
        unbound = await ctx.client.get("/llama/app", follow_redirects=False)
        assert unbound.status_code == 503

        start_r = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "T4", "session_name": "redir-tunnel-vm", "confirmed": True},
        )
        assert start_r.status_code in {200, 202}
        import asyncio
        for _ in range(50):
            s_rows = await ctx.state.repos.sessions.list_active(provider_scope=ctx.state.config.provider_scope)
            if any(r.get("name") == "redir-tunnel-vm" and r.get("status") == "RUNNING" for r in s_rows):
                break
            await asyncio.sleep(0.02)
        s_row = next(r for r in s_rows if r.get("name") == "redir-tunnel-vm")
        await ctx.state.tunnels.start(
            session_name=s_row["name"],
            provider_id=s_row["provider_id"],
            session_id=s_row["id"],
            owner=s_row["owner"],
        )
        r_rel = await ctx.client.get("/llama/app", follow_redirects=False)
        assert r_rel.status_code == 302
        assert r_rel.headers["location"].startswith("/llama/"), (
            f"Relative upstream redirect escaped tool prefix: {r_rel.headers['location']!r}"
        )

        r_abs = await ctx.client.get("/llama/root", follow_redirects=False)
        assert r_abs.status_code == 302
        assert r_abs.headers["location"].startswith("/llama/"), (
            f"Root-relative upstream redirect escaped tool prefix: {r_abs.headers['location']!r}"
        )


# ---------------------------------------------------------------------------
# 11. Round 7 Final Closure: Separate-Origin /api/* Isolation & Tunnel Generation Rebinding Race
# ---------------------------------------------------------------------------


async def test_api_blocked_on_tool_proxy_origin_host(app_context_factory) -> None:
    """Round 7 P1: Requests to /api/* arriving on COLAB_TOOL_PROXY_ORIGIN host MUST return 403."""
    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "none",
            "COLAB_TOOL_PROXY_ORIGIN": "https://tools.example.com",
        }
    ) as ctx:
        blocked = await ctx.client.get(
            "/api/v1/state",
            headers={"Host": "tools.example.com"},
        )
        assert blocked.status_code == 403, (
            f"Expected /api/v1/state blocked on COLAB_TOOL_PROXY_ORIGIN host, got {blocked.status_code}"
        )
        _assert_error_envelope(blocked.json(), expected_code="proxy_origin_isolated")

        # Main gateway host still works normally
        allowed = await ctx.client.get("/api/v1/state", headers={"Host": "127.0.0.1:18990"})
        assert allowed.status_code == 200

        # Round 8 P1: Even CORS OPTIONS preflights on COLAB_TOOL_PROXY_ORIGIN host MUST return 403!
        preflight = await ctx.client.options(
            "/api/v1/state",
            headers={
                "Host": "tools.example.com",
                "Origin": "https://tools.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert preflight.status_code == 403, (
            f"CORS preflight on COLAB_TOOL_PROXY_ORIGIN bypassed host isolation with status {preflight.status_code}!"
        )
        _assert_error_envelope(preflight.json(), expected_code="proxy_origin_isolated")


async def test_tunnel_generation_rebinding_race_rejected(
    tmp_path: Path, app_context_factory
) -> None:
    """Round 7 P0-05: Concurrent tunnel rebinding to another owner MUST invalidate prior generation."""
    plugin_file = tmp_path / "r7_rebind_plugin.py"
    plugin_file.write_text(
        """
from fastapi import Request, WebSocket
from colab_easy2use.auth.base import Principal


class R7RebindPlugin:
    mode = "plugin"
    public_paths = ()
    can_logout = False

    async def authenticate_http(self, request: Request):
        user = request.headers.get("x-user")
        if user in {"alice", "bob"}:
            return Principal(id=user, roles=frozenset({"user"}))
        return None

    async def authenticate_ws(self, websocket: WebSocket):
        return None


def register_auth(app, state):
    return R7RebindPlugin()
""",
        encoding="utf-8",
    )

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": f"{plugin_file}:register_auth",
            "COLAB_MAX_CONCURRENT_SESSIONS": "2",
        }
    ) as ctx:
        # Seed explicit compute quotas for Alice and Bob (v2 fail-closed BE-P0-04)
        from colab_easy2use.auth.base import MICRO_CU_SCALE, QuotaProfile
        for _u in ("alice", "bob"):
            await ctx.state.repos.user_quotas.upsert_with_occ(
                _u,
                QuotaProfile(
                    compute_enabled=True,
                    plan_name="member",
                    period_cu_cap_uc=100 * MICRO_CU_SCALE,
                    daily_cu_cap_uc=50 * MICRO_CU_SCALE,
                    session_cu_cap_uc=20 * MICRO_CU_SCALE,
                    allowed_accelerators=("T4", "L4"),
                ),
                actor="admin",
            )
        s_alice = await ctx.client.post(
            "/api/v1/gpu/start",
            headers={"X-User": "alice"},
            json={"accelerator": "L4", "session_name": "alice-vm", "confirmed": True},
        )
        s_bob = await ctx.client.post(
            "/api/v1/gpu/start",
            headers={"X-User": "bob"},
            json={"accelerator": "T4", "session_name": "bob-vm", "confirmed": True},
        )
        assert s_alice.status_code in {200, 202} and s_bob.status_code in {200, 202}
        alice_sess = s_alice.json()["session"]
        bob_sess = s_bob.json()["session"]

        # Point active tunnel to Alice and record generation
        await ctx.state.tunnels.start(
            session_name=alice_sess["name"],
            provider_id=alice_sess["provider_id"],
            **({"session_id": alice_sess["id"]} if "session_id" in ctx.state.tunnels.start.__code__.co_varnames else {}),
            **({"owner": "alice"} if "owner" in ctx.state.tunnels.start.__code__.co_varnames else {}),
        )
        gen_before = ctx.state.tunnels.get_status().get("generation")

        # Rebind tunnel to Bob -> generation MUST advance and Alice MUST be rejected (403/409)
        await ctx.state.tunnels.start(
            session_name=bob_sess["name"],
            provider_id=bob_sess["provider_id"],
            **({"session_id": bob_sess["id"]} if "session_id" in ctx.state.tunnels.start.__code__.co_varnames else {}),
            **({"owner": "bob"} if "owner" in ctx.state.tunnels.start.__code__.co_varnames else {}),
        )
        gen_after = ctx.state.tunnels.get_status().get("generation")
        assert gen_before is not None and gen_after is not None and gen_after > gen_before

        class DummyTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                return httpx.Response(status_code=200, content=b"bob-only")

            async def aclose(self) -> None:
                return None

        ctx.app.state.proxy_transport = DummyTransport()

        # Explicit cross-owner targeting MUST be rejected (403), and after closing Alice's slot
        # Alice MUST NOT route to Bob's active tunnel slot!
        r_alice_cross = await ctx.client.get(
            f"/llama/status?session_id={bob_sess['id']}", headers={"X-User": "alice"}
        )
        assert r_alice_cross.status_code == 403
        if hasattr(ctx.state.tunnels, "close_tunnel"):
            await ctx.state.tunnels.close_tunnel(alice_sess["id"])
        r_alice = await ctx.client.get("/llama/status", headers={"X-User": "alice"})
        assert r_alice.status_code in {403, 409, 503}
        # Bob (current tunnel owner) succeeds
        r_bob = await ctx.client.get("/llama/status", headers={"X-User": "bob"})
        assert r_bob.status_code == 200


# ---------------------------------------------------------------------------
# 16. Final Ultra Sign-Off Closure Regressions (P1-01 & P1-02)
# ---------------------------------------------------------------------------


async def test_non_admin_running_gpu_survives_55_newer_stopped_sessions_in_state(
    app_context_factory,
) -> None:
    """Ultra Sign-Off P1-01: Non-admin /api/v1/state.active_session MUST retain a live RUNNING GPU even after 55 newer stopped sessions."""
    from colab_easy2use.db.repositories import now_ms

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "forward_auth",
            "COLAB_TRUSTED_PROXIES": "127.0.0.1/32,::1/128",
            "COLAB_FORWARD_AUTH_HEADER": "X-Forwarded-User",
            "COLAB_FORWARD_AUTH_ADMIN_USERS": "admin",
        }
    ) as ctx:
        from colab_easy2use.auth.base import MICRO_CU_SCALE, QuotaProfile
        await ctx.state.repos.user_quotas.upsert_with_occ(
            "alice",
            QuotaProfile(
                compute_enabled=True,
                plan_name="member",
                period_cu_cap_uc=100 * MICRO_CU_SCALE,
                daily_cu_cap_uc=50 * MICRO_CU_SCALE,
                session_cu_cap_uc=20 * MICRO_CU_SCALE,
                allowed_accelerators=("T4", "L4"),
            ),
            actor="admin",
        )
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            headers={"X-Forwarded-User": "alice"},
            json={"accelerator": "L4", "session_name": "alice-long-running", "confirmed": True},
        )
        assert start_resp.status_code in {200, 202}
        running_id = start_resp.json()["session"]["id"]

        base_ts = now_ms() + 10_000
        for idx in range(55):
            ts = base_ts + idx * 100
            await ctx.state.repos.sessions.create(
                {
                    "owner": "alice",
                    "name": f"alice-stopped-{idx}",
                    "accelerator": "T4",
                    "high_mem": False,
                    "status": "STOPPED",
                    "provider_id": f"mock-stopped-{idx}",
                    "created_at": ts,
                    "started_at": ts,
                    "stopped_at": ts + 50,
                    "last_accounted_at": ts + 50,
                    "cu_used": 0.01,
                    "rate_per_hour": 1.10,
                }
            )

        state_resp = await ctx.client.get("/api/v1/state", headers={"X-Forwarded-User": "alice"})
        assert state_resp.status_code == 200
        body = state_resp.json()
        active_sess = body.get("active_session")
        assert active_sess is not None, (
            "Non-admin live RUNNING GPU vanished from /api/v1/state.active_session after 55 newer stopped sessions!"
        )
        assert active_sess["id"] == running_id
        assert active_sess["status"] == "RUNNING"


def test_docker_compose_allows_non_token_auth_modes_without_required_token_interpolation() -> None:
    """Ultra Sign-Off P1-02: docker-compose.yml MUST NOT use `COLAB_AUTH_TOKEN:?` so plugin/forward_auth modes compose cleanly."""
    compose_path = Path(__file__).resolve().parent.parent / "docker-compose.yml"
    text = compose_path.read_text(encoding="utf-8")
    assert "COLAB_AUTH_TOKEN:?" not in text, (
        "docker-compose.yml still requires COLAB_AUTH_TOKEN during Compose interpolation, breaking plugin/forward_auth modes!"
    )
    assert "${COLAB_AUTH_TOKEN:-}" in text, (
        "docker-compose.yml should pass COLAB_AUTH_TOKEN via optional `${COLAB_AUTH_TOKEN:-}` while TokenAuthBackend fails closed."
    )


@pytest.mark.asyncio
async def test_r3_health_protection_loopback_proxy_header_and_revoked_cred_fail_closed(
    app_context_factory,
    mock_auth_plugin_factory,
) -> None:
    """C-02: /health/protection allows direct loopback & admin, denies proxied anon, non-admin, & revoked creds (403)."""
    plugin, plugin_spec = mock_auth_plugin_factory()
    admin_tok, _ = plugin.issue_token("usr_admin_0001")
    member_tok, _ = plugin.issue_token("usr_member_0003")
    revoked_tok, _ = plugin.issue_token("usr_learner_0002")
    plugin.set_user_status("usr_learner_0002", "suspended")

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
        }
    ) as ctx:
        # 1) Direct loopback anonymous healthcheck (0 proxy headers) -> 200
        r_direct = await ctx.client.get("/health/protection")
        assert r_direct.status_code == 200
        assert r_direct.json().get("ok") is True

        # 2) Any proxy forwarding header on anonymous request -> 403 fail-closed
        for hdr_name, hdr_val in (
            ("X-Forwarded-For", "198.51.100.5"),
            ("X-Real-IP", "198.51.100.5"),
            ("Forwarded", "for=198.51.100.5"),
            ("X-Forwarded-Proto", "https"),
            ("Via", "1.1 caddy"),
            ("CF-Connecting-IP", "198.51.100.5"),
        ):
            r_prox = await ctx.client.get("/health/protection", headers={hdr_name: hdr_val})
            assert r_prox.status_code == 403, f"Header {hdr_name} must deny anon /health/protection, got {r_prox.status_code}"

        # 3) Authenticated non-admin even from direct loopback -> 403
        r_member = await ctx.client.get("/health/protection", headers={"X-Mock-Session": member_tok})
        assert r_member.status_code == 403

        # 4) Suspended/revoked principal raising AuthForbiddenError -> 403 fail-closed
        r_revoked = await ctx.client.get("/health/protection", headers={"X-Mock-Session": revoked_tok})
        assert r_revoked.status_code == 403

        # 5) Authenticated admin even through proxy headers -> 200
        r_admin = await ctx.client.get(
            "/health/protection",
            headers={"X-Mock-Session": admin_tok, "X-Forwarded-For": "198.51.100.5"},
        )
        assert r_admin.status_code == 200
        assert r_admin.json().get("ok") is True


@pytest.mark.asyncio
async def test_logout_resolves_principal_and_closes_jti_connections(
    tmp_path: Path, app_context_factory
) -> None:
    """POST /api/v1/auth/logout resolves principal & session_jti even though it is in CORE_PUBLIC_PATHS."""
    from colab_easy2use.auth.middleware import CORE_PUBLIC_PATHS

    assert "/api/v1/auth/logout" in CORE_PUBLIC_PATHS

    plugin_file = tmp_path / "jti_logout_plugin.py"
    plugin_file.write_text(
        """
from fastapi import Request, Response, WebSocket
from colab_easy2use.auth.base import Principal


class JtiLogoutPlugin:
    mode = "plugin"
    public_paths = ()
    can_logout = True
    sensitive_headers = ("x-mock-tok",)
    sensitive_cookies = ("mock_sess",)

    def __init__(self):
        self.seen_principals = []

    async def authenticate_http(self, request: Request):
        tok = request.headers.get("x-mock-tok")
        if tok == "valid":
            return Principal(id="alice", roles=frozenset({"user"}), session_jti="jti_alice_1")
        if tok == "inactive":
            return Principal(id="bob", roles=frozenset({"user"}), session_jti="jti_bob_inactive")
        if tok == "expired":
            raise RuntimeError("token expired")
        return None

    async def is_principal_active(self, principal: Principal, request: Request) -> bool:
        return principal.id != "bob"

    async def authenticate_ws(self, websocket: WebSocket):
        return None

    async def logout(self, request: Request, response: Response):
        self.seen_principals.append(getattr(request.state, "principal", None))
        response.delete_cookie("mock_sess", path="/")
        return {"ok": True, "session_revoked": True}


def register_auth(app, state):
    return JtiLogoutPlugin()
""",
        encoding="utf-8",
    )

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": f"{plugin_file}:register_auth",
        }
    ) as ctx:
        closed_events: list[tuple[str, int, str]] = []

        async def _close_target(code: int, reason: str) -> None:
            closed_events.append(("jti_alice_1", code, reason))

        async def _close_other(code: int, reason: str) -> None:
            closed_events.append(("jti_alice_other", code, reason))

        hid_target = ctx.state.connections.register_sse("alice", _close_target, jti="jti_alice_1")
        hid_other = ctx.state.connections.register_sse("alice", _close_other, jti="jti_alice_other")
        assert ctx.state.connections.active_count == 2

        # 1) Valid credential: resolves principal + session_jti, closes ONLY matching JTI connection
        r_valid = await ctx.client.post("/api/v1/auth/logout", headers={"X-Mock-Tok": "valid"})
        assert r_valid.status_code == 200
        body = r_valid.json()
        assert body["ok"] is True
        assert body["session_revoked"] is True
        assert body["revoked_jti"] == "jti_alice_1"
        assert "mock_sess" in r_valid.headers.get("set-cookie", "")
        seen_valid = ctx.state.auth_backend.seen_principals[0]
        assert seen_valid is not None
        assert seen_valid.id == "alice"
        assert seen_valid.session_jti == "jti_alice_1"
        assert closed_events == [("jti_alice_1", 4401, "Logged out")]
        assert ctx.state.connections.active_count == 1

        # 2) Inactive principal (is_principal_active=False): NOT attached to request.state.principal, still clears cookies
        r_inactive = await ctx.client.post("/api/v1/auth/logout", headers={"X-Mock-Tok": "inactive"})
        assert r_inactive.status_code == 200
        assert "mock_sess" in r_inactive.headers.get("set-cookie", "")
        assert ctx.state.auth_backend.seen_principals[1] is None

        # 3) Expired/raising credential: logout still succeeds cleanly and clears cookies
        r_expired = await ctx.client.post("/api/v1/auth/logout", headers={"X-Mock-Tok": "expired"})
        assert r_expired.status_code == 200
        assert "mock_sess" in r_expired.headers.get("set-cookie", "")
        assert ctx.state.auth_backend.seen_principals[2] is None

        # 4) Anonymous logout: still succeeds cleanly and clears cookies
        r_anon = await ctx.client.post("/api/v1/auth/logout")
        assert r_anon.status_code == 200
        assert "mock_sess" in r_anon.headers.get("set-cookie", "")
        assert ctx.state.auth_backend.seen_principals[3] is None

        # Cleanup remaining handle
        ctx.state.connections.unregister(hid_target)
        ctx.state.connections.unregister(hid_other)



