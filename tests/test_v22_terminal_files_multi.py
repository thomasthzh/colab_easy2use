"""v2.2.0 Automated Test Suite: Web Terminal, SSH Info, Session Files, CLI Retry Guard, Reconcile & Multi-Session.

Strictly Track A L1 clean and 0-CU mock-only (ZERO real GPU allocations or private identifiers).
"""

from __future__ import annotations

import asyncio
import json
import shlex
from pathlib import Path
from typing import Any

import httpx
import pytest
from starlette.websockets import WebSocketDisconnect

from colab_easy2use.config import Settings
from colab_easy2use.providers.base import CapacityError, ExecResult
from colab_easy2use.providers.cli import CliColabProvider
from colab_easy2use.services.tunnels import MultiSlotTunnelRegistry

try:
    from tests.conftest import MICRO_CU_SCALE, PublicMockAuthPlugin, make_quota_profile
except ModuleNotFoundError:  # pragma: no cover - direct pytest rootdir fallback
    from conftest import MICRO_CU_SCALE, PublicMockAuthPlugin, make_quota_profile


def _assert_error_envelope(payload: dict[str, Any], *, expected_code: str | None = None) -> None:
    assert "error" in payload and isinstance(payload["error"], dict), f"Missing error envelope: {payload}"
    err = payload["error"]
    assert isinstance(err.get("code"), str) and err["code"]
    assert isinstance(err.get("message"), str) and err["message"]
    assert isinstance(payload.get("request_id"), str)
    if expected_code is not None:
        assert err["code"] == expected_code


def _build_multi_user_plugin() -> tuple[PublicMockAuthPlugin, str, str, str]:
    """Create a PublicMockAuthPlugin with synthetic users alice (owner), bob (non-owner), and admin."""
    plugin = PublicMockAuthPlugin()
    compute_quota = make_quota_profile(
        compute_enabled=True,
        plan_name="team",
        daily_cu_cap_uc=200 * MICRO_CU_SCALE,
        period_cu_cap_uc=500 * MICRO_CU_SCALE,
        session_cu_cap_uc=100 * MICRO_CU_SCALE,
        allowed_accelerators=("T4", "L4", "A100", "G4", "H100"),
        max_concurrent_sessions=4,
    )
    plugin.register_user(
        "alice",
        roles={"user"},
        display_name="Alice",
        email="alice@example.test",
        quota_profile=compute_quota,
    )
    plugin.register_user(
        "bob",
        roles={"user"},
        display_name="Bob",
        email="bob@example.test",
        quota_profile=compute_quota,
    )
    alice_tok, _ = plugin.issue_token("alice")
    bob_tok, _ = plugin.issue_token("bob")
    admin_tok, _ = plugin.issue_token("usr_admin_0001")
    return plugin, alice_tok, bob_tok, admin_tok


async def _start_mock_session_and_wait_running(
    ctx: Any,
    *,
    session_name: str,
    headers: dict[str, str],
    accelerator: str = "T4",
    duration_minutes: int = 30,
) -> dict[str, Any]:
    resp = await ctx.client.post(
        "/api/v1/gpu/start",
        headers=headers,
        json={
            "accelerator": accelerator,
            "session_name": session_name,
            "duration_minutes": duration_minutes,
            "confirmed": True,
        },
    )
    assert resp.status_code in {200, 202}, f"Failed to start {session_name}: {resp.status_code} {resp.text}"
    scope = ctx.state.config.provider_scope
    for _ in range(100):
        active = await ctx.state.repos.sessions.list_active(provider_scope=scope)
        for row in active:
            if row.get("name") == session_name and row.get("status") == "RUNNING":
                return row
        await asyncio.sleep(0.02)
    raise AssertionError(f"Mock session {session_name!r} did not reach RUNNING in time")


async def _seed_session_row(
    state: Any,
    *,
    owner: str,
    name: str,
    status: str,
    provider_id: str | None = None,
    allocation_phase: str = "DISPATCHED",
    accelerator: str = "T4",
    started_at: int | None = None,
    cu_used: float = 0.0,
) -> dict[str, Any]:
    return await state.repos.sessions.create(
        {
            "name": name,
            "accelerator": accelerator,
            "status": status,
            "owner": owner,
            "provider_scope": state.config.provider_scope,
            "provider_id": provider_id,
            "allocation_phase": allocation_phase,
            "started_at": started_at,
            "cu_used": cu_used,
            "rate_per_hour": 1.10,
            "cu_cap": 10.0,
        }
    )


# ---------------------------------------------------------------------------
# 1. CliColabProvider disables hidden internal assign retries by default
# ---------------------------------------------------------------------------


async def test_cli_provider_disables_internal_assign_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = CliColabProvider(Settings(mock_mode=False))

    monkeypatch.delenv("COLAB_CLI_ASSIGN_RETRIES", raising=False)
    monkeypatch.delenv("COLAB_CLI_RETRY_BACKOFF", raising=False)
    default_env = provider._build_env()
    assert default_env["COLAB_CLI_ASSIGN_RETRIES"] == "0"
    assert default_env["COLAB_CLI_RETRY_BACKOFF"] == "2"

    # Explicit environment overrides must be honored.
    monkeypatch.setenv("COLAB_CLI_ASSIGN_RETRIES", "3")
    monkeypatch.setenv("COLAB_CLI_RETRY_BACKOFF", "5")
    override_env = provider._build_env()
    assert override_env["COLAB_CLI_ASSIGN_RETRIES"] == "3"
    assert override_env["COLAB_CLI_RETRY_BACKOFF"] == "5"

    # Exit 1 HTTP 503 during allocate() MUST raise CapacityError cleanly (0 real subprocesses).
    async def _fake_list_runtimes() -> list[Any]:
        return []

    async def _fake_run(args: list[str], *, action: str = "cli", timeout_s: float = 60.0) -> ExecResult:
        assert action == "allocate"
        return ExecResult(
            exit_code=1,
            stdout="",
            stderr="HTTP 503 Service Unavailable: cannot connect to GPU backend",
        )

    monkeypatch.setattr(provider, "list_runtimes", _fake_list_runtimes)
    monkeypatch.setattr(provider, "_run", _fake_run)

    with pytest.raises(CapacityError):
        await provider.allocate(name="retry-check", accelerator="T4")


# ---------------------------------------------------------------------------
# 2. Manual reconcile-absent guards & recovery for unidentified CLEANUP_PENDING
# ---------------------------------------------------------------------------


async def test_reconcile_unidentified_absent_guards_and_recovery(
    mock_auth_plugin_factory,
    app_context_factory,
) -> None:
    plugin, alice_tok, bob_tok, _ = _build_multi_user_plugin()
    _, plugin_spec = mock_auth_plugin_factory(plugin)
    alice_hdr = {"Authorization": f"Bearer {alice_tok}"}
    bob_hdr = {"Authorization": f"Bearer {bob_tok}"}

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
        }
    ) as ctx:
        running_sess = await _seed_session_row(
            ctx.state,
            owner="alice",
            name="sess-running",
            status="RUNNING",
            provider_id="rt-running-01",
            allocation_phase="IDENTIFIED",
        )
        identified_pending = await _seed_session_row(
            ctx.state,
            owner="alice",
            name="sess-identified-pending",
            status="CLEANUP_PENDING",
            provider_id="rt-known-02",
            allocation_phase="IDENTIFIED",
        )
        unidentified_pending = await _seed_session_row(
            ctx.state,
            owner="alice",
            name="sess-unidentified-pending",
            status="CLEANUP_PENDING",
            provider_id=None,
            allocation_phase="DISPATCHED",
            started_at=None,
            cu_used=0.0,
        )

        # confirmed=False -> 400
        r_unconfirmed = await ctx.client.post(
            f"/api/v1/sessions/{unidentified_pending['id']}/reconcile-absent",
            headers=alice_hdr,
            json={"confirmed": False},
        )
        assert r_unconfirmed.status_code == 400
        _assert_error_envelope(r_unconfirmed.json())

        # non-owner -> 403
        r_non_owner = await ctx.client.post(
            f"/api/v1/sessions/{unidentified_pending['id']}/reconcile-absent",
            headers=bob_hdr,
            json={"confirmed": True},
        )
        assert r_non_owner.status_code == 403
        _assert_error_envelope(r_non_owner.json(), expected_code="forbidden")

        # RUNNING session -> 409
        r_running = await ctx.client.post(
            f"/api/v1/sessions/{running_sess['id']}/reconcile-absent",
            headers=alice_hdr,
            json={"confirmed": True},
        )
        assert r_running.status_code == 409
        _assert_error_envelope(r_running.json())

        # CLEANUP_PENDING WITH provider_id -> 409
        r_with_pid = await ctx.client.post(
            f"/api/v1/sessions/{identified_pending['id']}/reconcile-absent",
            headers=alice_hdr,
            json={"confirmed": True},
        )
        assert r_with_pid.status_code == 409
        _assert_error_envelope(r_with_pid.json())

        # CLEANUP_PENDING without provider_id when provider lists an untracked runtime -> 409 untracked_runtime_present
        ctx.provider.seed_orphan_runtime(
            provider_id="rt-untracked-99",
            name="mystery-rt",
            accelerator="T4",
        )
        r_untracked = await ctx.client.post(
            f"/api/v1/sessions/{unidentified_pending['id']}/reconcile-absent",
            headers=alice_hdr,
            json={"confirmed": True},
        )
        assert r_untracked.status_code == 409
        _assert_error_envelope(r_untracked.json(), expected_code="untracked_runtime_present")

        # Clear untracked runtime so live inventory is empty -> 200 recovery + audit event
        await ctx.provider.terminate("rt-untracked-99")
        assert ctx.provider.active_runtime_count == 0

        r_ok = await ctx.client.post(
            f"/api/v1/sessions/{unidentified_pending['id']}/reconcile-absent",
            headers=alice_hdr,
            json={"confirmed": True},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["ok"] is True
        sess = body["session"]
        assert sess["status"] == "STOPPED"
        assert sess["allocation_phase"] == "VERIFIED_ABSENT"
        assert float(sess["cu_used"]) == 0.0
        assert sess["stop_reason"] == "manual_reconcile_verified_absent"

        events = await ctx.state.events.recent(limit=20, owner="alice")
        assert any(
            ev.get("type") == "session.reconciled_absent"
            and ev.get("entity_id") == unidentified_pending["id"]
            for ev in events
        ), f"Expected session.reconciled_absent event in {events!r}"


# ---------------------------------------------------------------------------
# 3. Interactive Web Terminal WS: auth, origin, RBAC, state, commands & resize
# ---------------------------------------------------------------------------


def _drain_ws_until(ws: Any, predicate: Any, *, max_frames: int = 80) -> tuple[str, list[dict[str, Any]]]:
    frames: list[dict[str, Any]] = []
    chunks: list[str] = []
    for _ in range(max_frames):
        frame = ws.receive_json()
        frames.append(frame)
        if frame.get("type") == "output":
            chunks.append(str(frame.get("data") or ""))
        if predicate("".join(chunks), frames):
            return "".join(chunks), frames
    raise AssertionError(f"Timed out waiting for terminal frame condition; collected={chunks!r}, frames={frames!r}")


def test_terminal_ws_auth_origin_commands_and_revocation(
    mock_auth_plugin_factory,
    sync_client_factory,
) -> None:
    plugin, alice_tok, bob_tok, _ = _build_multi_user_plugin()
    _, plugin_spec = mock_auth_plugin_factory(plugin)

    with sync_client_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
        }
    ) as client:
        app_state = client.app.state.app_state
        running = client.portal.call(
            lambda: _seed_session_row(
                app_state,
                owner="alice",
                name="term-live",
                status="RUNNING",
                provider_id="rt-term-01",
                allocation_phase="IDENTIFIED",
            )
        )
        stopped = client.portal.call(
            lambda: _seed_session_row(
                app_state,
                owner="alice",
                name="term-stopped",
                status="STOPPED",
                provider_id=None,
                allocation_phase="VERIFIED_ABSENT",
            )
        )
        ws_url = f"/api/v1/sessions/{running['id']}/terminal/ws"
        valid_origin = "http://testserver"

        # 1) Unauthenticated WS -> rejected (4401)
        with pytest.raises(WebSocketDisconnect) as exc_unauth:
            with client.websocket_connect(ws_url, headers={"Origin": valid_origin}):
                pass
        assert exc_unauth.value.code in {4401, 1006}

        # 2) Bad Origin header -> rejected (4403)
        with pytest.raises(WebSocketDisconnect) as exc_origin:
            with client.websocket_connect(
                ws_url,
                headers={"Authorization": f"Bearer {alice_tok}", "Origin": "https://evil.example"},
            ):
                pass
        assert exc_origin.value.code in {4403, 1006}

        # 3) Non-owner WS -> rejected (4403)
        with pytest.raises(WebSocketDisconnect) as exc_owner:
            with client.websocket_connect(
                ws_url,
                headers={"Authorization": f"Bearer {bob_tok}", "Origin": valid_origin},
            ):
                pass
        assert exc_owner.value.code in {4403, 1006}

        # 4) Non-RUNNING session -> rejected (4409)
        with pytest.raises(WebSocketDisconnect) as exc_state:
            with client.websocket_connect(
                f"/api/v1/sessions/{stopped['id']}/terminal/ws",
                headers={"Authorization": f"Bearer {alice_tok}", "Origin": valid_origin},
            ):
                pass
        assert exc_state.value.code in {4409, 1006}

        # 5) Owner WS -> connected, pwd, ls, nvidia-smi, resize, exit, clean teardown
        with client.websocket_connect(
            ws_url,
            headers={"Authorization": f"Bearer {alice_tok}", "Origin": valid_origin},
        ) as ws:
            first = ws.receive_json()
            assert first.get("type") == "status"
            assert first.get("state") == "connected"
            assert first.get("session_id") == running["id"]

            # Wait for initial prompt
            _drain_ws_until(ws, lambda text, _: "# " in text or "$ " in text)

            # pwd
            ws.send_json({"type": "input", "data": "pwd\n"})
            pwd_out, _ = _drain_ws_until(ws, lambda text, _: "/content" in text)
            assert "/content" in pwd_out

            # ls
            ws.send_json({"type": "input", "data": "ls\n"})
            _drain_ws_until(ws, lambda text, _: "# " in text or "$ " in text)

            # nvidia-smi
            ws.send_json({"type": "input", "data": "nvidia-smi\n"})
            smi_out, _ = _drain_ws_until(ws, lambda text, _: "NVIDIA-SMI" in text and "CUDA Version" in text)
            assert "NVIDIA-SMI" in smi_out

            # resize frame accepted cleanly without dropping connection
            ws.send_json({"type": "resize", "cols": 140, "rows": 40})
            ws.send_json({"type": "ping"})
            _, ping_frames = _drain_ws_until(
                ws, lambda _, frames: any(f.get("type") == "pong" for f in frames)
            )
            assert any(f.get("type") == "pong" for f in ping_frames)

            # exit tears down session cleanly
            ws.send_json({"type": "input", "data": "exit\n"})
            exit_out, _ = _drain_ws_until(ws, lambda text, _: "logout" in text)
            assert "logout" in exit_out

        # Ensure TerminalSessionManager released the active terminal slot
        term_mgr = getattr(app_state, "terminal_manager", None)
        assert term_mgr is not None
        assert len(term_mgr._by_session.get(running["id"], {})) == 0


# ---------------------------------------------------------------------------
# 4. SSH / VS Code Remote-SSH info contract, shell escaping & zero secrets
# ---------------------------------------------------------------------------


async def test_ssh_info_contract_escaping_and_zero_secrets(
    mock_auth_plugin_factory,
    app_context_factory,
) -> None:
    plugin, alice_tok, bob_tok, _ = _build_multi_user_plugin()
    _, plugin_spec = mock_auth_plugin_factory(plugin)
    alice_hdr = {"Authorization": f"Bearer {alice_tok}"}
    bob_hdr = {"Authorization": f"Bearer {bob_tok}"}
    secret_sentinel = "synth-test-session-secret-0123456789abcdef"

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
            "COLAB_SESSION_SECRET": secret_sentinel,
            "COLAB_SSH_BASTION_HOST": "bastion.example",
            "COLAB_SSH_REMOTE_CLI_BIN": "/usr/local/bin/colab",
        }
    ) as ctx:
        running = await _seed_session_row(
            ctx.state,
            owner="alice",
            name="ssh-box",
            status="RUNNING",
            provider_id="rt-ssh-01",
            allocation_phase="IDENTIFIED",
        )
        stopped = await _seed_session_row(
            ctx.state,
            owner="alice",
            name="ssh-stopped",
            status="STOPPED",
            provider_id=None,
            allocation_phase="VERIFIED_ABSENT",
        )

        # non-owner -> 403
        r_forb = await ctx.client.get(f"/api/v1/sessions/{running['id']}/ssh-info", headers=bob_hdr)
        assert r_forb.status_code == 403
        _assert_error_envelope(r_forb.json(), expected_code="forbidden")

        # non-RUNNING -> 409
        r_stopped = await ctx.client.get(f"/api/v1/sessions/{stopped['id']}/ssh-info", headers=alice_hdr)
        assert r_stopped.status_code == 409
        _assert_error_envelope(r_stopped.json(), expected_code="session_not_running")

        # owner with bastion configured -> 200 valid escaped snippet & zero secrets
        r_ok = await ctx.client.get(f"/api/v1/sessions/{running['id']}/ssh-info", headers=alice_hdr)
        assert r_ok.status_code == 200
        info = r_ok.json()
        assert info["bastion_configured"] is True
        assert info["bastion_host"] == "bastion.example"
        assert info["session_name"] == "ssh-box"
        assert info["vscode_uri"] == f"vscode://vscode-remote/ssh-remote+{info['host_alias']}/content"
        assert "bastion.example" in info["ssh_command"]
        assert "bastion.example" in info["ssh_config_snippet"]
        assert "/usr/local/bin/colab" in info["ssh_config_snippet"]
        assert "ProxyCommand " in info["ssh_config_snippet"]
        # Validate ssh_command tokenizes cleanly without unbalanced quotes
        tokens = shlex.split(info["ssh_command"])
        assert tokens[0] == "ssh"
        assert f"root@{info['host_alias']}" in tokens

        serialized = json.dumps(info)
        for forbidden in ("COLAB_SESSION_SECRET", secret_sentinel, "ya29.", "Bearer"):
            assert forbidden not in serialized, f"Secret token marker {forbidden!r} leaked in ssh-info!"


# ---------------------------------------------------------------------------
# 5. Session Files round-trip, path traversal rejection & cross-owner isolation
# ---------------------------------------------------------------------------


async def test_session_files_roundtrip_traversal_and_isolation(
    mock_auth_plugin_factory,
    app_context_factory,
) -> None:
    plugin, alice_tok, bob_tok, _ = _build_multi_user_plugin()
    _, plugin_spec = mock_auth_plugin_factory(plugin)
    alice_hdr = {"Authorization": f"Bearer {alice_tok}"}
    bob_hdr = {"Authorization": f"Bearer {bob_tok}"}

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
        }
    ) as ctx:
        running = await _start_mock_session_and_wait_running(
            ctx,
            session_name="files-box",
            headers=alice_hdr,
            accelerator="T4",
        )
        sid = running["id"]

        # Upload -> List -> Download (byte-exact) -> Delete round-trip under /content
        sample_bytes = b"\x00\x01colab-easy2use-v220-binary-check\xff\n"
        r_up = await ctx.client.post(
            f"/api/v1/sessions/{sid}/files/upload",
            params={"dir": "/content", "filename": "sample.bin"},
            content=sample_bytes,
            headers=alice_hdr,
        )
        assert r_up.status_code == 200
        assert r_up.json()["ok"] is True
        assert r_up.json()["path"] == "/content/sample.bin"
        assert r_up.json()["size"] == len(sample_bytes)

        r_ls = await ctx.client.get(
            f"/api/v1/sessions/{sid}/files",
            params={"path": "/content"},
            headers=alice_hdr,
        )
        assert r_ls.status_code == 200
        names = [item["name"] for item in r_ls.json()["items"]]
        assert "sample.bin" in names

        r_dl = await ctx.client.get(
            f"/api/v1/sessions/{sid}/files/download",
            params={"path": "/content/sample.bin"},
            headers=alice_hdr,
        )
        assert r_dl.status_code == 200
        assert r_dl.content == sample_bytes

        # Cross-owner list / upload / download / delete -> 403
        assert (
            await ctx.client.get(f"/api/v1/sessions/{sid}/files", params={"path": "/content"}, headers=bob_hdr)
        ).status_code == 403
        assert (
            await ctx.client.post(
                f"/api/v1/sessions/{sid}/files/upload",
                params={"dir": "/content", "filename": "evil.txt"},
                content=b"nope",
                headers=bob_hdr,
            )
        ).status_code == 403
        assert (
            await ctx.client.get(
                f"/api/v1/sessions/{sid}/files/download",
                params={"path": "/content/sample.bin"},
                headers=bob_hdr,
            )
        ).status_code == 403
        assert (
            await ctx.client.delete(
                f"/api/v1/sessions/{sid}/files",
                params={"path": "/content/sample.bin"},
                headers=bob_hdr,
            )
        ).status_code == 403

        # Path traversal vectors -> 400
        for bad_path in ("../etc/passwd", "/etc/passwd", "foo/../../bar"):
            r_bad_ls = await ctx.client.get(
                f"/api/v1/sessions/{sid}/files",
                params={"path": bad_path},
                headers=alice_hdr,
            )
            assert r_bad_ls.status_code == 400, f"Traversal {bad_path!r} not rejected on list"

            r_bad_dl = await ctx.client.get(
                f"/api/v1/sessions/{sid}/files/download",
                params={"path": bad_path},
                headers=alice_hdr,
            )
            assert r_bad_dl.status_code == 400, f"Traversal {bad_path!r} not rejected on download"

        # Filename with '/' or '..' -> 400
        for bad_name in ("sub/evil.txt", ".."):
            r_bad_up = await ctx.client.post(
                f"/api/v1/sessions/{sid}/files/upload",
                params={"dir": "/content", "filename": bad_name},
                content=b"bad",
                headers=alice_hdr,
            )
            assert r_bad_up.status_code == 400, f"Bad filename {bad_name!r} not rejected on upload"

        # Delete /content root -> 400
        r_del_root = await ctx.client.delete(
            f"/api/v1/sessions/{sid}/files",
            params={"path": "/content"},
            headers=alice_hdr,
        )
        assert r_del_root.status_code == 400

        # Delete uploaded file -> 200 and no longer listed
        r_del = await ctx.client.delete(
            f"/api/v1/sessions/{sid}/files",
            params={"path": "/content/sample.bin"},
            headers=alice_hdr,
        )
        assert r_del.status_code == 200
        assert r_del.json()["ok"] is True

        r_ls_after = await ctx.client.get(
            f"/api/v1/sessions/{sid}/files",
            params={"path": "/content"},
            headers=alice_hdr,
        )
        assert r_ls_after.status_code == 200
        assert "sample.bin" not in [item["name"] for item in r_ls_after.json()["items"]]


# ---------------------------------------------------------------------------
# 6. Multi-session concurrency, state exposure, scoped recipes & proxy cookie pinning
# ---------------------------------------------------------------------------


async def test_multi_session_concurrency_and_proxy_cookie_pinning(
    mock_auth_plugin_factory,
    app_context_factory,
) -> None:
    plugin, alice_tok, bob_tok, _ = _build_multi_user_plugin()
    _, plugin_spec = mock_auth_plugin_factory(plugin)
    alice_hdr = {"Authorization": f"Bearer {alice_tok}"}
    bob_hdr = {"Authorization": f"Bearer {bob_tok}"}

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
            "COLAB_MAX_CONCURRENT_SESSIONS": "4",
        }
    ) as ctx:
        assert isinstance(ctx.state.tunnels, MultiSlotTunnelRegistry)

        class _FakeUpstreamTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    status_code=200,
                    headers={"content-type": "text/plain"},
                    content=f"upstream:{request.url.port}".encode("utf-8"),
                )

            async def aclose(self) -> None:
                return None

        ctx.app.state.proxy_transport = _FakeUpstreamTransport()

        s_main = await _start_mock_session_and_wait_running(
            ctx,
            session_name="main",
            headers=alice_hdr,
            accelerator="T4",
        )
        s_gpu2 = await _start_mock_session_and_wait_running(
            ctx,
            session_name="gpu-2",
            headers=alice_hdr,
            accelerator="L4",
        )
        assert s_main["status"] == "RUNNING"
        assert s_gpu2["status"] == "RUNNING"
        assert s_main["id"] != s_gpu2["id"]

        # Open distinct tunnel slots in MultiSlotTunnelRegistry for both running sessions
        b_main = await ctx.state.tunnels.open_tunnel(
            session_id=s_main["id"],
            owner=s_main["owner"],
            session_name=s_main["name"],
            provider_id=s_main["provider_id"],
        )
        b_gpu2 = await ctx.state.tunnels.open_tunnel(
            session_id=s_gpu2["id"],
            owner=s_gpu2["owner"],
            session_name=s_gpu2["name"],
            provider_id=s_gpu2["provider_id"],
        )
        assert b_main.port_for("llama") != b_gpu2.port_for("llama")
        main_gpu_ports = {v for k, v in b_main.tool_ports.items() if k != "marimo"}
        gpu2_gpu_ports = {v for k, v in b_gpu2.tool_ports.items() if k != "marimo"}
        assert main_gpu_ports.isdisjoint(gpu2_gpu_ports)

        # GET /api/v1/state exposes version == "2.2.0", active_sessions (len 2), tunnels_by_session (len 2)
        r_state = await ctx.client.get("/api/v1/state", headers=alice_hdr)
        assert r_state.status_code == 200
        st = r_state.json()
        assert st["version"] == "2.2.0"
        assert len(st["active_sessions"]) == 2
        assert len(st["tunnels_by_session"]) == 2
        assert s_main["id"] in st["tunnels_by_session"]
        assert s_gpu2["id"] in st["tunnels_by_session"]

        # GET /api/v1/recipes?session_id=<gpu2_id> works for owner and blocks non-owner
        r_rec_ok = await ctx.client.get(
            "/api/v1/recipes",
            params={"session_id": s_gpu2["id"]},
            headers=alice_hdr,
        )
        assert r_rec_ok.status_code == 200
        assert isinstance(r_rec_ok.json().get("items"), list)

        r_rec_forb = await ctx.client.get(
            "/api/v1/recipes",
            params={"session_id": s_gpu2["id"]},
            headers=bob_hdr,
        )
        assert r_rec_forb.status_code == 403
        _assert_error_envelope(r_rec_forb.json(), expected_code="forbidden")

        # Proxy ?session_id=<id> sets colab_tool_sid_<tool> cookie (HttpOnly, SameSite=Lax)
        r_proxy = await ctx.client.get(
            "/llama/status",
            params={"session_id": s_gpu2["id"]},
            headers=alice_hdr,
        )
        assert r_proxy.status_code == 200
        assert r_proxy.content == f"upstream:{b_gpu2.port_for('llama')}".encode("utf-8")
        set_cookies = [v for k, v in r_proxy.headers.multi_items() if k.lower() == "set-cookie"]
        pin_cookie = next((c for c in set_cookies if "colab_tool_sid_llama=" in c), "")
        assert pin_cookie, f"Expected colab_tool_sid_llama cookie in {set_cookies!r}"
        assert f"colab_tool_sid_llama={s_gpu2['id']}" in pin_cookie
        assert "httponly" in pin_cookie.lower()
        assert "samesite=lax" in pin_cookie.lower()

        # Cross-owner proxy request with alice's session_id is denied (403)
        r_proxy_forb = await ctx.client.get(
            "/llama/status",
            params={"session_id": s_gpu2["id"]},
            headers=bob_hdr,
        )
        assert r_proxy_forb.status_code == 403
        _assert_error_envelope(r_proxy_forb.json(), expected_code="forbidden")


# ---------------------------------------------------------------------------
# 7. Critic-1 & Critic-2 security, wire-contract & lifecycle regression tests
# ---------------------------------------------------------------------------


async def test_ssh_info_rejects_shell_metacharacters_in_http_proxy(
    mock_auth_plugin_factory,
    app_context_factory,
) -> None:
    """C1-BLOCKER-1: COLAB_HTTP_PROXY containing $(id) must be omitted from proxy_command_bastion."""
    plugin, alice_tok, _, _ = _build_multi_user_plugin()
    _, plugin_spec = mock_auth_plugin_factory(plugin)
    alice_hdr = {"Authorization": f"Bearer {alice_tok}"}

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
            "COLAB_SSH_BASTION_HOST": "bastion.example",
            "COLAB_SSH_REMOTE_CLI_BIN": "/usr/local/bin/colab",
            "COLAB_HTTP_PROXY": "http://proxy.example:8080/$(id)",
        }
    ) as ctx:
        running = await _seed_session_row(
            ctx.state,
            owner="alice",
            name="proxy-check",
            status="RUNNING",
            provider_id="rt-proxy-01",
            allocation_phase="IDENTIFIED",
        )
        resp = await ctx.client.get(f"/api/v1/sessions/{running['id']}/ssh-info", headers=alice_hdr)
        assert resp.status_code == 200
        info = resp.json()
        pcb = info.get("proxy_command_bastion") or ""
        assert "$(id)" not in pcb
        assert "HTTP_PROXY=" not in pcb


async def test_cli_download_file_read_bytes_false_and_413_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mock_auth_plugin_factory,
    app_context_factory,
) -> None:
    """C1-BLOCKER-4: download_file(read_bytes=False) skips RAM buffering and API enforces disk-based 413."""
    from colab_easy2use.api import session_files as sf_mod

    provider = CliColabProvider(Settings(mock_mode=False))
    dst = tmp_path / "large.bin"

    async def _fake_run(args: list[str], *, action: str = "cli", timeout_s: float = 60.0) -> ExecResult:
        assert action == "download"
        dst.write_bytes(b"0123456789abcdef")
        return ExecResult(exit_code=0, stdout="", stderr="")

    monkeypatch.setattr(provider, "_run", _fake_run)
    result = await provider.download_file(
        "rt-1", "content/large.bin", dst, name="dl-box", read_bytes=False
    )
    assert result == b""
    assert dst.is_file() and dst.stat().st_size == 16

    plugin, alice_tok, _, _ = _build_multi_user_plugin()
    _, plugin_spec = mock_auth_plugin_factory(plugin)
    alice_hdr = {"Authorization": f"Bearer {alice_tok}"}

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
        }
    ) as ctx:
        running = await _start_mock_session_and_wait_running(
            ctx, session_name="dl413-box", headers=alice_hdr, accelerator="T4"
        )
        sid = running["id"]

        # Seed a file slightly larger than patched MAX_UPLOAD_BYTES
        monkeypatch.setattr(sf_mod, "MAX_UPLOAD_BYTES", 32)
        async def _fake_big_download(
            provider_id: str,
            remote_path: str,
            local_path: Path | str,
            *,
            name: str | None = None,
            read_bytes: bool = True,
        ) -> bytes | None:
            assert read_bytes is False
            Path(local_path).write_bytes(b"x" * 64)
            return b""

        monkeypatch.setattr(ctx.provider, "download_file", _fake_big_download)
        r_dl = await ctx.client.get(
            f"/api/v1/sessions/{sid}/files/download",
            params={"path": "/content/huge.bin"},
            headers=alice_hdr,
        )
        assert r_dl.status_code == 413
        _assert_error_envelope(r_dl.json(), expected_code="payload_too_large")


def test_cli_validate_transfer_path_rejects_outside_content() -> None:
    """C2-BLOCKER-4: CliColabProvider._validate_transfer_path rejects paths outside /content."""
    from colab_easy2use.providers.base import ConfigError

    for bad in ("/etc/passwd", "etc/passwd"):
        with pytest.raises(ConfigError):
            CliColabProvider._validate_transfer_path(bad)


def test_settings_and_ssh_argv_reject_injection() -> None:
    """C1-HIGH-5: Reject injected COLAB_CLI_BIN and unsafe interactive SSH targets."""
    from colab_easy2use.providers.base import ConfigError

    with pytest.raises((ValueError, ConfigError)):
        Settings.from_env({"COLAB_CLI_BIN": "colab\nLocalCommand id"})

    provider = CliColabProvider(Settings(mock_mode=False))
    for bad_target in ("sess%h", "-foo"):
        with pytest.raises(ConfigError):
            provider.build_interactive_ssh_argv(bad_target)


def test_proxy_blocks_colab_tool_sid_cookie() -> None:
    """C1-HIGH-8: Proxy must strip colab_tool_sid_* session-pinning cookies from upstream requests."""
    from colab_easy2use.proxy.http import _is_blocked_cookie_name

    assert _is_blocked_cookie_name("colab_tool_sid_llama", set()) is True


async def test_reconcile_unidentified_absent_preserves_cu_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    mock_auth_plugin_factory,
    app_context_factory,
) -> None:
    """C2-HIGH-2: Preserve cu_used=0.5 when started_at=None, fail closed on inventory error, and block name match."""
    plugin, alice_tok, _, _ = _build_multi_user_plugin()
    _, plugin_spec = mock_auth_plugin_factory(plugin)
    alice_hdr = {"Authorization": f"Bearer {alice_tok}"}

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
        }
    ) as ctx:
        pending = await _seed_session_row(
            ctx.state,
            owner="alice",
            name="reconcile-dup-name",
            status="CLEANUP_PENDING",
            provider_id=None,
            allocation_phase="DISPATCHED",
            started_at=None,
            cu_used=0.5,
        )

        # Inventory error -> must fail closed (non-200) and leave session CLEANUP_PENDING
        orig_list = ctx.provider.list_runtimes

        async def _boom() -> list[Any]:
            raise RuntimeError("inventory unreachable")

        monkeypatch.setattr(ctx.provider, "list_runtimes", _boom)
        with pytest.raises(RuntimeError, match="inventory unreachable"):
            await ctx.state.sessions.reconcile_unidentified_absent(
                pending["id"], expected_owner="alice", confirmed=True
            )
        still = await ctx.state.repos.sessions.get(pending["id"])
        assert still is not None and still["status"] == "CLEANUP_PENDING"

        # Restore inventory and seed a tracked runtime (different owner) with matching session["name"] -> 409 blocked
        monkeypatch.setattr(ctx.provider, "list_runtimes", orig_list)
        await _seed_session_row(
            ctx.state,
            owner="bob",
            name="reconcile-dup-name",
            status="RUNNING",
            provider_id="rt-name-match-01",
            allocation_phase="IDENTIFIED",
        )
        ctx.provider.seed_orphan_runtime(
            provider_id="rt-name-match-01",
            name="reconcile-dup-name",
            accelerator="T4",
        )
        r_block = await ctx.client.post(
            f"/api/v1/sessions/{pending['id']}/reconcile-absent",
            headers=alice_hdr,
            json={"confirmed": True},
        )
        assert r_block.status_code == 409
        _assert_error_envelope(r_block.json(), expected_code="untracked_runtime_present")

        # Remove matching runtime -> 200 and cu_used=0.5 is preserved!
        await ctx.provider.terminate("rt-name-match-01")
        r_ok = await ctx.client.post(
            f"/api/v1/sessions/{pending['id']}/reconcile-absent",
            headers=alice_hdr,
            json={"confirmed": True},
        )
        assert r_ok.status_code == 200
        sess = r_ok.json()["session"]
        assert sess["status"] == "STOPPED"
        assert float(sess["cu_used"]) == pytest.approx(0.5)


async def test_session_files_subdir_upload_lands_in_subdir(
    mock_auth_plugin_factory,
    app_context_factory,
) -> None:
    """C2-BLOCKER-3: Upload with ?dir=/content/subdir writes /content/subdir/foo.txt, NOT /content/foo.txt."""
    plugin, alice_tok, _, _ = _build_multi_user_plugin()
    _, plugin_spec = mock_auth_plugin_factory(plugin)
    alice_hdr = {"Authorization": f"Bearer {alice_tok}"}

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
        }
    ) as ctx:
        running = await _start_mock_session_and_wait_running(
            ctx, session_name="subdir-box", headers=alice_hdr, accelerator="T4"
        )
        sid = running["id"]

        r_up = await ctx.client.post(
            f"/api/v1/sessions/{sid}/files/upload?dir=/content/subdir",
            headers={**alice_hdr, "X-Filename": "foo.txt"},
            content=b"subdir-payload",
        )
        assert r_up.status_code == 200
        assert r_up.json()["path"] == "/content/subdir/foo.txt"

        r_sub = await ctx.client.get(
            f"/api/v1/sessions/{sid}/files",
            params={"path": "/content/subdir"},
            headers=alice_hdr,
        )
        assert r_sub.status_code == 200
        assert "foo.txt" in [item["name"] for item in r_sub.json()["items"]]

        r_root = await ctx.client.get(
            f"/api/v1/sessions/{sid}/files",
            params={"path": "/content"},
            headers=alice_hdr,
        )
        assert r_root.status_code == 200
        assert "foo.txt" not in [item["name"] for item in r_root.json()["items"]]


async def test_stop_session_closes_active_terminal_without_tunnel_slot(
    mock_auth_plugin_factory,
    app_context_factory,
) -> None:
    """C2-HIGH-1: stop_session() must close active terminals even when no tunnel slot exists."""
    plugin, alice_tok, _, _ = _build_multi_user_plugin()
    _, plugin_spec = mock_auth_plugin_factory(plugin)
    alice_hdr = {"Authorization": f"Bearer {alice_tok}"}

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
        }
    ) as ctx:
        running = await _start_mock_session_and_wait_running(
            ctx, session_name="term-stop-box", headers=alice_hdr, accelerator="T4"
        )
        sid = running["id"]

        # Ensure NO tunnel slot is open for this session
        await ctx.state.tunnels.close_tunnel(sid)
        assert ctx.state.tunnels.get_binding(sid) is None

        # Open an active terminal directly on terminal_manager
        term_mgr = ctx.state.terminal_manager
        term = await term_mgr.open(running, ctx.provider, cols=80, rows=24)
        assert not term.closed
        assert len(term_mgr._by_session.get(sid, {})) == 1

        await ctx.state.sessions.stop_session(
            session_id=sid, expected_owner="alice", reason="test_stop"
        )
        assert term.closed is True
        assert len(term_mgr._by_session.get(sid, {})) == 0


def test_frontend_session_ops_wire_contract() -> None:
    """Static wire-contract check on frontend/src/api/sessionOps.ts."""
    repo_root = Path(__file__).resolve().parents[1]
    src = (repo_root / "frontend" / "src" / "api" / "sessionOps.ts").read_text(encoding="utf-8")
    assert "/terminal/ws" in src
    assert "/files/upload?dir=" in src
    assert "confirm_absent" not in src
