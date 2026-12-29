"""Stage 5 Fix-to-Zero Backend Regression Suite (BE-P0-01..16, BE-P1-01..12, BE-P2-01..04).

Strictly 0-CU (`COLAB_MOCK_MODE=1`), zero real SMTP, zero Track B dependencies.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import yaml

import colab_easy2use
from colab_easy2use.api.proxy import TunnelBinding, _resolve_request_transport
from colab_easy2use.api.schemas import ExperimentSpec
from colab_easy2use.auth.authz import PolicyEngine
from colab_easy2use.auth.base import (
    MICRO_CU_SCALE,
    Principal,
    QuotaProfile,
    build_frozen_quota_profile,
)
from colab_easy2use.auth.token import SESSION_COOKIE_NAME, TokenAuthBackend
from colab_easy2use.cli import main as cli_main
from colab_easy2use.db.database import Database
from colab_easy2use.db.repositories import RevisionConflictError, now_ms
from colab_easy2use.ops.backup import (
    LocalBackupCoordinator,
    SQLiteBackupParticipant,
)
from colab_easy2use.providers.base import (
    AllocationOutcomeUnknownError,
    AuthError,
    CapacityError,
    ConfigError,
    ExecResult,
    RateLimitError,
    UsageInfo,
)
from colab_easy2use.providers.cli import (
    CliColabProvider,
    EvidenceClassifier,
    build_lora_cli_args,
    build_lora_training_overrides,
    patch_comfy_workflow,
)
from colab_easy2use.proxy.http import ProxyTransportManager
from colab_easy2use.services.allocation_policy import (
    CapacityCircuitBreaker,
    KeyedLockRegistry,
)
from colab_easy2use.services.budget import BudgetExceededError
from colab_easy2use.services.juicer import compute_diffusion_vram_gib, estimate_vram
from colab_easy2use.services.recipes import compile_experiment_spec
from colab_easy2use.services.usage_cache import UsageCache
from colab_easy2use.state import ControllerLock, ControllerLockError


def test_package_version_is_2_1_2() -> None:
    assert colab_easy2use.__version__ == "2.1.2"


def test_marimo_version_ssot_and_missing_version_rejected() -> None:
    import importlib.util
    import tomllib

    from colab_easy2use.services.tunnels import (
        MARIMO_EXPECTED_VERSION,
        MultiSlotTunnelRegistry,
    )

    repo_root = Path(__file__).resolve().parents[1]
    pyproject_ver = str(
        tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    ).strip()

    spec = importlib.util.spec_from_file_location("marimo_asgi_ssot", repo_root / "notebooks" / "marimo_asgi.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert pyproject_ver == colab_easy2use.__version__ == MARIMO_EXPECTED_VERSION == mod.MARIMO_LAB_VERSION

    # Ensure _probe_marimo_healthz fails closed when version is missing
    async def _check_missing_ver() -> tuple[bool, str | None]:
        async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await reader.readuntil(b"\r\n\r\n")
            body = json.dumps({"ok": True, "status": "ok", "notebooks": {"lora": "ready", "diffusion": "ready"}}).encode("utf-8")
            resp = (
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                + body
            )
            writer.write(resp)
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(_handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async with server:
            return await MultiSlotTunnelRegistry._probe_marimo_healthz(port, timeout_s=1.0)

    ok, err = asyncio.run(_check_missing_ver())
    assert ok is False
    assert err == "MARIMO_VERSION_MISMATCH"


async def test_r2_p0_09_head_design_tokens_returns_200_with_etag_vary_cache_control(
    app_context_factory,
) -> None:
    """Regression test for P0-09: HEAD /assets/design-tokens.css returns 200 + strong ETag + Vary + Cache-Control."""
    async with app_context_factory() as ctx:
        headers = {"Accept-Encoding": "gzip"}
        head_resp = await ctx.client.head("/assets/design-tokens.css", headers=headers)
        assert head_resp.status_code == 200, (
            f"Expected 200 on HEAD /assets/design-tokens.css, got {head_resp.status_code}"
        )
        assert head_resp.content == b"", "HEAD response body must be empty"

        etag = head_resp.headers.get("etag", "")
        assert etag and not etag.startswith("W/"), f"Expected strong ETag, got {etag!r}"
        vary = head_resp.headers.get("vary", "").lower()
        assert "accept-encoding" in vary, f"Expected Vary: Accept-Encoding, got {vary!r}"
        cc = head_resp.headers.get("cache-control", "").lower()
        assert "must-revalidate" in cc and "max-age=0" in cc, (
            f"Expected must-revalidate Cache-Control, got {cc!r}"
        )

        get_resp = await ctx.client.get("/assets/design-tokens.css", headers=headers)
        assert get_resp.status_code == 200
        assert get_resp.headers.get("etag") == etag
        assert "accept-encoding" in get_resp.headers.get("vary", "").lower()


# ---------------------------------------------------------------------------
# BE-P0-01: Single-lease concurrency cap (default=1) [202, 409] & quote gate
# ---------------------------------------------------------------------------


async def test_p0_01_single_lease_concurrency_cap_and_quote_gate(
    app_context_factory,
) -> None:
    async with app_context_factory() as ctx:
        assert ctx.state.config.max_concurrent_sessions == 1
        ctx.provider.allocate_delay_s = 0.05

        r1, r2 = await asyncio.gather(
            ctx.client.post(
                "/api/v1/gpu/start",
                json={"accelerator": "L4", "session_name": "slot-a", "confirmed": True},
            ),
            ctx.client.post(
                "/api/v1/gpu/start",
                json={"accelerator": "T4", "session_name": "slot-b", "confirmed": True},
            ),
        )
        codes = sorted([r1.status_code, r2.status_code])
        assert codes == [202, 409], f"Expected [202, 409] single-lease race, got {codes}"

        rejected = r1 if r1.status_code == 409 else r2
        err_body = rejected.json()["error"]
        assert err_body["details"].get("reason") == "max_concurrent_sessions"
        assert ctx.provider.active_runtime_count == 1

        # Quote endpoint also reports max_concurrent_sessions inadmissible when slot full
        q_resp = await ctx.client.post(
            "/api/v1/gpu/quote",
            json={"accelerator": "T4", "duration_minutes": 15},
        )
        assert q_resp.status_code == 200
        q_body = q_resp.json()
        assert q_body["quota_ok"] is False
        assert q_body["blocking_code"] == "max_concurrent_sessions"


# ---------------------------------------------------------------------------
# BE-P0-02: Tunnel cancellation during open_tunnel does NOT self-deadlock
# ---------------------------------------------------------------------------


async def test_p0_02_tunnel_open_cancellation_no_deadlock(
    app_context_factory, monkeypatch
) -> None:
    async with app_context_factory() as ctx:
        tunnels = ctx.state.tunnels
        monkeypatch.setattr(ctx.provider, "is_mock", False)

        spawn_entered = asyncio.Event()
        teardown_bindings: list[Any] = []
        tunnels.register_teardown_hook(lambda b: teardown_bindings.append(b))

        async def _slow_spawn(slot: Any) -> bool:
            spawn_entered.set()
            await asyncio.sleep(30.0)
            return True

        monkeypatch.setattr(tunnels, "_spawn_slot_process", _slow_spawn)

        task = asyncio.create_task(
            tunnels.open_tunnel(
                session_id="sess_cancel_1",
                owner="alice",
                session_name="cancel-me",
                provider_id="m-s-cancel1",
            )
        )
        await asyncio.wait_for(spawn_entered.wait(), timeout=2.0)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)

        # Slot removed, ports freed, teardown hooks invoked — no deadlock!
        assert tunnels.get_binding("sess_cancel_1") is None
        assert len(tunnels._allocated_ports) == 0
        assert len(teardown_bindings) == 1
        assert teardown_bindings[0].session_id == "sess_cancel_1"


# ---------------------------------------------------------------------------
# BE-P0-03: ProxyTransportManager per-(session_id, generation) isolation
# ---------------------------------------------------------------------------


async def test_p0_03_proxy_transport_manager_per_session_isolation(
    app_context_factory,
) -> None:
    async with app_context_factory() as ctx:
        # Must NOT shadow proxy_transport_manager with app.state.proxy_transport
        assert getattr(ctx.app.state, "proxy_transport", None) is None
        mgr = ctx.app.state.proxy_transport_manager
        assert isinstance(mgr, ProxyTransportManager)

        fake_req = SimpleNamespace(app=ctx.app)
        b1 = TunnelBinding(session_id="s1", session_owner="alice", tunnel_owner="alice", generation=1)
        b2 = TunnelBinding(session_id="s2", session_owner="bob", tunnel_owner="bob", generation=2)
        b1_gen3 = TunnelBinding(session_id="s1", session_owner="alice", tunnel_owner="alice", generation=3)

        t1 = _resolve_request_transport(fake_req, b1)  # type: ignore[arg-type]
        t2 = _resolve_request_transport(fake_req, b2)  # type: ignore[arg-type]
        t1_next = _resolve_request_transport(fake_req, b1_gen3)  # type: ignore[arg-type]
        t_local = _resolve_request_transport(fake_req, None)  # type: ignore[arg-type]

        assert t1 is not t2
        assert t1 is not t1_next
        assert t1 is not t_local
        # Generating a newer generation for s1 evicts stale ("s1", 1) automatically
        assert len(mgr._transports) == 2
        assert ("s1", 1) not in mgr._transports
        assert ("s1", 3) in mgr._transports
        assert ("s2", 2) in mgr._transports

        # Teardown hook closes the exact (session_id, generation) transport
        await mgr.close_for_binding(SimpleNamespace(session_id="s1", generation=3))
        assert ("s1", 3) not in mgr._transports
        assert ("s2", 2) in mgr._transports


# ---------------------------------------------------------------------------
# BE-P0-04: Fail-closed compute_enabled when user_quotas row is absent
# ---------------------------------------------------------------------------


async def test_p0_04_fail_closed_missing_quota_row(
    app_context_factory, mock_auth_plugin_factory
) -> None:
    plugin, plugin_spec = mock_auth_plugin_factory()
    # Register a non-admin member with NO quota_profile AND NO user_quotas row in DB
    plugin.register_user(
        "usr_unseeded_01",
        roles={"user"},
        display_name="Unseeded Member",
        quota_profile=None,
    )
    plugin.users["usr_unseeded_01"].quota_profile = None
    tok, _ = plugin.issue_token("usr_unseeded_01")
    headers = {"X-Mock-Session": tok}

    # PolicyEngine itself fails closed when quota_profile is None
    pe = PolicyEngine()
    p = Principal(id="usr_unseeded_01", roles=frozenset({"user"}))
    assert pe.authorize(p, "use_compute") is False

    async with app_context_factory(
        env_overrides={"COLAB_AUTH_MODE": "plugin", "COLAB_AUTH_PLUGIN": plugin_spec}
    ) as ctx:
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            headers=headers,
            json={"accelerator": "L4", "session_name": "no-quota", "confirmed": True},
        )
        assert start_resp.status_code == 403
        assert start_resp.json()["error"]["code"] == "compute_disabled"
        assert ctx.provider.allocate_call_count == 0

        quote_resp = await ctx.client.post(
            "/api/v1/gpu/quote",
            headers=headers,
            json={"accelerator": "L4", "duration_minutes": 15},
        )
        assert quote_resp.status_code == 200
        assert quote_resp.json()["quota_ok"] is False
        assert quote_resp.json()["blocking_code"] == "compute_disabled"

        # Scheduler also fails closed -> transitions queued job to BLOCKED_QUOTA
        job = await ctx.state.scheduler.create_job(
            name="unseeded-job",
            job_type="custom_python",
            accelerator_pref="L4",
            payload={"script": "print(1)"},
            owner="usr_unseeded_01",
        )
        sched_res = await ctx.state.scheduler.process_once(auto_start_gpu=True)
        assert sched_res["ran"] is False
        assert sched_res.get("reason") == "blocked_quota"
        refreshed = await ctx.state.repos.batch_jobs.get(job["id"])
        assert refreshed is not None and refreshed["status"] == "BLOCKED_QUOTA"


# ---------------------------------------------------------------------------
# BE-P0-05: Admin guard reads state.policy_engine & fail-closed _is_admin
# ---------------------------------------------------------------------------


async def test_p0_05_policy_engine_admin_guard_and_fail_closed_is_admin(
    app_context_factory, mock_auth_plugin_factory
) -> None:
    from colab_easy2use.api import analytics, datasets, jobs, recipes, sessions

    plugin, plugin_spec = mock_auth_plugin_factory()
    admin_tok, _ = plugin.issue_token("usr_admin_0001")
    member_tok, _ = plugin.issue_token("usr_member_0003")

    async with app_context_factory(
        env_overrides={"COLAB_AUTH_MODE": "plugin", "COLAB_AUTH_PLUGIN": plugin_spec}
    ) as ctx:
        # Fail-closed _is_admin when principal is None under non-none auth_mode
        for mod in (analytics, datasets, jobs, recipes, sessions):
            assert mod._is_admin(None, ctx.state) is False
            assert mod._is_admin(None, None) is False

        # Non-admin denied by admin endpoint
        r_mem = await ctx.client.get(
            "/api/v1/admin/fleet", headers={"X-Mock-Session": member_tok}
        )
        assert r_mem.status_code == 403

        # Custom policy_engine on state.policy_engine is actually consulted!
        class _DenyFleetPolicy(PolicyEngine):
            def authorize(self, principal, action, **kwargs):
                if action == "admin_fleet":
                    return False
                return super().authorize(principal, action, **kwargs)

        ctx.state.policy_engine = _DenyFleetPolicy()
        r_adm_denied = await ctx.client.get(
            "/api/v1/admin/fleet", headers={"X-Mock-Session": admin_tok}
        )
        assert r_adm_denied.status_code == 403


# ---------------------------------------------------------------------------
# BE-P0-06: Redacted BudgetExceededError & non-admin GET /api/v1/settings
# ---------------------------------------------------------------------------


async def test_p0_06_redacted_budget_error_and_non_admin_settings(
    app_context_factory, mock_auth_plugin_factory
) -> None:
    plugin, plugin_spec = mock_auth_plugin_factory()
    member_tok, _ = plugin.issue_token("usr_member_0003")
    admin_tok, _ = plugin.issue_token("usr_admin_0001")

    async with app_context_factory(
        env_overrides={"COLAB_AUTH_MODE": "plugin", "COLAB_AUTH_PLUGIN": plugin_spec},
        initial_balance=0.25,
    ) as ctx:
        # Seed member quota so personal quota passes, triggering global account balance error
        await ctx.state.repos.user_quotas.upsert_with_occ(
            "usr_member_0003",
            QuotaProfile(
                compute_enabled=True,
                plan_name="starter",
                daily_cu_cap_uc=10 * MICRO_CU_SCALE,
                period_cu_cap_uc=40 * MICRO_CU_SCALE,
                session_cu_cap_uc=5 * MICRO_CU_SCALE,
                allowed_accelerators=("T4", "L4"),
            ),
            require_revision=False,
        )

        r = await ctx.client.post(
            "/api/v1/gpu/start",
            headers={"X-Mock-Session": member_tok},
            json={"accelerator": "L4", "session_name": "bal-leak-check", "confirmed": True},
        )
        assert r.status_code == 409
        body = r.json()["error"]
        assert body["message"] == "Shared compute capacity temporarily unavailable."
        for forbidden_key in (
            "balance",
            "available_balance",
            "effective_balance",
            "active_reserved",
            "daily_cap",
            "daily_used",
            "remaining_daily",
            "session_cap",
        ):
            assert forbidden_key not in body["details"]

        # GET /api/v1/settings redacted for non-admin, full for admin
        s_mem = await ctx.client.get(
            "/api/v1/settings", headers={"X-Mock-Session": member_tok}
        )
        assert s_mem.status_code == 200
        mem_data = s_mem.json()
        assert "daily_cu_cap" not in mem_data
        assert "session_cu_cap" not in mem_data
        assert "instance_id" not in mem_data
        assert "proxy_configured" not in mem_data
        assert "theme" in mem_data and "language" in mem_data

        s_adm = await ctx.client.get(
            "/api/v1/settings", headers={"X-Mock-Session": admin_tok}
        )
        assert s_adm.status_code == 200
        assert "daily_cu_cap" in s_adm.json()


# ---------------------------------------------------------------------------
# BE-P0-07: Dataset stale delete returns 409 (not 500)
# ---------------------------------------------------------------------------


async def test_p0_07_dataset_stale_delete_returns_409(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        created = await ctx.client.post(
            "/api/v1/datasets",
            json={
                "name": "occ_test.jsonl",
                "format": "alpaca",
                "content_text": '{"instruction":"a","input":"","output":"b"}\n',
            },
        )
        assert created.status_code == 201
        ds = created.json()["item"]
        ds_id = ds["id"]
        assert ds["revision"] == 1

        # Bump revision to 2
        upd = await ctx.client.put(
            f"/api/v1/datasets/{ds_id}",
            json={
                "expected_revision": 1,
                "content_text": '{"instruction":"c","input":"","output":"d"}\n',
            },
        )
        assert upd.status_code == 200
        assert upd.json()["item"]["revision"] == 2

        # Stale delete with expected_revision=1 MUST return 409 revision_conflict
        stale_del = await ctx.client.delete(
            f"/api/v1/datasets/{ds_id}", params={"expected_revision": 1}
        )
        assert stale_del.status_code == 409
        assert stale_del.json()["error"]["code"] == "revision_conflict"
        assert stale_del.json()["error"]["details"]["actual"] == 2

        # Fresh delete with expected_revision=2 succeeds
        ok_del = await ctx.client.delete(
            f"/api/v1/datasets/{ds_id}", params={"expected_revision": 2}
        )
        assert ok_del.status_code == 204


# ---------------------------------------------------------------------------
# BE-P0-08: Watchdog enforces personal user_quotas (daily/epoch/disabled/expiry)
# ---------------------------------------------------------------------------


async def test_p0_08_watchdog_enforces_personal_quota_in_both_loops(
    app_context_factory,
) -> None:
    async with app_context_factory() as ctx:
        await ctx.state.repos.user_quotas.upsert_with_occ(
            "alice",
            QuotaProfile(
                compute_enabled=True,
                plan_name="starter",
                daily_cu_cap_uc=5 * MICRO_CU_SCALE,
                period_cu_cap_uc=20 * MICRO_CU_SCALE,
                session_cu_cap_uc=3 * MICRO_CU_SCALE,
                allowed_accelerators=("L4",),
                access_epoch=1,
            ),
            require_revision=False,
        )
        start = await ctx.state.sessions.start_session(
            accelerator="L4",
            session_name="alice-wd",
            confirmed=True,
            owner="alice",
            is_admin=False,
        )
        sid = start["session"]["id"]

        # Bump owner's access_epoch / disable compute -> evaluate_budget_guard_once stops GPU immediately!
        await ctx.state.repos.user_quotas.freeze_owner_policy("alice", actor="admin", reason="frozen")
        stopped = await ctx.state.watchdog.evaluate_budget_guard_once()
        assert sid in stopped

        sess = await ctx.state.repos.sessions.get(sid)
        assert sess is not None and sess["status"] == "STOPPED"
        assert sess["stop_reason"] in {"owner_compute_disabled", "owner_access_epoch_revoked"}
        assert ctx.state.watchdog.last_heartbeat_mono > 0.0


# ---------------------------------------------------------------------------
# BE-P0-09: CANCELLING job finalizes cleanly to CANCELLED (never stranded)
# ---------------------------------------------------------------------------


async def test_p0_09_cancelling_job_finalizes_to_cancelled(
    app_context_factory, monkeypatch
) -> None:
    async with app_context_factory() as ctx:
        start = await ctx.state.sessions.start_session(
            accelerator="L4",
            session_name="sched-cancel",
            confirmed=True,
            owner="local",
            allow_scheduler=True,
        )
        sid = start["session"]["id"]
        job = await ctx.state.scheduler.create_job(
            name="slow-job",
            job_type="custom_python",
            accelerator_pref="L4",
            payload={"script": "print('slow')"},
            owner="local",
        )

        job_started = asyncio.Event()

        async def _slow_run_job(provider_id, job_dict, *, name=None, on_progress=None):
            job_started.set()
            await asyncio.sleep(15.0)
            return ExecResult(exit_code=0, stdout="done", stderr="", duration_ms=10)

        monkeypatch.setattr(ctx.provider, "run_job", _slow_run_job)

        proc_task = asyncio.create_task(ctx.state.scheduler.process_once(auto_start_gpu=False))
        await asyncio.wait_for(job_started.wait(), timeout=2.0)

        # Simulate stop_session marking running job CANCELLING in DB
        await ctx.state.repos.batch_jobs.mark_session_jobs_cancelling(
            sid, reason="user_stop", provider_scope=ctx.state.config.provider_scope
        )
        res = await asyncio.wait_for(proc_task, timeout=3.0)
        assert res["ran"] is True
        assert res["success_reported"] is False

        final_job = await ctx.state.repos.batch_jobs.get(job["id"])
        assert final_job is not None
        assert final_job["status"] == "CANCELLED"
        assert final_job["finished_at"] is not None
        assert final_job["attempt_id"] is None


# ---------------------------------------------------------------------------
# BE-P0-10: allocation_phase='IDENTIFIED' on RUNNING, 'VERIFIED_ABSENT' on terminal
# ---------------------------------------------------------------------------


async def test_p0_10_allocation_phase_transitions(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        start = await ctx.state.sessions.start_session(
            accelerator="L4", session_name="phase-ok", confirmed=True
        )
        sid = start["session"]["id"]
        running = await ctx.state.repos.sessions.get(sid)
        assert running is not None
        assert running["status"] == "RUNNING"
        assert running["allocation_phase"] == "IDENTIFIED"

        await ctx.state.sessions.stop_session(session_id=sid, reason="user_stop")
        stopped = await ctx.state.repos.sessions.get(sid)
        assert stopped is not None
        assert stopped["status"] == "STOPPED"
        assert stopped["allocation_phase"] == "VERIFIED_ABSENT"

        # Terminal ERROR path (e.g. capacity exhausted) also transitions to VERIFIED_ABSENT
        ctx.provider.unavailable_accelerators = {"L4", "T4"}
        with pytest.raises(CapacityError):
            await ctx.state.sessions.start_session(
                accelerator="L4",
                session_name="phase-err",
                confirmed=True,
                auto_fallback=False,
            )
        recent = await ctx.state.repos.sessions.list_recent(limit=5)
        err_rows = [r for r in recent if r["name"] == "phase-err"]
        assert len(err_rows) == 1
        assert err_rows[0]["status"] == "ERROR"
        assert err_rows[0]["allocation_phase"] == "VERIFIED_ABSENT"


# ---------------------------------------------------------------------------
# BE-P0-11: Admin owner terminate (sync STOPPING, no dup ops, real blocked_job_ids) + recent_stopped
# ---------------------------------------------------------------------------


async def test_p0_11_owner_terminate_and_fleet_recent_stopped(
    app_context_factory, mock_auth_plugin_factory
) -> None:
    plugin, plugin_spec = mock_auth_plugin_factory()
    admin_tok, _ = plugin.issue_token("usr_admin_0001")
    member_tok, _ = plugin.issue_token("usr_member_0003")

    async with app_context_factory(
        env_overrides={"COLAB_AUTH_MODE": "plugin", "COLAB_AUTH_PLUGIN": plugin_spec}
    ) as ctx:
        await ctx.state.repos.user_quotas.upsert_with_occ(
            "usr_member_0003",
            QuotaProfile(
                compute_enabled=True,
                plan_name="starter",
                daily_cu_cap_uc=10 * MICRO_CU_SCALE,
                period_cu_cap_uc=40 * MICRO_CU_SCALE,
                session_cu_cap_uc=5 * MICRO_CU_SCALE,
                allowed_accelerators=("T4", "L4"),
            ),
            require_revision=False,
        )
        start = await ctx.client.post(
            "/api/v1/gpu/start",
            headers={"X-Mock-Session": member_tok},
            json={"accelerator": "L4", "session_name": "m-gpu", "confirmed": True},
        )
        assert start.status_code == 202
        sid = start.json()["session"]["id"]

        queued_job = await ctx.state.scheduler.create_job(
            name="m-queued-job",
            job_type="custom_python",
            accelerator_pref="L4",
            payload={"script": "print(1)"},
            owner="usr_member_0003",
        )

        term = await ctx.client.post(
            "/api/v1/admin/owners/usr_member_0003/terminate",
            headers={"X-Mock-Session": admin_tok},
            json={"reason": "admin_revoke", "freeze_compute": True, "cancel_queued_jobs": True},
        )
        assert term.status_code == 202
        t_body = term.json()
        assert queued_job["id"] in t_body["blocked_job_ids"]

        # Wait briefly for async teardown task to settle
        for _ in range(40):
            op_r = await ctx.client.get(
                f"/api/v1/operations/{t_body['operation_id']}",
                headers={"X-Mock-Session": admin_tok},
            )
            if op_r.json()["status"] == "VERIFIED_STOPPED":
                break
            await asyncio.sleep(0.05)

        # Exactly ONE revoke_owner operation row (no duplicate operations rows!)
        ops = await ctx.state.repos.operations.list_recent(owner="usr_member_0003", limit=20)
        revoke_ops = [o for o in ops if o["op_type"] == "revoke_owner"]
        assert len(revoke_ops) == 1
        assert revoke_ops[0]["operation_id"] == t_body["operation_id"]
        assert revoke_ops[0]["status"] == "VERIFIED_STOPPED"

        # Fleet reports active_count=0 AND recent_stopped contains the terminated session!
        fleet_r = await ctx.client.get(
            "/api/v1/admin/fleet", headers={"X-Mock-Session": admin_tok}
        )
        assert fleet_r.status_code == 200
        fleet = fleet_r.json()
        assert fleet["active_count"] == 0
        recent_ids = [s["session_id"] for s in fleet["recent_stopped"]]
        assert sid in recent_ids


# ---------------------------------------------------------------------------
# BE-P0-12: EvidenceClassifier signal / broken-pipe / post-dispatch
# ---------------------------------------------------------------------------


async def test_p0_12_evidence_classifier_signals_pipe_and_post_dispatch(
    make_settings, monkeypatch
) -> None:
    # Negative signal, POSIX 128+N, broken pipe, connection reset, EOF -> AllocationOutcomeUnknownError
    assert isinstance(
        EvidenceClassifier.classify(-9, "", "", action="allocate"),
        AllocationOutcomeUnknownError,
    )
    assert isinstance(
        EvidenceClassifier.classify(137, "", "", action="allocate"),
        AllocationOutcomeUnknownError,
    )
    assert isinstance(
        EvidenceClassifier.classify(143, "", "", action="allocate"),
        AllocationOutcomeUnknownError,
    )
    assert isinstance(
        EvidenceClassifier.classify(1, "", "BrokenPipeError: [Errno 32] Broken pipe", action="allocate"),
        AllocationOutcomeUnknownError,
    )
    assert isinstance(
        EvidenceClassifier.classify(1, "", "ConnectionResetError: remote end closed", action="allocate"),
        AllocationOutcomeUnknownError,
    )
    assert isinstance(
        EvidenceClassifier.classify(1, "", "unexpected EOF", action="allocate"),
        AllocationOutcomeUnknownError,
    )

    # Deterministic pre-dispatch errors still classify cleanly
    assert isinstance(
        EvidenceClassifier.classify(1, "", "HTTP 503 capacity exhausted", action="allocate", dispatched=False),
        CapacityError,
    )
    assert isinstance(
        EvidenceClassifier.classify(1, "", "HTTP 401 Unauthorized", action="allocate", dispatched=False),
        AuthError,
    )
    assert isinstance(
        EvidenceClassifier.classify(1, "", "HTTP 429 Too Many Requests", action="allocate", dispatched=False),
        RateLimitError,
    )

    # CliColabProvider.allocate() passes dispatched=True when process aborts without deterministic pre-dispatch error
    provider = CliColabProvider(make_settings())

    async def _fake_list():
        return []

    async def _fake_run_crash(args, *, action, timeout_s=None, on_stdout_line=None):
        return ExecResult(exit_code=1, stdout="", stderr="unrecognized crash mid-flight", duration_ms=50)

    monkeypatch.setattr(provider, "list_runtimes", _fake_list)
    monkeypatch.setattr(provider, "_run", _fake_run_crash)
    with pytest.raises(AllocationOutcomeUnknownError):
        await provider.allocate(name="s1", accelerator="L4")


# ---------------------------------------------------------------------------
# BE-P0-13: Multi-owner proxy resolution without shadowing
# ---------------------------------------------------------------------------


async def test_p0_13_multi_owner_proxy_no_shadowing(
    app_context_factory, mock_auth_plugin_factory
) -> None:
    plugin, plugin_spec = mock_auth_plugin_factory()
    plugin.register_user(
        "alice",
        roles={"user"},
        quota_profile=QuotaProfile(
            compute_enabled=True,
            plan_name="pro",
            daily_cu_cap_uc=20 * MICRO_CU_SCALE,
            period_cu_cap_uc=50 * MICRO_CU_SCALE,
            session_cu_cap_uc=10 * MICRO_CU_SCALE,
            allowed_accelerators=("T4", "L4"),
            max_concurrent_sessions=1,
        ),
    )
    plugin.register_user(
        "bob",
        roles={"user"},
        quota_profile=QuotaProfile(
            compute_enabled=True,
            plan_name="pro",
            daily_cu_cap_uc=20 * MICRO_CU_SCALE,
            period_cu_cap_uc=50 * MICRO_CU_SCALE,
            session_cu_cap_uc=10 * MICRO_CU_SCALE,
            allowed_accelerators=("T4", "L4"),
            max_concurrent_sessions=1,
        ),
    )
    plugin.register_user("charlie", roles={"user"})

    alice_tok, _ = plugin.issue_token("alice")
    bob_tok, _ = plugin.issue_token("bob")
    charlie_tok, _ = plugin.issue_token("charlie")

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
            "COLAB_MAX_CONCURRENT_SESSIONS": "2",
        }
    ) as ctx:
        for owner in ("alice", "bob"):
            await ctx.state.repos.user_quotas.upsert_with_occ(
                owner, plugin.users[owner].quota_profile, require_revision=False
            )

        ra = await ctx.client.post(
            "/api/v1/gpu/start",
            headers={"X-Mock-Session": alice_tok},
            json={"accelerator": "L4", "session_name": "alice-gpu", "confirmed": True},
        )
        rb = await ctx.client.post(
            "/api/v1/gpu/start",
            headers={"X-Mock-Session": bob_tok},
            json={"accelerator": "T4", "session_name": "bob-gpu", "confirmed": True},
        )
        assert ra.status_code == 202 and rb.status_code == 202
        alice_sid = ra.json()["session"]["id"]
        bob_sid = rb.json()["session"]["id"]

        # Record which upstream port each request hits using mock transport
        seen_ports: dict[str, int] = {}

        def _handler(req: httpx.Request) -> httpx.Response:
            seen_ports[req.headers.get("x-test-caller", "unknown")] = int(req.url.port or 0)
            return httpx.Response(200, text="ok")

        ctx.app.state.proxy_transport = httpx.MockTransport(_handler)

        # Bob started AFTER Alice, so Bob is _primary_session_id, yet Alice MUST resolve Alice's own port (no shadowing!)
        pa = await ctx.client.get(
            "/llama/health",
            headers={"X-Mock-Session": alice_tok, "X-Test-Caller": "alice"},
        )
        pb = await ctx.client.get(
            "/llama/health",
            headers={"X-Mock-Session": bob_tok, "X-Test-Caller": "bob"},
        )
        assert pa.status_code == 200 and pb.status_code == 200
        alice_expected_port = ctx.state.tunnels.get_binding(alice_sid).tool_ports["llama"]
        bob_expected_port = ctx.state.tunnels.get_binding(bob_sid).tool_ports["llama"]
        assert alice_expected_port != bob_expected_port
        assert seen_ports["alice"] == alice_expected_port
        assert seen_ports["bob"] == bob_expected_port

        # Charlie (no tunnel) gets 403; Alice requesting Bob's explicit session_id gets 403
        pc = await ctx.client.get("/llama/health", headers={"X-Mock-Session": charlie_tok})
        assert pc.status_code == 403
        p_cross = await ctx.client.get(
            f"/llama/health?session_id={bob_sid}",
            headers={"X-Mock-Session": alice_tok},
        )
        assert p_cross.status_code == 403


# ---------------------------------------------------------------------------
# BE-P0-14 & BE-P1-11: Juicer / Diffusion / Recipes math & workflow parity
# ---------------------------------------------------------------------------


def test_p0_14_and_p1_11_juicer_diffusion_and_recipe_compile_parity() -> None:
    # 1. All frontend model presets resolve accurately (including Llama-3.3-70B & Qwen2.5-3B/14B/32B)
    comp70 = compile_experiment_spec(
        ExperimentSpec(
            model_id="meta-llama/Llama-3.3-70B-Instruct",
            task_type="lora_finetune",
            quant="nf4",
            lora_rank=16,
            lora_alpha=32.0,
        ),
        target="all",
    )
    assert comp70.vram_estimate.total_gib > 35.0
    assert comp70.recommended_accelerator in {"G4", "H100"}
    assert "target_modules=" in comp70.marimo_query

    # 2. FLUX 1024x1024 -> 26.0 GiB (L4 insufficient, T4 BF16 unsupported, A100 fits)
    assert compute_diffusion_vram_gib("flux", 1024, 1024, 1, 3.5) == 26.0
    comp_flux = compile_experiment_spec(
        ExperimentSpec(
            model_id="black-forest-labs/FLUX.1-dev",
            task_type="diffusion_image",
            diffusion_family="flux",
            diffusion_steps=20,
            diffusion_cfg=3.5,
            diffusion_width=1024,
            diffusion_height=1024,
        ),
        target="all",
    )
    assert comp_flux.vram_estimate.total_gib == pytest.approx(26.0, abs=0.05)
    flux_compat = {g.id: g.status for g in comp_flux.vram_estimate.gpu_compat}
    assert flux_compat["T4"] == "unsupported"
    assert flux_compat["L4"] == "insufficient"
    assert flux_compat["A100"] == "fits"
    assert comp_flux.recommended_accelerator == "A100"
    assert comp_flux.comfy_preset is not None
    assert comp_flux.comfy_preset["latent_channels"] == 16
    assert isinstance(comp_flux.comfy_preset["workflow"], dict)
    assert "5" in comp_flux.comfy_preset["workflow"]
    assert comp_flux.comfy_preset["workflow"]["5"]["class_type"] == "KSampler"
    assert "workflow" in comp_flux.job_payload

    # SDXL latent_channels == 4
    comp_sdxl = compile_experiment_spec(
        ExperimentSpec(
            model_id="stabilityai/stable-diffusion-xl-base-1.0",
            task_type="diffusion_image",
            diffusion_family="sdxl",
            diffusion_steps=25,
            diffusion_cfg=7.0,
        ),
        target="all",
    )
    assert comp_sdxl.comfy_preset is not None
    assert comp_sdxl.comfy_preset["latent_channels"] == 4
    assert comp_sdxl.vram_estimate.total_gib == pytest.approx(11.8, abs=0.05)

    # Non-admin missing quota_profile fails closed in compile_experiment_spec
    comp_denied = compile_experiment_spec(
        ExperimentSpec(model_id="Qwen/Qwen2.5-7B-Instruct", task_type="lora_finetune", quant="nf4"),
        quota_profile=None,
        is_admin=False,
    )
    assert comp_denied.quote.quota_ok is False
    assert comp_denied.quote.blocking_code == "compute_disabled"


# ---------------------------------------------------------------------------
# BE-P0-15: CLI BF16 no stale quant, fractional alpha, full_finetune, KSampler patch
# ---------------------------------------------------------------------------


def test_p0_15_cli_overrides_fractional_alpha_full_ft_and_comfy_patch() -> None:
    # 1. Fractional lora_alpha preserved + BF16 has NO quantization_bit
    ov_bf16 = build_lora_training_overrides(
        {"lora_rank": 16, "lora_alpha": 16.5, "quant": "bf16"},
        output_dir="/tmp/out",
        model="Qwen/Qwen2.5-7B-Instruct",
    )
    assert ov_bf16["lora_alpha"] == 16.5
    assert ov_bf16["bf16"] is True
    assert ov_bf16["fp16"] is False
    assert "quantization_bit" not in ov_bf16

    # 2. full_finetune emits finetuning_type='full' without LoRA keys or flags
    ov_full = build_lora_training_overrides(
        {"task_type": "full_finetune", "quant": "bf16", "seq_len": 2048},
        output_dir="/tmp/out_full",
        model="Qwen/Qwen2.5-7B-Instruct",
    )
    assert ov_full["finetuning_type"] == "full"
    assert "lora_rank" not in ov_full
    assert "lora_alpha" not in ov_full
    assert "quantization_bit" not in ov_full

    cli_args_full = build_lora_cli_args("llamafactory-cli", ov_full)
    assert "--finetuning_type" in cli_args_full
    assert cli_args_full[cli_args_full.index("--finetuning_type") + 1] == "full"
    assert "--lora_rank" not in cli_args_full

    # 3. ComfyUI workflow KSampler & Latent node patching
    base_wf = {
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {"steps": 10, "cfg": 7.0, "seed": 1}},
    }
    patched = patch_comfy_workflow(
        base_wf,
        {"steps": 36, "cfg": 5.5, "seed": 999, "width": 1024, "height": 768, "batch_size": 2},
    )
    assert patched["5"]["inputs"]["steps"] == 36
    assert patched["5"]["inputs"]["cfg"] == 5.5
    assert patched["5"]["inputs"]["seed"] == 999
    assert patched["4"]["inputs"]["width"] == 1024
    assert patched["4"]["inputs"]["height"] == 768
    assert patched["4"]["inputs"]["batch_size"] == 2
    # Original workflow not mutated
    assert base_wf["5"]["inputs"]["steps"] == 10


# ---------------------------------------------------------------------------
# BE-P0-16: "workbench" backup/restore + "core" alias + ControllerLock + _recovery_epoch + persisted JTI
# ---------------------------------------------------------------------------


async def test_p0_16_backup_workbench_alias_lock_and_token_recovery_epoch(
    app_context_factory, tmp_path: Path, monkeypatch
) -> None:
    db_file = tmp_path / "wb.db"
    backup_dir = tmp_path / "backups"

    # 1. Start app in token mode, log in to obtain cookie, revoke another cookie, verify persistence + recovery_epoch
    async with app_context_factory(
        db_path=db_file,
        env_overrides={"COLAB_AUTH_MODE": "token", "COLAB_AUTH_TOKEN": "tok-stage5-secret"},
    ) as ctx:
        login1 = await ctx.client.post("/api/v1/auth/login", json={"token": "tok-stage5-secret"})
        assert login1.status_code == 200
        cookie1 = login1.cookies.get(SESSION_COOKIE_NAME)
        assert cookie1

        # Logout cookie1 -> HttpOnly on clear cookie + persisted revoked JTI (with Origin per BE-01 CSRF)
        logout1 = await ctx.client.post(
            "/api/v1/auth/logout",
            headers={
                "Origin": "http://127.0.0.1:18990",
                "Cookie": f"{SESSION_COOKIE_NAME}={cookie1}",
            },
        )
        assert logout1.status_code == 200
        set_cookie_hdr = logout1.headers.get("set-cookie", "")
        assert "httponly" in set_cookie_hdr.lower()

        # Login fresh cookie2
        login2 = await ctx.client.post("/api/v1/auth/login", json={"token": "tok-stage5-secret"})
        assert login2.status_code == 200
        cookie2 = login2.cookies.get(SESSION_COOKIE_NAME)
        assert cookie2

        # Run L1 backup via canonical "workbench" participant
        manifest = await ctx.state.backup_coordinator.run_l1_backup(backup_dir)
        assert manifest.artifacts[0].participant_name == "workbench"
        manifest_path = backup_dir / f"L1_{manifest.snapshot_epoch}" / "manifest.json"

        # While server holds ControllerLock, external CLI ops restore MUST refuse (cross-process lock check)!
        backend_dir = str(Path(__file__).resolve().parents[1] / "backend")
        cli_env = {
            **os.environ,
            "PYTHONPATH": backend_dir,
            "COLAB_DATA_DIR": str(ctx.state.config.data_dir),
            "COLAB_MOCK_MODE": "1",
            "COLAB_AUTH_MODE": "none",
        }
        res_locked = subprocess.run(
            [sys.executable, "-m", "colab_easy2use.cli", "ops", "restore", str(manifest_path), "--db", str(db_file)],
            env=cli_env,
            capture_output=True,
            text=True,
        )
        assert res_locked.returncode == 1
        assert "live controller holds lock" in res_locked.stderr.lower()

    # 2. Restart with fresh app instance -> cookie1 MUST STILL be revoked (persisted JTI)!
    async with app_context_factory(
        db_path=db_file,
        env_overrides={"COLAB_AUTH_MODE": "token", "COLAB_AUTH_TOKEN": "tok-stage5-secret"},
    ) as ctx2:
        r_revoked = await ctx2.client.get(
            "/api/v1/auth/me", headers={"Cookie": f"{SESSION_COOKIE_NAME}={cookie1}"}
        )
        assert r_revoked.status_code == 401
        r_valid = await ctx2.client.get(
            "/api/v1/auth/me", headers={"Cookie": f"{SESSION_COOKIE_NAME}={cookie2}"}
        )
        assert r_valid.status_code == 200

    # 3. Restore via CLI (lock released) -> rotates _recovery_epoch!
    res_restore = subprocess.run(
        [sys.executable, "-m", "colab_easy2use.cli", "ops", "restore", str(manifest_path), "--db", str(db_file)],
        env=cli_env,
        capture_output=True,
        text=True,
    )
    assert res_restore.returncode == 0, res_restore.stderr

    # 4. Restart again -> pre-restore cookie2 MUST be rejected due to rotated _recovery_epoch!
    async with app_context_factory(
        db_path=db_file,
        env_overrides={"COLAB_AUTH_MODE": "token", "COLAB_AUTH_TOKEN": "tok-stage5-secret"},
    ) as ctx3:
        r_old_epoch = await ctx3.client.get(
            "/api/v1/auth/me", headers={"Cookie": f"{SESSION_COOKIE_NAME}={cookie2}"}
        )
        assert r_old_epoch.status_code == 401

        # Fresh login after restore succeeds with the new _recovery_epoch
        login3 = await ctx3.client.post("/api/v1/auth/login", json={"token": "tok-stage5-secret"})
        assert login3.status_code == 200
        cookie3 = login3.cookies.get(SESSION_COOKIE_NAME)
        r_new_epoch = await ctx3.client.get(
            "/api/v1/auth/me", headers={"Cookie": f"{SESSION_COOKIE_NAME}={cookie3}"}
        )
        assert r_new_epoch.status_code == 200

    # 5. Legacy "core" participant_name alias accepted on restore by "workbench" participant
    legacy_dir = tmp_path / "legacy_core_backup"
    legacy_dir.mkdir()
    src_art = manifest.artifacts[0]
    copied_art = legacy_dir / src_art.artifact_path.name
    copied_art.write_bytes(src_art.artifact_path.read_bytes())
    legacy_manifest = legacy_dir / "manifest.json"
    m_dict = manifest.to_dict()
    m_dict["artifacts"][0]["participant_name"] = "core"
    # Portable relative/moved path test too!
    m_dict["artifacts"][0]["artifact_path"] = f"/nonexistent/moved/{copied_art.name}"
    legacy_manifest.write_text(json.dumps(m_dict), encoding="utf-8")

    target_db = tmp_path / "restored_from_core_alias.db"
    coord = LocalBackupCoordinator(
        participants=(SQLiteBackupParticipant(db_path=target_db, participant_name="workbench"),),
        enforce_disk_space=False,
    )
    assert await coord.verify_manifest(legacy_manifest) is True
    await coord.restore_manifest(legacy_manifest, rotate_recovery_epoch=True)
    assert target_db.is_file()


# ---------------------------------------------------------------------------
# Key P1/P2 Regressions: Health, CSRF Exempt, OCC, UsageCache, CircuitBreaker, Migration
# ---------------------------------------------------------------------------


async def test_p1_06_health_probes_redacted_and_protection_hardened(
    app_context_factory, mock_auth_plugin_factory
) -> None:
    plugin, plugin_spec = mock_auth_plugin_factory()
    admin_tok, _ = plugin.issue_token("usr_admin_0001")
    member_tok, _ = plugin.issue_token("usr_member_0003")

    async with app_context_factory(
        env_overrides={"COLAB_AUTH_MODE": "plugin", "COLAB_AUTH_PLUGIN": plugin_spec}
    ) as ctx:
        # /health/live & /health/ready remain public redacted 200 (BE-01 omits version from anonymous /health/live)
        live = await ctx.client.get("/health/live")
        assert live.status_code == 200 and live.json().get("ok") is True

        pub_ready = await ctx.client.get("/health/ready")
        assert pub_ready.status_code == 200
        assert set(pub_ready.json().keys()) == {"ok", "status"}

        # /api/v1/health/ready authenticated + redacted for non-admin
        mem_ready = await ctx.client.get(
            "/api/v1/health/ready", headers={"X-Mock-Session": member_tok}
        )
        assert mem_ready.status_code == 200
        assert set(mem_ready.json().keys()) == {"ok", "status"}

        # /health/protection rejects non-admin even on loopback AND rejects forwarded headers
        prot_mem = await ctx.client.get(
            "/health/protection", headers={"X-Mock-Session": member_tok}
        )
        assert prot_mem.status_code == 403

        prot_adm = await ctx.client.get(
            "/health/protection", headers={"X-Mock-Session": admin_tok}
        )
        assert prot_adm.status_code == 200
        p_body = prot_adm.json()
        assert p_body["controller_epoch"] is not None
        assert p_body["write_lock_wait_p95_ms"] is not None


async def test_p1_12_csrf_exempt_paths_and_p2_03_referer_check(
    app_context_factory, mock_auth_plugin_factory
) -> None:
    plugin, plugin_spec = mock_auth_plugin_factory()
    plugin.public_paths = ("/auth/mock-login", "/auth/mock-health", "/auth/backchannel")
    plugin.csrf_exempt_paths = ("/auth/backchannel",)

    orig_mount = plugin.mount_routes

    def _mount_with_backchannel(app):
        orig_mount(app)

        @app.post("/auth/backchannel")
        async def _bc():
            return {"ok": True}

    plugin.mount_routes = _mount_with_backchannel  # type: ignore[method-assign]
    member_tok, _ = plugin.issue_token("usr_member_0003")

    async with app_context_factory(
        env_overrides={"COLAB_AUTH_MODE": "plugin", "COLAB_AUTH_PLUGIN": plugin_spec}
    ) as ctx:
        # Cross-origin POST to csrf_exempt_paths succeeds
        ok_bc = await ctx.client.post(
            "/auth/backchannel",
            headers={"Origin": "https://idp.example.org"},
        )
        assert ok_bc.status_code == 200

        # Cross-origin Referer fallback (no Origin / no Sec-Fetch-Site) rejected with 403
        bad_ref = await ctx.client.post(
            "/api/v1/datasets/starter",
            headers={
                "X-Mock-Session": member_tok,
                "Referer": "https://evil.example.org/csrf.html",
            },
        )
        assert bad_ref.status_code == 403
        assert bad_ref.json()["error"]["code"] == "csrf_origin_rejected"


async def test_p1_02_occ_required_and_frozen_quota_epoch() -> None:
    frozen = build_frozen_quota_profile(None)
    assert frozen.compute_enabled is False
    assert frozen.access_epoch == 2
    assert frozen.source_revision == 2


async def test_p1_05_usage_cache_timeout_and_p2_01_half_open_single_probe() -> None:
    async def _hanging_fetch() -> UsageInfo:
        await asyncio.sleep(5.0)
        return UsageInfo(balance=100.0, rate_per_hour=0.0)

    uc = UsageCache(_hanging_fetch, fetch_timeout_s=0.05)
    with pytest.raises(asyncio.TimeoutError):
        await uc.get(force=True)
    assert uc._inflight is None
    assert uc.is_stale is True

    # CapacityCircuitBreaker allows strictly ONE probe in HALF_OPEN
    now_t = [100.0]
    cb = CapacityCircuitBreaker(threshold=2, window_s=30.0, cooldown_s=10.0, clock=lambda: now_t[0])
    cb.record_503()
    cb.record_503()
    assert cb.state == "OPEN"
    assert cb.allow_request() is False
    now_t[0] += 11.0
    assert cb.state == "HALF_OPEN"
    assert cb.allow_request() is True
    assert cb.allow_request() is False  # Second concurrent caller blocked while probe in-flight!
    cb.record_success()
    assert cb.state == "CLOSED"
    assert cb.allow_request() is True


async def test_p1_10_v1_migration_backfills_and_principal_aliases(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        PRAGMA user_version = 1;
        CREATE TABLE sessions_ledger (
            id TEXT PRIMARY KEY,
            provider_id TEXT,
            provider_scope TEXT DEFAULT 'mock',
            owner TEXT DEFAULT 'legacy_alice',
            name TEXT NOT NULL,
            accelerator TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            cu_used REAL DEFAULT 0.0,
            rate_per_hour REAL DEFAULT 1.6
        );
        CREATE TABLE datasets (
            id TEXT PRIMARY KEY,
            owner TEXT DEFAULT 'legacy_alice',
            name TEXT NOT NULL,
            format TEXT NOT NULL,
            row_count INTEGER DEFAULT 1,
            size_bytes INTEGER DEFAULT 32,
            sha256 TEXT NOT NULL,
            content_text TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        );
        CREATE TABLE batch_jobs (
            id TEXT PRIMARY KEY,
            owner TEXT DEFAULT 'legacy_alice',
            provider_scope TEXT DEFAULT 'mock',
            session_id TEXT,
            dataset_id TEXT,
            name TEXT NOT NULL,
            job_type TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at INTEGER NOT NULL
        );
        CREATE TABLE cu_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            provider_scope TEXT DEFAULT 'mock',
            sampled_at INTEGER NOT NULL,
            balance REAL NOT NULL,
            rate_per_hour REAL DEFAULT 0.0,
            delta REAL DEFAULT 0.0,
            source TEXT DEFAULT 'mock'
        );
        CREATE TABLE settings (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL,
            revision INTEGER DEFAULT 1,
            updated_at INTEGER NOT NULL
        );
        CREATE TABLE event_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at INTEGER NOT NULL,
            level TEXT NOT NULL,
            type TEXT NOT NULL,
            message TEXT NOT NULL
        );
        INSERT INTO sessions_ledger (id, provider_id, owner, name, accelerator, status, created_at, rate_per_hour)
        VALUES ('s_hist_stopped', 'm-s-old', 'legacy_alice', 'old', 'L4', 'STOPPED', 1000, 1.6),
               ('s_hist_running', 'm-s-run', 'legacy_alice', 'run', 'L4', 'RUNNING', 2000, 1.6);
        INSERT INTO datasets (id, owner, name, format, sha256, content_text, created_at, updated_at)
        VALUES ('ds_1', 'legacy_alice', 'd.jsonl', 'alpaca', 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', '{"instruction":"x","output":"y"}\n', 1000, 1000);
        INSERT INTO batch_jobs (id, owner, dataset_id, name, job_type, status, created_at)
        VALUES ('job_1', 'legacy_alice', 'ds_1', 'j1', 'lora_finetune', 'QUEUED', 1500);
        """
    )
    conn.commit()
    conn.close()

    db = Database(db_path, default_provider_scope="mock")
    await db.connect()
    try:
        r_stopped = await db.fetchone("SELECT allocation_phase, stop_buffer_uc FROM sessions_ledger WHERE id = 's_hist_stopped'")
        assert r_stopped is not None
        assert r_stopped["allocation_phase"] == "VERIFIED_ABSENT"
        assert r_stopped["stop_buffer_uc"] == 0

        r_running = await db.fetchone("SELECT allocation_phase, stop_buffer_uc FROM sessions_ledger WHERE id = 's_hist_running'")
        assert r_running is not None
        assert r_running["allocation_phase"] == "IDENTIFIED"
        assert r_running["stop_buffer_uc"] == 40_000  # 1.60 CU/hr * 90s / 3600 * 1e6

        r_job = await db.fetchone("SELECT dataset_snapshot_sha256 FROM batch_jobs WHERE id = 'job_1'")
        assert r_job is not None
        assert r_job["dataset_snapshot_sha256"] == "a" * 64

        # Seed user_quotas + accelerators for legacy_alice and test apply_principal_aliases
        ts = now_ms()
        await db.execute_write(
            """
            INSERT INTO user_quotas (owner, compute_enabled, plan_name, updated_at_ms)
            VALUES ('legacy_alice', 1, 'starter', ?)
            """,
            (ts,),
        )
        await db.execute_write(
            "INSERT INTO user_quota_accelerators (owner, accelerator) VALUES ('legacy_alice', 'L4')"
        )
        await db.apply_principal_aliases({"legacy_alice": "usr_opaque_99"})
        migrated_q = await db.fetchone("SELECT owner FROM user_quotas WHERE owner = 'usr_opaque_99'")
        assert migrated_q is not None
        migrated_acc = await db.fetchone(
            "SELECT accelerator FROM user_quota_accelerators WHERE owner = 'usr_opaque_99'"
        )
        assert migrated_acc is not None and migrated_acc["accelerator"] == "L4"
    finally:
        await db.close()



# ---------------------------------------------------------------------------
# Stage 5 Micro-Round (`r5-be`): Fix-to-Zero Regression Suite
# Covers: BE-P1-01 (P1-REM-01), BE-P1-02, BE-P1-03, BE-P1-04 (P1-REM-02),
#         BE-P1-05, BE-P1-06, BE-P1-07, BE-P1-08 & BE-P0-15(f) (P1-REM-03),
#         BE-P1-11.
# ---------------------------------------------------------------------------


async def test_r5_be_p1_01_unlimited_admin_headroom_deducts_fleet_reserved_and_integer_microcu(
    app_context_factory,
) -> None:
    """BE-P1-01 / P1-REM-01: Unlimited admin H(u) == balance - fleet_reserved; microCU affordability has zero float drift."""
    from colab_easy2use.api.quotas import build_personal_quota_summary
    from colab_easy2use.auth.base import Principal, cu_to_micro_cu
    from colab_easy2use.services.allocation_policy import compute_stop_buffer_uc
    from colab_easy2use.services.budget import BudgetExceededError

    async with app_context_factory() as ctx:
        # Mock provider starts with 1000.00 CU balance. Create another member's active session
        # AND a VERIFIED_ABSENT session that must be excluded from fleet reservations.
        await ctx.state.repos.sessions.create(
            {
                "owner": "usr_member_a",
                "billing_owner": "usr_member_a",
                "provider_scope": ctx.state.config.provider_scope,
                "name": "member-l4",
                "accelerator": "L4",
                "status": "RUNNING",
                "allocation_phase": "IDENTIFIED",
                "cu_cap": 10.0,
                "cu_used": 2.0,
                "stop_buffer_uc": 40_000,  # 0.04 CU
                "rate_per_hour": 1.60,
                "created_at": now_ms(),
            }
        )
        await ctx.state.repos.sessions.create(
            {
                "owner": "usr_member_b",
                "billing_owner": "usr_member_b",
                "provider_scope": ctx.state.config.provider_scope,
                "name": "absent-l4",
                "accelerator": "L4",
                "status": "CLEANUP_PENDING",
                "allocation_phase": "VERIFIED_ABSENT",
                "cu_cap": 20.0,
                "cu_used": 0.0,
                "stop_buffer_uc": 40_000,
                "rate_per_hour": 1.60,
                "created_at": now_ms(),
            }
        )

        # Fleet reserved = (10.0 + 0.04 - 2.0) = 8.04 CU (VERIFIED_ABSENT row excluded!)
        admin_principal = Principal(id="usr_admin_1", roles=frozenset({"admin"}), auth_mode="plugin")
        summary = await build_personal_quota_summary(ctx.state, "usr_admin_1", principal=admin_principal)
        assert summary["available_to_commit_cu"] == pytest.approx(1000.0 - 8.04, abs=1e-6)
        assert summary["binding_window"] == "account_balance"
        assert "windows" in summary and "daily" in summary["windows"]

        # Local admin endpoint /api/v1/quotas/me also returns balance - fleet_reserved (NOT 0.00 CU!)
        me_resp = await ctx.client.get("/api/v1/quotas/me")
        assert me_resp.status_code == 200
        assert me_resp.json()["available_to_commit_cu"] == pytest.approx(1000.0 - 8.04, abs=1e-6)

        # Non-admin member NEVER sees global balance
        member_principal = Principal(id="usr_member_a", roles=frozenset({"member"}), auth_mode="plugin")
        member_summary = await build_personal_quota_summary(
            ctx.state, "usr_member_a", principal=member_principal
        )
        assert member_summary["available_to_commit_cu"] == 0.0
        assert member_summary["binding_window"] != "account_balance"

        # Exact integer microCU check in check_accelerator_affordability (odd stop_buffer_seconds=10 -> 3056 uC on T4)
        buf_uc = compute_stop_buffer_uc(1.10, buffer_seconds=10)
        assert buf_uc == 3056
        exact_needed_cu = (cu_to_micro_cu(0.50) + buf_uc) / 1_000_000  # 0.503056 CU
        # With 8.04 CU fleet reserved, balance = 8.04 + 0.503056 passes exact microCU check
        ok_res = await ctx.state.budget.check_accelerator_affordability(
            accelerator="T4",
            balance=8.04 + exact_needed_cu,
            requested_cu_cap=0.50,
            stop_buffer_seconds=10,
        )
        assert ok_res["effective_cu_cap"] == pytest.approx(0.50, abs=1e-6)
        # 1 microCU less MUST raise BudgetExceededError (no float round(..., 4) forgiveness!)
        with pytest.raises(BudgetExceededError):
            await ctx.state.budget.check_accelerator_affordability(
                accelerator="T4",
                balance=8.04 + ((cu_to_micro_cu(0.50) + buf_uc - 1) / 1_000_000),
                requested_cu_cap=0.50,
                stop_buffer_seconds=10,
            )


async def test_r5_be_p1_04_midflight_revocation_aborts_starting_to_running_and_preserves_sse_when_requested(
    app_context_factory,
) -> None:
    """BE-P1-04 / P1-REM-02: Mid-flight revocation aborts STARTING->RUNNING; close_connections=False preserves SSE."""
    from colab_easy2use.auth.authz import ActiveConnectionRegistry
    from colab_easy2use.auth.base import AuthForbiddenError, QuotaProfile

    async with app_context_factory() as ctx:
        # Seed active member quota for usr_race_m1
        owner = "usr_race_m1"
        await ctx.state.repos.user_quotas.upsert_with_occ(
            owner,
            QuotaProfile(
                compute_enabled=True,
                plan_name="member",
                daily_cu_cap_uc=20_000_000,
                period_cu_cap_uc=100_000_000,
                session_cu_cap_uc=10_000_000,
                allowed_accelerators=("T4", "L4"),
                max_concurrent_sessions=1,
                access_epoch=1,
                source_revision=1,
            ),
            expected_revision=0,
            require_revision=True,
        )

        alloc_entered = asyncio.Event()
        alloc_release = asyncio.Event()
        orig_allocate = ctx.provider.allocate

        async def _slow_allocate(*args: Any, **kwargs: Any) -> Any:
            alloc_entered.set()
            await alloc_release.wait()
            return await orig_allocate(*args, **kwargs)

        ctx.provider.allocate = _slow_allocate  # type: ignore[method-assign]

        start_task = asyncio.create_task(
            ctx.state.sessions.start_session(
                accelerator="T4",
                session_name="race-gpu",
                confirmed=True,
                owner=owner,
                is_admin=False,
            )
        )
        await asyncio.wait_for(alloc_entered.wait(), timeout=2.0)

        # Mid-flight: admin freezes member (compute_enabled=0, access_epoch bumped to 2)
        await ctx.state.repos.user_quotas.freeze_owner_policy(
            owner,
            actor="admin",
            reason="midflight_freeze",
            terminate_compute=False,
            provider_scope=ctx.state.config.provider_scope,
        )
        alloc_release.set()

        with pytest.raises(AuthForbiddenError) as exc_info:
            await asyncio.wait_for(start_task, timeout=3.0)
        assert exc_info.value.code == "compute_revoked_during_start"

        # Late allocation MUST be terminated and verified absent (0 active runtimes on provider!)
        assert ctx.provider.active_runtime_count == 0
        recent = await ctx.state.repos.sessions.list_recent(owner=owner)
        assert recent and recent[0]["status"] == "STOPPED"
        assert recent[0]["allocation_phase"] == "VERIFIED_ABSENT"
        assert recent[0]["stop_reason"] == "compute_revoked_during_start"

        # Restore original allocate & verify close_connections=False / pause_compute_only=True preserves SSE
        ctx.provider.allocate = orig_allocate  # type: ignore[method-assign]
        owner2 = "usr_sse_m2"
        await ctx.state.repos.user_quotas.upsert_with_occ(
            owner2,
            QuotaProfile(
                compute_enabled=True,
                plan_name="member",
                daily_cu_cap_uc=20_000_000,
                period_cu_cap_uc=100_000_000,
                session_cu_cap_uc=10_000_000,
                allowed_accelerators=("T4",),
                max_concurrent_sessions=1,
                access_epoch=1,
                source_revision=1,
            ),
            expected_revision=0,
            require_revision=True,
        )
        await ctx.state.sessions.start_session(
            accelerator="T4", session_name="sse-gpu", confirmed=True, owner=owner2, is_admin=False
        )
        assert ctx.provider.active_runtime_count == 1

        # Register a dummy SSE connection for owner2
        sse_closed = False

        async def _close_cb(code: int, reason: str) -> None:
            nonlocal sse_closed
            sse_closed = True

        registry: ActiveConnectionRegistry = ctx.state.connections
        handle = registry.register_sse(owner2, _close_cb)
        try:
            resp = await ctx.client.post(
                f"/api/v1/admin/owners/{owner2}/terminate?wait=true",
                json={
                    "reason": "pause_compute_only_test",
                    "freeze_compute": True,
                    "pause_compute_only": True,
                },
            )
            assert resp.status_code == 202
            body = resp.json()
            assert body["all_confirmed_stopped"] is True
            assert ctx.provider.active_runtime_count == 0
            assert sse_closed is False, "pause_compute_only=True MUST preserve 0-CU SSE stream!"

            # Positive control: explicit close_connections=True DOES close owner's SSE stream
            await ctx.state.sessions.terminate_sessions_for_owner(
                owner2, reason="full_kick_test", close_connections=True
            )
            assert sse_closed is True
        finally:
            registry.unregister(handle)


async def test_r5_be_p1_06_watchdog_decoupled_cleanup_and_telemetry_ema_enter_hold(
    app_context_factory,
) -> None:
    """BE-P1-06: evaluate_once(include_cleanup=False) skips cleanup retry; GpuEmaState enforces 15s enter hold."""
    from colab_easy2use.services.telemetry import GPU_EMA_ENTER_HOLD_MS, GpuEmaState

    # 1. GpuEmaState strictly respects 15s enter hold for non-burst util (5% <= util < 25%)
    ema = GpuEmaState()
    t0 = 1_000_000
    _v0, busy0 = ema.update(10.0, t0, enter_pct=5.0)
    assert busy0 is False, "Single tick at 10% (<25% burst) MUST NOT bypass 15s enter hold!"
    _v1, busy1 = ema.update(10.0, t0 + 10_000, enter_pct=5.0)
    assert busy1 is False, "10s < 15s enter hold MUST remain not busy"
    _v2, busy2 = ema.update(10.0, t0 + GPU_EMA_ENTER_HOLD_MS, enter_pct=5.0)
    assert busy2 is True, "Holding >= 15s MUST transition is_busy=True"

    # Burst >= 25% still enters immediately
    ema_burst = GpuEmaState()
    _vb, busy_b = ema_burst.update(30.0, t0, enter_pct=5.0)
    assert busy_b is True

    # Starting from idle ema=0.0, sustained raw 5.5% samples MUST NOT latch is_busy while ema < enter_pct
    ema_idle = GpuEmaState()
    _vi0, busy_i0 = ema_idle.update(0.0, t0, enter_pct=5.0)
    assert busy_i0 is False
    for step in (5_000, 10_000, 15_000):
        vi, busy_i = ema_idle.update(5.5, t0 + step, enter_pct=5.0)
        assert vi < 5.0
        assert busy_i is False, f"EMA {vi}% < 5.0% MUST NOT latch is_busy=True at +{step}ms"

    # 2. Watchdog evaluate_once(include_cleanup=False) does NOT retry CLEANUP_PENDING synchronously
    async with app_context_factory() as ctx:
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "T4", "session_name": "wd-decouple", "confirmed": True},
        )
        sid = start_resp.json()["session"]["id"]
        ctx.provider.fault_mode = "terminate_fail"
        await ctx.state.sessions.stop_session(session_id=sid, reason="test_fail")
        row = await ctx.state.repos.sessions.get(sid)
        assert row is not None and row["status"] == "CLEANUP_PENDING"

        ctx.provider.reset_faults()
        # Dedicated loop mode (include_cleanup=False) skips cleanup retries inside evaluate_once
        wd_res = await ctx.state.watchdog.evaluate_once(now=now_ms() + 10_000, include_cleanup=False)
        assert sid not in wd_res["stopped_sessions"]
        row_still_pending = await ctx.state.repos.sessions.get(sid)
        assert row_still_pending is not None and row_still_pending["status"] == "CLEANUP_PENDING"

        # Dedicated reconcile_cleanup_once() finishes cleanup
        recovered = await ctx.state.watchdog.reconcile_cleanup_once(now=now_ms() + 15_000)
        assert sid in recovered
        row_done = await ctx.state.repos.sessions.get(sid)
        assert row_done is not None and row_done["status"] == "STOPPED"


async def test_r5_be_p1_08_and_p0_15f_dataset_sha_idempotency_snapshot_and_no_hol_blocking(
    app_context_factory,
) -> None:
    """BE-P1-08 & BE-P0-15(f) / P1-REM-03: sha256 without dataset_id -> ConfigError; idempotent retry survives dataset edit; no cross-owner HoL."""
    from colab_easy2use.auth.base import QuotaProfile
    from colab_easy2use.providers.base import ConfigError, ProviderError

    async with app_context_factory() as ctx:
        # 1. expected_dataset_sha256 with dataset_id=None -> ConfigError (HTTP 400 via API)
        with pytest.raises(ConfigError, match="expected_dataset_sha256 requires dataset_id"):
            await ctx.state.scheduler.create_job(
                name="orphan-sha-job",
                job_type="lora_finetune",
                dataset_id=None,
                expected_dataset_sha256="a" * 64,
            )
        api_err = await ctx.client.post(
            "/api/v1/jobs",
            json={
                "name": "orphan-sha-api",
                "job_type": "lora_finetune",
                "expected_dataset_sha256": "a" * 64,
            },
        )
        assert api_err.status_code == 400

        # 2. Snapshot dataset_format & dataset_name + idempotent retry survives mutable dataset edit!
        ds_resp = await ctx.client.post(
            "/api/v1/datasets",
            json={
                "name": "orig_sft.jsonl",
                "format": "alpaca",
                "content_text": '{"instruction":"hi","input":"","output":"hello"}\n',
            },
        )
        assert ds_resp.status_code == 201
        ds = ds_resp.json()["item"]
        orig_sha = ds["sha256"]

        job1 = await ctx.state.scheduler.create_job(
            name="snap-job",
            job_type="lora_finetune",
            dataset_id=ds["id"],
            expected_dataset_sha256=orig_sha,
            payload={"model": "Qwen/Qwen2.5-7B-Instruct"},
            request_key="rk-snap-01",
            owner="local",
        )
        assert job1["payload"]["dataset_name"] == "orig_sft.jsonl"
        assert job1["payload"]["dataset_format"] == "alpaca"

        # Mutate dataset content, name, and format AFTER enqueue
        upd_resp = await ctx.client.put(
            f"/api/v1/datasets/{ds['id']}",
            json={
                "name": "renamed_sft.jsonl",
                "format": "sharegpt",
                "content_text": '{"conversations":[{"from":"human","value":"q"},{"from":"gpt","value":"a"}]}\n',
                "expected_revision": ds["revision"],
            },
        )
        assert upd_resp.status_code == 200
        new_sha = upd_resp.json()["item"]["sha256"]
        assert new_sha != orig_sha

        # Idempotent retry with SAME request_key + orig_sha MUST succeed (replay job1) despite HEAD change!
        job1_replay = await ctx.state.scheduler.create_job(
            name="snap-job",
            job_type="lora_finetune",
            dataset_id=ds["id"],
            expected_dataset_sha256=orig_sha,
            payload={"model": "Qwen/Qwen2.5-7B-Instruct"},
            request_key="rk-snap-01",
            owner="local",
        )
        assert job1_replay["id"] == job1["id"]

        # Same request_key with DIFFERENT expected_dataset_sha256 MUST fail with 409 idempotency_conflict!
        with pytest.raises(ProviderError) as conflict_exc:
            await ctx.state.scheduler.create_job(
                name="snap-job",
                job_type="lora_finetune",
                dataset_id=ds["id"],
                expected_dataset_sha256=new_sha,
                payload={"model": "Qwen/Qwen2.5-7B-Instruct"},
                request_key="rk-snap-01",
                owner="local",
            )
        assert conflict_exc.value.status_code == 409
        assert conflict_exc.value.code == "idempotency_conflict"

        # Clean up job1 so queue is clean for HoL test
        await ctx.state.repos.batch_jobs.update(job1["id"], {"status": "CANCELLED"})

        # 3. Cross-owner HoL elimination in process_once(): blocked high-prio Owner A does NOT starve Owner B!
        ctx.provider.job_step_delay_s = 0.0
        await ctx.state.repos.settings.patch({"auto_stop_on_drain": False})
        await ctx.state.repos.user_quotas.upsert_with_occ(
            "owner_blocked",
            QuotaProfile(compute_enabled=False, plan_name="frozen", allowed_accelerators=()),
            expected_revision=0,
            require_revision=True,
        )
        await ctx.state.repos.user_quotas.upsert_with_occ(
            "owner_ok",
            QuotaProfile(
                compute_enabled=True,
                plan_name="member",
                daily_cu_cap_uc=20_000_000,
                period_cu_cap_uc=100_000_000,
                session_cu_cap_uc=10_000_000,
                allowed_accelerators=("T4",),
                max_concurrent_sessions=1,
            ),
            expected_revision=0,
            require_revision=True,
        )
        await ctx.state.sessions.start_session(
            accelerator="T4",
            session_name="shared-worker",
            confirmed=True,
            owner="local",
            shared_worker=True,
            allow_scheduler=True,
        )
        job_a = await ctx.state.scheduler.create_job(
            name="blocked-high-prio",
            job_type="custom_python",
            accelerator_pref="T4",
            priority=100,
            payload={"script": "print('a')"},
            owner="owner_blocked",
        )
        job_b = await ctx.state.scheduler.create_job(
            name="eligible-low-prio",
            job_type="custom_python",
            accelerator_pref="T4",
            priority=10,
            payload={"script": "print('b')"},
            owner="owner_ok",
        )

        # Single process_once() tick MUST block job_a AND execute job_b to SUCCEEDED!
        res = await ctx.state.scheduler.process_once(auto_start_gpu=False)
        assert res["ran"] is True
        assert res["job_id"] == job_b["id"]
        a_after = await ctx.state.repos.batch_jobs.get(job_a["id"])
        b_after = await ctx.state.repos.batch_jobs.get(job_b["id"])
        assert a_after is not None and a_after["status"] == "BLOCKED_QUOTA"
        assert b_after is not None and b_after["status"] == "SUCCEEDED"


async def test_r5_be_p1_05_usage_cache_invalidation_gen_and_state_delegation(
    app_context_factory,
) -> None:
    """BE-P1-05: UsageCache._invalidation_gen prevents stale in-flight fetches from clearing _stale or coalescing fresh force gets."""
    from colab_easy2use.providers.base import UsageInfo
    from colab_easy2use.services.usage_cache import UsageCache

    first_started = asyncio.Event()
    first_release = asyncio.Event()
    call_no = 0

    async def _fetcher() -> UsageInfo:
        nonlocal call_no
        call_no += 1
        my_call = call_no
        if my_call == 1:
            first_started.set()
            await first_release.wait()
            return UsageInfo(balance=100.0, rate_per_hour=1.0, active_assignments=1, updated_at=1000)
        return UsageInfo(balance=88.5, rate_per_hour=0.0, active_assignments=0, updated_at=2000)

    cache = UsageCache(_fetcher, clock_ms=lambda: 2000)
    t1 = asyncio.create_task(cache.get(force=True))
    await asyncio.wait_for(first_started.wait(), timeout=2.0)

    # Invalidate while fetch #1 is still in flight -> bumps _invalidation_gen
    gen_before = cache.invalidation_gen
    cache.invalidate()
    assert cache.invalidation_gen == gen_before + 1

    # Concurrent get(force=True) MUST launch fresh fetch #2 instead of coalescing onto stale fetch #1
    u2 = await asyncio.wait_for(cache.get(force=True), timeout=2.0)
    assert u2.balance == 88.5
    assert cache.fetch_count == 2
    assert cache.is_stale is False

    # Now let stale fetch #1 finish -> MUST NOT overwrite newer balance 88.5 or flip _stale=True!
    first_release.set()
    u1 = await asyncio.wait_for(t1, timeout=2.0)
    assert u1.balance == 100.0
    assert cache.last_usage is not None and cache.last_usage.balance == 88.5
    assert cache.is_stale is False

    # Also test Case B: invalidate mid-flight with NO second fetch -> stale stays True after fetch #1 lands
    first_started.clear()
    first_release.clear()
    call_no = 0
    cache2 = UsageCache(_fetcher, clock_ms=lambda: 2000)
    tb = asyncio.create_task(cache2.get(force=True))
    await asyncio.wait_for(first_started.wait(), timeout=2.0)
    cache2.invalidate()
    first_release.set()
    await asyncio.wait_for(tb, timeout=2.0)
    assert cache2.is_stale is True

    # AppState delegates _usage_stale directly to usage_cache
    async with app_context_factory() as ctx:
        assert ctx.state.usage_cache is not None
        assert ctx.state._usage_stale is False
        ctx.state.usage_cache.invalidate()
        assert ctx.state._usage_stale is True


async def test_r5_be_p1_07_shutdown_drains_async_ops_and_stop_reconciles_operations(
    app_context_factory,
) -> None:
    """BE-P1-07: shutdown() drains _async_ops_tasks before closing DB; finalize_verified_stop reconciles open operations."""
    async with app_context_factory() as ctx:
        # 1. Start session, fail terminate via request_stop_async -> op becomes CLEANUP_PENDING;
        # then finalize_verified_stop (via stop_session / watchdog) reconciles op -> VERIFIED_STOPPED!
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "T4", "session_name": "op-rec", "confirmed": True},
        )
        sid = start_resp.json()["session"]["id"]

        ctx.provider.fault_mode = "terminate_fail"
        op = await ctx.state.sessions.request_stop_async(session_id=sid, reason="test_async_stop")
        op_id = op["operation_id"]
        # Wait briefly for bg stop task to hit terminate_fail -> CLEANUP_PENDING
        for _ in range(30):
            cur_op = await ctx.state.repos.operations.get(op_id)
            if cur_op and cur_op["status"] == "CLEANUP_PENDING":
                break
            await asyncio.sleep(0.02)
        cur_op = await ctx.state.repos.operations.get(op_id)
        assert cur_op is not None and cur_op["status"] == "CLEANUP_PENDING"

        # A second request_stop_async while CLEANUP_PENDING MUST NOT downgrade status back to STOPPING
        await ctx.state.sessions.request_stop_async(session_id=sid, reason="second_stop")
        sess_mid = await ctx.state.repos.sessions.get(sid)
        assert sess_mid is not None and sess_mid["status"] == "CLEANUP_PENDING"

        # Clear fault and reconcile via watchdog -> finalize_verified_stop reconciles open operations!
        ctx.provider.reset_faults()
        recovered = await ctx.state.watchdog.reconcile_cleanup_once(now=now_ms() + 10_000)
        assert sid in recovered
        reconciled_op = await ctx.state.repos.operations.get(op_id)
        assert reconciled_op is not None
        assert reconciled_op["status"] == "VERIFIED_STOPPED"
        assert reconciled_op["all_confirmed_stopped"] is True
        assert reconciled_op["billing_may_continue"] is False

        # 2. Register an in-flight async op task that writes to DB after 50ms -> shutdown() drains it before DB close!
        drain_completed = False

        async def _inflight_db_op() -> None:
            nonlocal drain_completed
            await asyncio.sleep(0.05)
            await ctx.state.repos.settings.set_internal("_r5_drain_ok", True)
            drain_completed = True

        t = asyncio.create_task(_inflight_db_op())
        ctx.state.sessions._async_ops_tasks.add(t)
        t.add_done_callback(ctx.state.sessions._async_ops_tasks.discard)
        await ctx.state.shutdown()
        assert drain_completed is True


async def test_r5_be_p1_02_p1_03_p1_11_scheduler_occ_unfreeze_epoch_503_cache_and_vram_gib(
    app_context_factory,
) -> None:
    """BE-P1-02 (scheduler.control OCC & unfreeze access_epoch bump), BE-P1-03 (503 UsageCache), BE-P1-11 (usable_vram_gib & arch)."""
    from colab_easy2use.config import GPU_BY_ID
    from colab_easy2use.providers.base import CapacityError
    from colab_easy2use.services.juicer import check_vram_fit

    # 1. BE-P1-11: usable_vram_gib + arch on AcceleratorSpec and GiB comparisons in check_vram_fit()
    assert GPU_BY_ID["T4"].usable_vram_gib == 15.0
    assert GPU_BY_ID["L4"].usable_vram_gib == 22.5
    assert GPU_BY_ID["T4"].arch == "sm_75"
    assert GPU_BY_ID["L4"].arch == "sm_89"
    assert GPU_BY_ID["G4"].arch == "sm_120"
    assert GPU_BY_ID["T4"].to_dict()["usable_vram_gib"] == 15.0
    assert GPU_BY_ID["T4"].to_dict()["arch"] == "sm_75"

    fit_t4, zh_t4, en_t4 = check_vram_fit(16, 24, "T4")
    assert fit_t4 == "insufficient"
    assert "15 GiB" in zh_t4 and "15 GiB" in en_t4

    fit_l4, zh_l4, en_l4 = check_vram_fit(16, 24, "L4")
    assert fit_l4 == "tight"
    assert "22.5 GiB" in zh_l4 and "22.5 GiB" in en_l4

    async with app_context_factory() as ctx:
        # 2. BE-P1-02a: scheduler.control OCC enforced atomically inside settings.patch()
        s0 = await ctx.state.repos.settings.get_all()
        rev0 = int(s0["revision"])

        bad_ctrl = await ctx.client.post(
            "/api/v1/jobs/control",
            json={"action": "pause", "expected_revision": rev0 + 99},
        )
        assert bad_ctrl.status_code == 409
        assert bad_ctrl.json()["error"]["code"] == "revision_conflict"

        ok_ctrl = await ctx.client.post(
            "/api/v1/jobs/control",
            json={"action": "pause", "expected_revision": rev0},
        )
        assert ok_ctrl.status_code == 200
        assert ok_ctrl.json()["revision"] == rev0 + 1

        # Replaying old rev0 now fails with 409
        replay_ctrl = await ctx.client.post(
            "/api/v1/jobs/control",
            json={"action": "resume", "expected_revision": rev0},
        )
        assert replay_ctrl.status_code == 409

        # 3. BE-P1-02b: explicit unfreeze=True bumps access_epoch
        owner = "usr_unfreeze_test"
        r1 = await ctx.client.patch(
            f"/api/v1/admin/quotas/{owner}",
            json={
                "expected_revision": 0,
                "compute_enabled": True,
                "plan_name": "member",
                "daily_cu_cap": 10.0,
                "allowed_accelerators": ["T4"],
            },
        )
        assert r1.status_code == 200
        rev1 = r1.json()["revision"]
        epoch1 = r1.json()["access_epoch"]

        r2 = await ctx.client.patch(
            f"/api/v1/admin/quotas/{owner}",
            json={"expected_revision": rev1, "compute_enabled": False},
        )
        assert r2.status_code == 200
        rev2 = r2.json()["revision"]
        epoch2 = r2.json()["access_epoch"]
        assert epoch2 == epoch1 + 1

        r3 = await ctx.client.patch(
            f"/api/v1/admin/quotas/{owner}",
            json={"expected_revision": rev2, "compute_enabled": True, "unfreeze": True},
        )
        assert r3.status_code == 200
        assert r3.json()["compute_enabled"] is True
        assert r3.json()["access_epoch"] == epoch2 + 1

        # 4. BE-P1-03: 503 fallback loop routes balance refresh through UsageCache.get(force=True)
        assert ctx.state.usage_cache is not None
        fetches_before = ctx.state.usage_cache.fetch_count
        orig_alloc = ctx.provider.allocate
        failed_once = False

        async def _fail_l4_once(*, accelerator: str, **kwargs: Any) -> Any:
            nonlocal failed_once
            if accelerator == "L4" and not failed_once:
                failed_once = True
                raise CapacityError("L4 503 capacity exhausted")
            return await orig_alloc(accelerator=accelerator, **kwargs)

        ctx.provider.allocate = _fail_l4_once  # type: ignore[method-assign]
        try:
            res = await ctx.state.sessions.start_session(
                accelerator="L4",
                session_name="fb-cache-test",
                auto_fallback=True,
                fallback_chain=["L4", "T4"],
                confirmed=True,
            )
            assert res["actual_accelerator"] == "T4"
            # Both initial start fetch AND post-503 fallback refresh MUST go through UsageCache!
            assert ctx.state.usage_cache.fetch_count >= fetches_before + 2
        finally:
            ctx.provider.allocate = orig_alloc  # type: ignore[method-assign]
