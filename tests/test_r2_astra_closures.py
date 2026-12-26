"""Permanent Round-2 Astra Final Sign-Off Closure Regression Suite.

Covers the 4 findings + 1 bonus note from Astra's initial Round-2 sign-off audit:
  - P0-06: Fail-closed logout revocation (disconnected DB + legacy mock plugin returning None)
  - P1-03: Watchdog treats structured non-terminal cleanup results as failures
  - P1-05: Stop All final inventory verification syncs operation_targets to VERIFIED_STOPPED
  - P1-09: /admin/quotas and /admin/ledger execute constant (O(1)) accelerator SQL queries
  - P0-07 note: Sync ?wait=true stop returning 409 leaves zero stray PENDING operations

Strictly 0-CU (`COLAB_MOCK_MODE=1`), zero real SMTP, zero Track B dependencies.
"""

from __future__ import annotations

import secrets
from types import SimpleNamespace
from typing import Any

import pytest
from starlette.requests import Request
from starlette.responses import Response

from colab_easy2use.auth.authz import revoke_current_session
from colab_easy2use.auth.base import QuotaProfile
from colab_easy2use.auth.token import SESSION_COOKIE_NAME, TokenAuthBackend
from colab_easy2use.services.watchdog import WatchdogService


@pytest.mark.asyncio
async def test_p0_06_logout_fail_closed_db_disconnected_and_legacy_none() -> None:
    tb = TokenAuthBackend(token=secrets.token_urlsafe(16))
    tb._app_state = SimpleNamespace(
        db=SimpleNamespace(is_connected=False),
        config=SimpleNamespace(provider_scope="mock", trusted_proxies=("127.0.0.1/32",)),
    )
    cookie_val = tb.create_session_cookie_value("alice", jti="jti-r2-disconn")
    req = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/auth/logout",
            "headers": [(b"cookie", f"{SESSION_COOKIE_NAME}={cookie_val}".encode())],
            "client": ("127.0.0.1", 1234),
        }
    )
    resp = Response()
    lr = await tb.logout(req, resp)
    assert lr.ok is False
    assert lr.session_revoked is False
    assert lr.revoked_jti is None

    class LegacyMockPlugin:
        _legacy_v1_mock_plugin = True
        login_url = "/login"

        def logout(self, request: Request, response: Response) -> None:
            return None

    lr_legacy = await revoke_current_session(LegacyMockPlugin(), req, resp)
    assert lr_legacy.ok is False
    assert lr_legacy.session_revoked is False
    assert lr_legacy.revoked_jti is None


@pytest.mark.asyncio
async def test_p1_03_watchdog_structured_cleanup_failure_marks_unhealthy(
    app_context_factory,
) -> None:
    async with app_context_factory() as ctx:
        state = ctx.state

        class FakeSessions:
            class telemetry:
                @staticmethod
                async def accrue_pending_cleanup_sessions(**kw: Any) -> None:
                    return None

            async def stop_session(self, **kw: Any) -> dict[str, Any]:
                return {"ok": False, "cleanup_pending": True, "error": "structured_fail"}

        await state.repos.sessions.create(
            {
                "id": "sess-wd-struct-fail",
                "name": "wd-struct-fail",
                "owner": "u1",
                "accelerator": "T4",
                "status": "CLEANUP_PENDING",
                "provider_id": "rt-wd-struct-fail",
                "provider_scope": state.config.provider_scope,
            }
        )
        wd = WatchdogService(state.config, state.repos, state.events)
        wd.bind_sessions(FakeSessions())  # type: ignore[arg-type]
        wd._record_loop_success("cleanup", 0.0)
        assert wd.loop_metrics["cleanup"]["consecutive_failures"] == 0

        await wd.reconcile_cleanup_once()
        assert wd._last_cleanup_had_total_failure is True
        wd._record_loop_failure("cleanup", 0.0)
        assert wd.loop_metrics["cleanup"]["consecutive_failures"] == 1
        assert wd.get_protection_status()["loops"]["cleanup"]["consecutive_failures"] == 1


@pytest.mark.asyncio
async def test_p1_05_stop_all_final_inventory_syncs_operation_targets(
    app_context_factory,
) -> None:
    async with app_context_factory(
        env_overrides={"COLAB_MAX_CONCURRENT_SESSIONS": "2"}
    ) as ctx:
        state = ctx.state
        r1 = await state.sessions.start_session(session_name="first", accelerator="T4", owner="u1", confirmed=True)
        r2 = await state.sessions.start_session(session_name="second", accelerator="T4", owner="u1", confirmed=True)
        s1, s2 = r1["session"], r2["session"]

        orig_terminate = state.provider.terminate
        failed_once = {"done": False}

        async def flaky_terminate(pid: str, name: str | None = None) -> Any:
            if pid == s1["provider_id"] and not failed_once["done"]:
                failed_once["done"] = True
                await orig_terminate(pid, name=name)
                raise RuntimeError("transient drop after remote termination")
            return await orig_terminate(pid, name=name)

        state.provider.terminate = flaky_terminate
        op = await state.repos.operations.create(
            owner="u1",
            op_type="stop_all",
            status="PENDING",
            target_session_id=None,
            all_confirmed_stopped=False,
            billing_may_continue=True,
            result={},
            provider_scope=state.config.provider_scope,
        )
        res = await state.sessions.stop_all(operation_id=op["operation_id"], reason="r2_test", confirmed=True)
        assert res["cleanup_pending_count"] == 0

        ledger_rows = await state.repos.db.fetchall(
            "SELECT id, status FROM sessions_ledger WHERE id IN (?, ?)",
            (s1["id"], s2["id"]),
        )
        lmap = {row["id"]: row["status"] for row in ledger_rows}
        assert lmap[s1["id"]] == "STOPPED"
        assert lmap[s2["id"]] == "STOPPED"

        target_rows = await state.repos.db.fetchall(
            "SELECT session_id, status FROM operation_targets WHERE operation_id = ?",
            (op["operation_id"],),
        )
        tmap = {row["session_id"]: row["status"] for row in target_rows}
        assert tmap[s1["id"]] == "VERIFIED_STOPPED"
        assert tmap[s2["id"]] == "VERIFIED_STOPPED"


@pytest.mark.asyncio
async def test_p1_09_admin_quotas_and_ledger_constant_accelerator_queries(
    app_context_factory,
) -> None:
    tok = secrets.token_urlsafe(18)
    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "token",
            "COLAB_AUTH_TOKEN": tok,
        }
    ) as ctx:
        state = ctx.state
        headers = {"Authorization": f"Bearer {tok}"}

        await state.repos.user_quotas.upsert_with_occ(
            "m0",
            QuotaProfile(compute_enabled=True, allowed_accelerators=("T4", "L4")),
            actor="admin",
        )
        counts: dict[str, int] = {}
        for count_label in ("1_member", "5_members"):
            if count_label == "5_members":
                for i in range(1, 5):
                    await state.repos.user_quotas.upsert_with_occ(
                        f"m{i}",
                        QuotaProfile(compute_enabled=True, allowed_accelerators=("T4", "L4")),
                        actor="admin",
                    )
            for ep in ("/api/v1/admin/quotas?limit=1", "/api/v1/admin/ledger?limit=1"):
                sql_log: list[str] = []
                await state.repos.db._read_conn.set_trace_callback(sql_log.append)
                try:
                    resp = await ctx.client.get(ep, headers=headers)
                finally:
                    await state.repos.db._read_conn.set_trace_callback(None)
                assert resp.status_code == 200
                acc_queries = [q for q in sql_log if "user_quota_accelerators" in q]
                counts[f"{count_label}:{ep}"] = len(acc_queries)
                assert len(acc_queries) == 1, (
                    f"Expected exactly 1 accelerator query for {count_label} {ep}, "
                    f"got {len(acc_queries)}"
                )
        assert counts["1_member:/api/v1/admin/quotas?limit=1"] == counts["5_members:/api/v1/admin/quotas?limit=1"] == 1
        assert counts["1_member:/api/v1/admin/ledger?limit=1"] == counts["5_members:/api/v1/admin/ledger?limit=1"] == 1


@pytest.mark.asyncio
async def test_p0_07_sync_stop_409_creates_zero_stray_pending_ops(
    app_context_factory,
) -> None:
    tok = secrets.token_urlsafe(18)
    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "token",
            "COLAB_AUTH_TOKEN": tok,
        }
    ) as ctx:
        state = ctx.state
        headers = {"Authorization": f"Bearer {tok}"}
        r = await state.sessions.start_session(session_name="gen-test", accelerator="T4", owner="token-user", confirmed=True)
        sid = r["session"]["id"]

        before_ops = await state.repos.db.fetchall(
            "SELECT id, status FROM operations WHERE target_session_id = ?",
            (sid,),
        )
        resp = await ctx.client.post(
            "/api/v1/gpu/stop?wait=true",
            json={"session_id": sid, "expected_generation": 99999},
            headers=headers,
        )
        after_ops = await state.repos.db.fetchall(
            "SELECT id, status FROM operations WHERE target_session_id = ?",
            (sid,),
        )
        assert resp.status_code == 409
        assert resp.json().get("error", {}).get("code") == "revision_conflict"
        assert len(after_ops) == len(before_ops)
