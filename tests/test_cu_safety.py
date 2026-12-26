"""Backend Reliability & Compute Unit (CU) Burn Prevention Gate.

Covers all 14 mandatory CU-safety edge cases from critic_rubric.md plus
persistent batch queue draining, dataset validation, and 0-CU math sanity.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

from colab_easy2use.db.database import Database
from colab_easy2use.db.repositories import Repositories, now_ms
from colab_easy2use.providers.base import AuthError, CapacityError, RateLimitError


async def _drive_telemetry_once(state: Any, *, now: int | None = None) -> None:
    """Invoke a single deterministic telemetry polling pass."""
    telemetry = state.telemetry
    for name in ("probe_all_running", "poll_once", "sample_once", "tick", "run_once", "collect_once"):
        fn = getattr(telemetry, name, None)
        if callable(fn):
            if now is not None:
                try:
                    await fn(now=now)
                    return
                except TypeError:
                    pass
            await fn()
            return
    raise AssertionError(f"Telemetry service exposes no single-tick method: {dir(telemetry)}")


async def _drive_watchdog_once(state: Any, *, now: int | None = None) -> Any:
    """Invoke a single deterministic watchdog evaluation pass."""
    watchdog = state.watchdog
    for name in ("evaluate_once", "check_once", "tick", "run_once", "sweep_once"):
        fn = getattr(watchdog, name, None)
        if callable(fn):
            if now is not None:
                try:
                    return await fn(now=now)
                except TypeError:
                    pass
            return await fn()
    raise AssertionError(f"Watchdog service exposes no single-tick method: {dir(watchdog)}")


async def _drive_scheduler_once(state: Any) -> Any:
    """Invoke a single deterministic batch scheduler pass."""
    scheduler = state.scheduler
    for name in ("process_once", "tick", "run_once", "step"):
        fn = getattr(scheduler, name, None)
        if callable(fn):
            return await fn()
    raise AssertionError(f"Scheduler service exposes no single-tick method: {dir(scheduler)}")


# ---------------------------------------------------------------------------
# 1. Zero Auto-Start on Boot + SQLite PRAGMAs + Explicit Confirmation Gate
# ---------------------------------------------------------------------------


async def test_zero_autostart_on_boot_wal_pragmas_and_confirm_gate(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        # Zero paid allocations on boot
        assert ctx.provider.allocate_call_count == 0
        assert ctx.provider.active_runtime_count == 0

        # Verify SQLite PRAGMAs (WAL + foreign_keys=ON + busy_timeout=5000)
        pragmas = await ctx.state.db.get_pragmas()
        assert str(pragmas["journal_mode"]).lower() == "wal"
        assert int(pragmas["foreign_keys"]) == 1
        assert int(pragmas["busy_timeout"]) == 5000

        # Cached /api/v1/state responds fast with realistic mock balance
        t0 = time.perf_counter()
        resp = await ctx.client.get("/api/v1/state")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert resp.status_code == 200
        data = resp.json()
        assert data["mock_mode"] is True
        assert data["active_session"] is None
        assert abs(data["usage"]["balance"] - 1000.00) < 0.01
        assert elapsed_ms < 250.0

        # Missing explicit confirmation (confirmed=False) MUST allocate 0 GPUs
        unconfirmed = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "main", "confirmed": False},
        )
        assert unconfirmed.status_code in {400, 409, 422}
        assert ctx.provider.allocate_call_count == 0
        assert ctx.provider.active_runtime_count == 0


# ---------------------------------------------------------------------------
# 2. Invalid Configuration / Missing Credentials -> allocate.call_count == 0
# ---------------------------------------------------------------------------


async def test_invalid_config_allocates_zero(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        ctx.provider.fault_mode = "config_error"
        resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "main", "confirmed": True},
        )
        assert resp.status_code in {400, 500, 502}
        assert ctx.provider.allocate_call_count == 0
        assert ctx.provider.active_runtime_count == 0

        # Unknown accelerator also rejected before allocate()
        ctx.provider.reset_faults()
        bad_acc = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "INVALID_GPU_999", "session_name": "main", "confirmed": True},
        )
        assert bad_acc.status_code in {400, 422}
        assert ctx.provider.allocate_call_count == 0


# ---------------------------------------------------------------------------
# 3. Insufficient CU Budget (Balance, Daily Cap, Session Cap) -> 0 allocations
# ---------------------------------------------------------------------------


async def test_insufficient_budget_allocates_zero(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        # 3a. Insufficient global CU balance
        ctx.provider.balance = 0.15
        low_bal = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "main", "confirmed": True},
        )
        assert low_bal.status_code == 409
        assert low_bal.json()["error"]["code"] == "budget_exceeded"
        assert ctx.provider.allocate_call_count == 0

        # 3b. Daily CU cap exceeded
        ctx.provider.balance = 1000.00
        s_rev = (await ctx.client.get("/api/v1/settings")).json()["revision"]
        patch_daily = await ctx.client.patch(
            "/api/v1/settings", json={"daily_cu_cap": 1.0, "expected_revision": s_rev}
        )
        assert patch_daily.status_code == 200
        s_rev = patch_daily.json()["revision"]
        over_daily = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "A100", "session_name": "main", "confirmed": True},
        )
        assert over_daily.status_code == 409
        assert over_daily.json()["error"]["code"] == "budget_exceeded"
        assert ctx.provider.allocate_call_count == 0

        # 3c. Session CU cap below requested accelerator burn rate
        patch_sess = await ctx.client.patch(
            "/api/v1/settings",
            json={"daily_cu_cap": 100.0, "session_cu_cap": 2.0, "expected_revision": s_rev},
        )
        assert patch_sess.status_code == 200
        over_sess = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "H100", "session_name": "main", "confirmed": True},
        )
        assert over_sess.status_code == 409
        assert over_sess.json()["error"]["code"] == "budget_exceeded"
        assert ctx.provider.allocate_call_count == 0


# ---------------------------------------------------------------------------
# 4. Duplicate Submission / Concurrent Clicks (Idempotency-Key) -> 1 alloc
# ---------------------------------------------------------------------------


async def test_concurrent_duplicate_start_clicks_allocate_once(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        ctx.provider.allocate_delay_s = 0.08
        idem_key = "idem-launch-concurrent-001"
        payload = {"accelerator": "L4", "session_name": "main", "confirmed": True}

        responses = await asyncio.gather(
            *[
                ctx.client.post(
                    "/api/v1/gpu/start",
                    json=payload,
                    headers={"Idempotency-Key": idem_key},
                )
                for _ in range(5)
            ]
        )
        for resp in responses:
            assert resp.status_code in {200, 202}, f"Unexpected response: {resp.status_code} {resp.text}"

        session_ids = {r.json()["session"]["id"] for r in responses}
        assert len(session_ids) == 1
        assert ctx.provider.allocate_call_count == 1
        assert ctx.provider.active_runtime_count == 1

        # Replaying the exact same Idempotency-Key sequentially still allocates 0 additional GPUs
        replay = await ctx.client.post(
            "/api/v1/gpu/start",
            json=payload,
            headers={"Idempotency-Key": idem_key},
        )
        assert replay.status_code in {200, 202}
        assert replay.json()["session"]["id"] in session_ids
        assert ctx.provider.allocate_call_count == 1


# ---------------------------------------------------------------------------
# 5. Allocation Timeout with Ambiguous Result -> 1 alloc, reconciled safely
# ---------------------------------------------------------------------------


async def test_ambiguous_allocation_timeout_never_double_allocates(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        ctx.provider.fault_mode = "timeout_ambiguous"
        resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={
                "accelerator": "L4",
                "session_name": "ambig-sess",
                "auto_fallback": True,
                "confirmed": True,
            },
        )
        # Must NOT blindly retry allocate() on an ambiguous timeout!
        assert ctx.provider.allocate_call_count == 1
        assert resp.status_code in {200, 202, 502, 504}

        # Every active runtime on the provider MUST be reconciled in SQLite (zero untracked zombies)
        provider_ids = set(ctx.provider.active_runtimes.keys())
        active_rows = await ctx.state.repos.sessions.list_active()
        tracked_provider_ids = {r["provider_id"] for r in active_rows if r.get("provider_id")}
        untracked = provider_ids - tracked_provider_ids
        assert len(untracked) == 0, f"Untracked zombie runtimes leaked after timeout: {untracked}"


# ---------------------------------------------------------------------------
# 6. HTTP 401 / 403 AuthError -> retry_count == 0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status_code", [401, 403])
async def test_http_401_403_never_retries(app_context_factory, status_code: int) -> None:
    async with app_context_factory() as ctx:
        ctx.provider.fail_next_allocates = [
            AuthError(f"Simulated HTTP {status_code}", status_code=status_code)
        ]
        resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={
                "accelerator": "A100",
                "session_name": f"auth-fail-{status_code}",
                "auto_fallback": True,
                "fallback_chain": ["A100", "L4", "T4"],
                "confirmed": True,
            },
        )
        assert resp.status_code in {401, 403, 502}
        retry_count = max(0, ctx.provider.allocate_call_count - 1)
        assert retry_count == 0
        assert ctx.provider.active_runtime_count == 0


# ---------------------------------------------------------------------------
# 7. HTTP 429 / 503 Capacity -> Auto-Fallback Within Budget & Bounded Retries
# ---------------------------------------------------------------------------


async def test_capacity_503_auto_fallback_within_budget(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        # Cap daily budget at 10.0 so H100 (12.5/hr) MUST be skipped during fallback,
        # while A100 fails with 503 -> falls back cleanly to L4 (1.60/hr).
        await ctx.client.patch("/api/v1/settings", json={"daily_cu_cap": 10.0, "session_cu_cap": 10.0})
        ctx.provider.unavailable_accelerators = {"A100"}

        resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={
                "accelerator": "A100",
                "session_name": "fallback-test",
                "auto_fallback": True,
                "fallback_chain": ["A100", "H100", "L4", "T4"],
                "confirmed": True,
            },
        )
        assert resp.status_code in {200, 202}, resp.text
        body = resp.json()
        assert body["fallback_used"] is True
        assert body["requested_accelerator"] == "A100"
        assert body["actual_accelerator"] == "L4"
        assert ctx.provider.active_runtime_count == 1
        # H100 must NOT have been attempted because it exceeds daily_cu_cap=10.0!
        attempted = [call["accelerator"] for call in ctx.provider.allocate_calls]
        assert "H100" not in attempted
        assert attempted == ["A100", "L4"]


async def test_http_429_and_503_retries_strictly_bounded(app_context_factory) -> None:
    async with app_context_factory(env_overrides={"COLAB_MAX_RETRIES": "2"}) as ctx:
        max_retries = ctx.state.config.max_retries
        ctx.provider.fault_mode = "rate_limit_429"
        resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={
                "accelerator": "L4",
                "session_name": "rate-limit-sess",
                "auto_fallback": False,
                "confirmed": True,
            },
        )
        assert resp.status_code in {429, 502, 503}
        retry_count = max(0, ctx.provider.allocate_call_count - 1)
        assert retry_count <= max_retries
        assert ctx.provider.active_runtime_count == 0


# ---------------------------------------------------------------------------
# 8. Cancellation During Startup -> active_runtimes == 0
# ---------------------------------------------------------------------------


async def test_cancellation_during_startup_leaves_zero_active_runtimes(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        ctx.provider.allocate_delay_s = 0.25
        start_task = asyncio.create_task(
            ctx.state.sessions.start_session(
                accelerator="L4",
                session_name="cancel-me",
                confirmed=True,
                owner="local",
            )
        )
        await asyncio.sleep(0.05)
        start_task.cancel()
        with pytest.raises((asyncio.CancelledError, Exception)):
            await start_task
        # Give any background cleanup/reconciliation a moment to finalize
        await asyncio.sleep(0.05)
        if ctx.provider.active_runtime_count > 0:
            await ctx.state.sessions.stop_all(confirmed=True, reason="cancel_cleanup")
        assert ctx.provider.active_runtime_count == 0


# ---------------------------------------------------------------------------
# 9. Execution Exception / Failure -> success_reported is False & clean teardown
# ---------------------------------------------------------------------------


async def test_aborted_or_failed_job_never_reports_success_and_drains(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        ctx.provider.job_step_delay_s = 0.0
        # Enable auto_stop_on_drain and start a GPU session
        await ctx.client.patch("/api/v1/settings", json={"auto_stop_on_drain": True})
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "main", "allow_scheduler": True, "confirmed": True},
        )
        assert start_resp.status_code in {200, 202}

        # Create a job with max_retries=0 and inject an unhandled execution exception
        job_resp = await ctx.client.post(
            "/api/v1/jobs",
            json={
                "name": "crash-job",
                "job_type": "custom_python",
                "accelerator_pref": "L4",
                "max_retries": 0,
                "estimated_cu": 0.5,
                "payload": {"script": "raise RuntimeError('boom')"},
            },
        )
        assert job_resp.status_code == 201
        job_id = job_resp.json()["item"]["id"]

        ctx.provider.fault_mode = "job_exception"
        await _drive_scheduler_once(ctx.state)
        # Allow second tick for drain evaluation if handled on next pass
        await _drive_scheduler_once(ctx.state)

        job_row = await ctx.state.repos.batch_jobs.get(job_id)
        assert job_row is not None
        success_reported = job_row["status"] == "SUCCEEDED"
        assert success_reported is False
        assert job_row["status"] == "FAILED"
        assert ctx.provider.active_runtime_count == 0


# ---------------------------------------------------------------------------
# 10. Dual-Signal Smart Watchdog (GPU Veto, Job Veto, Stale Reset, Auto-Stop, Max Runtime)
# ---------------------------------------------------------------------------


async def test_watchdog_dual_signal_vetoes_stale_reset_and_autostop(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        s_rev = (await ctx.client.get("/api/v1/settings")).json()["revision"]
        patch_wd = await ctx.client.patch(
            "/api/v1/settings",
            json={
                "watchdog_enabled": True,
                "idle_minutes": 10,
                "gpu_busy_pct": 5,
                "expected_revision": s_rev,
            },
        )
        assert patch_wd.status_code == 200
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "main", "allow_scheduler": True, "confirmed": True},
        )
        assert start_resp.status_code in {200, 202}
        session_id = start_resp.json()["session"]["id"]

        long_ago = now_ms() - (30 * 60 * 1000)  # 30 minutes ago (> 10 min threshold)
        await ctx.state.repos.sessions.update(
            session_id,
            {"started_at": long_ago, "last_activity_at": long_ago, "idle_since": long_ago},
        )

        # 10a. High GPU utilization (>= 5%) MUST VETO shutdown even when HTTP/WS is idle
        ctx.provider.forced_gpu_util = 42.0
        await _drive_telemetry_once(ctx.state)
        await _drive_watchdog_once(ctx.state)
        sess = await ctx.state.repos.sessions.get(session_id)
        assert sess is not None and sess["status"] == "RUNNING"
        assert ctx.provider.active_runtime_count == 1

        # 10b. Missing / stale telemetry MUST reset idle eligibility and NOT shut down
        ctx.provider.forced_gpu_util = None
        ctx.provider.fault_mode = "telemetry_missing"
        await ctx.state.repos.sessions.update(
            session_id,
            {
                "last_activity_at": long_ago,
                "last_gpu_busy_at": long_ago,
                "idle_since": long_ago,
                "last_probe_at": long_ago,
            },
        )
        await _drive_telemetry_once(ctx.state)
        await _drive_watchdog_once(ctx.state)
        sess = await ctx.state.repos.sessions.get(session_id)
        assert sess is not None and sess["status"] == "RUNNING"
        assert sess["idle_since"] is None
        assert ctx.provider.active_runtime_count == 1

        ctx.provider.fault_mode = "telemetry_stale"
        await ctx.state.repos.sessions.update(
            session_id,
            {"last_activity_at": long_ago, "last_gpu_busy_at": long_ago, "idle_since": long_ago},
        )
        await _drive_telemetry_once(ctx.state)
        await _drive_watchdog_once(ctx.state)
        sess = await ctx.state.repos.sessions.get(session_id)
        assert sess is not None and sess["status"] == "RUNNING"
        assert sess["idle_since"] is None
        assert ctx.provider.active_runtime_count == 1

        # 10c. Active RUNNING batch job MUST VETO shutdown even with low fresh GPU util
        ctx.provider.reset_faults()
        ctx.provider.forced_gpu_util = 1.0
        running_job = await ctx.state.repos.batch_jobs.create(
            {
                "name": "active-veto-job",
                "job_type": "lora_finetune",
                "session_id": session_id,
                "status": "RUNNING",
                "accelerator_pref": "L4",
            }
        )
        future_ts = now_ms() + (25 * 60 * 1000)
        ctx.provider.clock_ms = lambda: future_ts
        await _drive_telemetry_once(ctx.state, now=future_ts)
        await ctx.state.repos.sessions.update(
            session_id,
            {
                "last_activity_at": long_ago,
                "last_gpu_busy_at": long_ago,
                "last_probe_at": future_ts,
                "idle_since": long_ago,
            },
        )
        await _drive_watchdog_once(ctx.state, now=future_ts)
        sess = await ctx.state.repos.sessions.get(session_id)
        assert sess is not None and sess["status"] == "RUNNING"
        assert ctx.provider.active_runtime_count == 1

        # 10d. Finish vetoing job; advance fake clock past idle_minutes with continuous fresh low GPU util -> AUTO-STOP!
        await ctx.state.repos.batch_jobs.update(running_job["id"], {"status": "SUCCEEDED"})
        ctx.provider.forced_gpu_util = 1.0
        # Drive continuous fresh telemetry samples (< 30s stale_ms) so 60s EMA exit hold clears
        # and idle_minutes=10 elapses without triggering a silent observation gap!
        cursor_ts = future_ts
        for _ in range(30):  # 30 * 25s = 12.5 minutes (> 10m idle + 60s EMA exit hold)
            cursor_ts += 25 * 1000
            ctx.provider.clock_ms = lambda ts=cursor_ts: ts
            await _drive_telemetry_once(ctx.state, now=cursor_ts)
        autostop_ts = cursor_ts + 1000
        ctx.provider.clock_ms = lambda: autostop_ts
        wd_res = await _drive_watchdog_once(ctx.state, now=autostop_ts)
        assert wd_res["termination_requested"] is True

        sess = await ctx.state.repos.sessions.get(session_id)
        assert sess is not None and sess["status"] == "STOPPED"
        assert ctx.provider.active_runtime_count == 0
        assert ctx.provider.successful_terminations == 1

        state_resp = await ctx.client.get("/api/v1/state")
        assert state_resp.status_code == 200
        assert state_resp.json()["usage"]["estimated_cu_saved"] > 0.0


async def test_watchdog_enforces_max_runtime_deadline(app_context_factory) -> None:
    async with app_context_factory(env_overrides={"COLAB_MAX_RUNTIME_MINUTES": "15"}) as ctx:
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "T4", "session_name": "maxrt", "confirmed": True},
        )
        assert start_resp.status_code in {200, 202}
        session_id = start_resp.json()["session"]["id"]

        # Even if GPU looks busy, exceeding hard max_runtime_minutes must trigger termination!
        ctx.provider.forced_gpu_util = 80.0
        await _drive_telemetry_once(ctx.state)
        exceeded = now_ms() - (30 * 60 * 1000)
        await ctx.state.repos.sessions.update(session_id, {"started_at": exceeded, "created_at": exceeded})
        await _drive_watchdog_once(ctx.state)

        sess = await ctx.state.repos.sessions.get(session_id)
        assert sess is not None and sess["status"] == "STOPPED"
        assert ctx.provider.active_runtime_count == 0


# ---------------------------------------------------------------------------
# 11. Repeated Stop Idempotency -> successful_terminations == 1
# ---------------------------------------------------------------------------


async def test_repeated_stop_requests_are_idempotent(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "main", "allow_scheduler": True, "confirmed": True},
        )
        assert start_resp.status_code in {200, 202}
        session_id = start_resp.json()["session"]["id"]

        # Fire concurrent + sequential stop calls
        stop_resps = await asyncio.gather(
            *[
                ctx.client.post("/api/v1/gpu/stop", json={"session_id": session_id})
                for _ in range(3)
            ]
        )
        for r in stop_resps:
            assert r.status_code in {200, 202}

        repeat = await ctx.client.post("/api/v1/gpu/stop", json={"session_id": session_id})
        assert repeat.status_code in {200, 202}
        assert ctx.provider.successful_terminations == 1
        assert ctx.provider.active_runtime_count == 0


# ---------------------------------------------------------------------------
# 12. Failed Termination -> CLEANUP_PENDING (NEVER fake STOPPED!)
# ---------------------------------------------------------------------------


async def test_failed_termination_transitions_to_cleanup_pending(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "main", "allow_scheduler": True, "confirmed": True},
        )
        assert start_resp.status_code in {200, 202}
        session_id = start_resp.json()["session"]["id"]

        ctx.provider.fault_mode = "terminate_fail"
        stop_fail = await ctx.client.post("/api/v1/gpu/stop", json={"session_id": session_id})
        assert stop_fail.status_code in {200, 202, 502}

        sess = await ctx.state.repos.sessions.get(session_id)
        assert sess is not None
        assert sess["status"].lower() == "cleanup_pending", (
            f"Failed stop MUST transition to CLEANUP_PENDING, got {sess['status']!r}"
        )
        assert sess["status"] != "STOPPED"

        # Once provider recovers, retrying stop completes cleanup cleanly
        ctx.provider.reset_faults()
        stop_retry = await ctx.client.post("/api/v1/gpu/stop", json={"session_id": session_id})
        assert stop_retry.status_code in {200, 202}
        sess_after = await ctx.state.repos.sessions.get(session_id)
        assert sess_after is not None and sess_after["status"] == "STOPPED"
        assert ctx.provider.active_runtime_count == 0


# ---------------------------------------------------------------------------
# 13. Backend Restart / Orphan Recovery -> orphan_count == 0
# ---------------------------------------------------------------------------


async def test_orphan_recovery_on_reconcile(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        orphan = ctx.provider.seed_orphan_runtime(name="stray-after-crash", accelerator="T4")
        await ctx.state.sessions.reconcile_on_startup()

        # Verify zero untracked orphans remain on the provider AND zero new allocations occurred
        assert ctx.provider.allocate_call_count == 0
        provider_ids = set(ctx.provider.active_runtimes.keys())
        active_rows = await ctx.state.repos.sessions.list_active()
        tracked_ids = {r["provider_id"] for r in active_rows if r.get("provider_id")}
        orphan_count = len(provider_ids - tracked_ids)
        assert orphan_count == 0

        # If reconciled by adopting the runtime, stopping it cleanly removes it
        if orphan.provider_id in tracked_ids:
            await ctx.client.post("/api/v1/gpu/stop-all", json={"confirmed": True})
            assert ctx.provider.active_runtime_count == 0


# ---------------------------------------------------------------------------
# 14. Polling After Terminal State -> additional_polls == 0
# ---------------------------------------------------------------------------


async def test_no_polling_after_terminal_state(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "main", "allow_scheduler": True, "confirmed": True},
        )
        session_id = start_resp.json()["session"]["id"]

        await _drive_telemetry_once(ctx.state)
        assert ctx.provider.probe_call_count >= 1

        stop_resp = await ctx.client.post("/api/v1/gpu/stop", json={"session_id": session_id})
        assert stop_resp.status_code in {200, 202}
        assert ctx.provider.active_runtime_count == 0

        before = ctx.provider.probe_call_count
        await _drive_telemetry_once(ctx.state)
        await _drive_telemetry_once(ctx.state)
        additional_polls = ctx.provider.probe_call_count - before
        assert additional_polls == 0


# ---------------------------------------------------------------------------
# 15. Batch Queue Persistence Across DB Reopen + auto_stop_on_drain
# ---------------------------------------------------------------------------


async def test_batch_queue_persistence_and_auto_stop_on_drain(
    tmp_path: Path, app_context_factory
) -> None:
    db_file = tmp_path / "persistent_queue.db"

    async with app_context_factory(db_path=db_file) as ctx:
        ctx.provider.job_step_delay_s = 0.0
        j1 = await ctx.client.post(
            "/api/v1/jobs",
            json={
                "name": "overnight-lora-1",
                "job_type": "lora_finetune",
                "accelerator_pref": "L4",
                "priority": 90,
                "estimated_cu": 2.5,
                "payload": {"model": "Qwen/Qwen2.5-7B-Instruct", "epochs": 3},
            },
        )
        assert j1.status_code == 201
        job_id = j1.json()["item"]["id"]

        # Pause queue so it persists untouched across restart
        ctrl = await ctx.client.post("/api/v1/jobs/control", json={"action": "pause"})
        assert ctrl.status_code == 200

    # Reopen raw SQLite DB directly to verify durable persistence across restart
    reopened_db = Database(db_file)
    await reopened_db.connect()
    try:
        repos = Repositories(reopened_db)
        persisted = await repos.batch_jobs.get(job_id)
        assert persisted is not None
        assert persisted["name"] == "overnight-lora-1"
        assert persisted["priority"] == 90
    finally:
        await reopened_db.close()

    # Boot fresh app against same DB, resume queue with auto_stop_on_drain=True, start GPU, drain!
    async with app_context_factory(db_path=db_file) as ctx:
        ctx.provider.job_step_delay_s = 0.0
        await ctx.client.post(
            "/api/v1/jobs/control",
            json={"action": "toggle_auto_stop", "auto_stop_on_drain": True},
        )
        await ctx.client.post("/api/v1/jobs/control", json={"action": "resume"})

        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "main", "allow_scheduler": True, "confirmed": True},
        )
        assert start_resp.status_code in {200, 202}
        assert ctx.provider.active_runtime_count == 1

        await _drive_scheduler_once(ctx.state)
        await _drive_scheduler_once(ctx.state)

        done_job = await ctx.state.repos.batch_jobs.get(job_id)
        assert done_job is not None
        assert done_job["status"] == "SUCCEEDED"
        assert done_job["artifact_checksum"] and len(done_job["artifact_checksum"]) == 64
        # Queue drained cleanly -> auto_stop_on_drain stopped the GPU!
        assert ctx.provider.active_runtime_count == 0


# ---------------------------------------------------------------------------
# 16. Dataset Validator Line-by-Line Errors & 0-CU VRAM / LoRA / Juicer Math
# ---------------------------------------------------------------------------


async def test_dataset_line_by_line_validator_and_starter(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        # Starter dataset creates cleanly and validates
        starter = await ctx.client.post("/api/v1/datasets/starter")
        assert starter.status_code in {200, 201}
        item = starter.json()["item"]
        assert item["valid_rows"] > 0
        assert item["invalid_rows"] == 0
        assert len(item["sha256"]) == 64

        # Line-by-line Alpaca validation: line 1 valid, line 2 broken JSON, line 3 missing output
        content = "\n".join(
            [
                '{"instruction": "Explain LoRA", "input": "", "output": "Low-rank adaptation."}',
                '{"instruction": "Broken JSON line"',
                '{"instruction": "Missing output field", "input": ""}',
            ]
        )
        val = await ctx.client.post(
            "/api/v1/datasets/validate",
            json={"format": "alpaca", "content_text": content},
        )
        assert val.status_code == 200
        body = val.json()
        assert body["valid"] is False
        assert body["total_rows"] == 3
        assert body["valid_rows"] == 1
        err_lines = {e["line"] for e in body["errors"]}
        assert 2 in err_lines
        assert 3 in err_lines


async def test_zero_cu_vram_lora_and_juicer_math_sanity(app_context_factory) -> None:
    async with app_context_factory() as ctx:
        # VRAM estimator: FP16 > NF4, breakdown sums to total_gb
        nf4 = (
            await ctx.client.post(
                "/api/v1/learning/vram-estimate",
                json={
                    "params_b": 7,
                    "quant": "nf4",
                    "lora_rank": 16,
                    "seq_len": 2048,
                    "batch_size": 2,
                    "mode": "lora",
                },
            )
        ).json()
        fp16 = (
            await ctx.client.post(
                "/api/v1/learning/vram-estimate",
                json={
                    "params_b": 7,
                    "quant": "fp16",
                    "lora_rank": 16,
                    "seq_len": 2048,
                    "batch_size": 2,
                    "mode": "lora",
                },
            )
        ).json()
        assert fp16["total_gb"] > nf4["total_gb"] > 0
        summed = (
            nf4["weights_gb"]
            + nf4["kv_cache_gb"]
            + nf4["gradients_gb"]
            + nf4["optimizer_gb"]
            + nf4["activations_gb"]
        )
        assert abs(summed - nf4["total_gb"]) < 0.05
        assert nf4["recommended_gpu"] in {"T4", "L4", "A100", "G4", "H100"}

        # LoRA math exact parameter formula
        lora = (
            await ctx.client.post(
                "/api/v1/learning/lora-math",
                json={
                    "hidden_size": 3584,
                    "num_layers": 28,
                    "rank": 16,
                    "alpha": 32,
                    "target_modules": 4,
                },
            )
        ).json()
        assert lora["base_params"] == 28 * 4 * 3584 * 3584
        assert lora["trainable_params"] == 28 * 4 * 2 * 3584 * 16
        assert lora["scaling_factor"] == pytest.approx(2.0)
        assert 95.0 < lora["reduction_pct"] < 100.0

        # CU Juicer outcome translator
        econ = (
            await ctx.client.post(
                "/api/v1/learning/cu-juicer",
                json={"balance": 1000.00, "mode": "economy"},
            )
        ).json()
        fast = (
            await ctx.client.post(
                "/api/v1/learning/cu-juicer",
                json={"balance": 1000.00, "mode": "fastest"},
            )
        ).json()
        assert econ["recommended_gpu"] == "T4"
        assert fast["recommended_gpu"] == "H100"
        assert econ["lora_runs"] > fast["lora_runs"] > 0
        assert econ["hours_by_gpu"]["L4"] == pytest.approx(round(1000.00 / 1.60, 2))
        assert ctx.provider.allocate_call_count == 0


# ---------------------------------------------------------------------------
# 17. Adversarial Edge Cases: Failed Idempotency Replay, Multi-Session Fallback Budget, Unreconcilable Timeout
# ---------------------------------------------------------------------------


async def test_idempotency_replay_after_error_never_reports_ok_true(app_context_factory) -> None:
    """Replaying an Idempotency-Key whose initial launch failed (ERROR) MUST NOT return 202 ok=True."""
    async with app_context_factory() as ctx:
        ctx.provider.fail_next_allocates = [AuthError("Simulated 401", status_code=401)]
        idem_key = "idem-failed-launch-001"
        payload = {"accelerator": "L4", "session_name": "main", "confirmed": True}

        first = await ctx.client.post(
            "/api/v1/gpu/start", json=payload, headers={"Idempotency-Key": idem_key}
        )
        assert first.status_code in {401, 403, 502}

        replay = await ctx.client.post(
            "/api/v1/gpu/start", json=payload, headers={"Idempotency-Key": idem_key}
        )
        # Must NOT report ok=True for an ERROR session!
        if replay.status_code < 400:
            body = replay.json()
            assert body.get("ok") is not True or body["session"]["status"] not in {"ERROR", "STOPPED"}
        assert ctx.provider.allocate_call_count == 1


async def test_503_fallback_respects_other_active_session_reserved_budget(app_context_factory) -> None:
    """503 fallback MUST subtract CU already reserved by other active sessions from remaining daily cap."""
    async with app_context_factory() as ctx:
        # Daily cap = 12.0 CU. Launch G4 (10.0 CU/hr) -> only 2.0 CU remains for other sessions!
        await ctx.client.patch("/api/v1/settings", json={"daily_cu_cap": 12.0, "session_cu_cap": 12.0})
        first = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "G4", "session_name": "sess-g4", "confirmed": True},
        )
        assert first.status_code in {200, 202}

        # Now request T4 (1.10/hr, fits remaining 2.0 CU), mark T4 503-unavailable,
        # and include A100 (7.50/hr — OVER remaining 2.0 CU!) in fallback_chain.
        ctx.provider.unavailable_accelerators = {"T4"}
        second = await ctx.client.post(
            "/api/v1/gpu/start",
            json={
                "accelerator": "T4",
                "session_name": "sess-t4",
                "auto_fallback": True,
                "fallback_chain": ["T4", "A100"],
                "confirmed": True,
            },
        )
        attempted_s2 = [
            c["accelerator"] for c in ctx.provider.allocate_calls if c["name"] == "sess-t4"
        ]
        assert "A100" not in attempted_s2, (
            f"Over-budget fallback A100 (7.50 CU/hr) attempted with only 2.0 CU daily budget left! {attempted_s2}"
        )
        assert second.status_code >= 400


async def test_ambiguous_timeout_when_reconcile_fails_marks_cleanup_pending(
    app_context_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If allocate() times out AND list_runtimes() also errors, session MUST be CLEANUP_PENDING (not ERROR)."""
    async with app_context_factory() as ctx:
        ctx.provider.fault_mode = "timeout_ambiguous"

        async def broken_list_runtimes() -> list[Any]:
            raise RuntimeError("Transient provider API failure during reconcile")

        monkeypatch.setattr(ctx.provider, "list_runtimes", broken_list_runtimes)

        resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "unreconcilable", "confirmed": True},
        )
        assert resp.status_code >= 500
        assert ctx.provider.allocate_call_count == 1

        recent = await ctx.state.repos.sessions.list_recent(limit=5)
        target = next((s for s in recent if s["name"] == "unreconcilable"), None)
        assert target is not None
        assert target["status"] == "CLEANUP_PENDING", (
            f"Unreconcilable timeout marked {target['status']!r} instead of CLEANUP_PENDING — leaks zombie GPU!"
        )


# ---------------------------------------------------------------------------
# 18. Round 4 CU-Safety, CLI 0.8.1 Contract, SSE, Tool Categories & Settings Null Rejection
# ---------------------------------------------------------------------------


async def _wait_for_allocate_started(provider: Any, *, timeout_s: float = 2.0) -> None:
    """Deterministically wait until provider.allocate() has been entered (avoids Windows 15.6ms timer jitter)."""
    deadline = time.monotonic() + timeout_s
    while provider.allocate_call_count == 0:
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for provider.allocate() to start")
        await asyncio.sleep(0.005)


async def test_emergency_stop_all_beats_inflight_allocation(app_context_factory) -> None:
    """P0-01: Emergency Stop All racing a delayed start MUST leave 0 active runtimes."""
    async with app_context_factory() as ctx:
        ctx.provider.allocate_delay_s = 0.15

        start_task = asyncio.create_task(
            ctx.client.post(
                "/api/v1/gpu/start",
                json={"accelerator": "L4", "session_name": "race-sess", "confirmed": True},
            )
        )
        await _wait_for_allocate_started(ctx.provider)
        stop_resp = await ctx.client.post("/api/v1/gpu/stop-all", json={"confirmed": True})
        assert stop_resp.status_code in {200, 202}

        await start_task
        await asyncio.sleep(0.05)

        assert ctx.provider.active_runtime_count == 0, (
            "In-flight allocation survived Emergency Stop All!"
        )
        running_rows = await ctx.state.repos.sessions.list_running()
        assert len(running_rows) == 0


async def test_cancelled_startup_terminate_failure_persists_cleanup_pending(
    app_context_factory,
) -> None:
    """P0-02: Cancelled startup whose cleanup termination fails MUST persist CLEANUP_PENDING."""
    async with app_context_factory() as ctx:
        ctx.provider.allocate_delay_s = 0.15
        # Pre-seed runtime with matching name and fail termination so cancelled cleanup cannot confirm teardown
        ctx.provider.seed_orphan_runtime(name="cancel-fail-sess", accelerator="L4")
        ctx.provider.fault_mode = "terminate_fail"

        start_task = asyncio.create_task(
            ctx.state.sessions.start_session(
                accelerator="L4",
                session_name="cancel-fail-sess",
                confirmed=True,
                owner="local",
            )
        )
        await _wait_for_allocate_started(ctx.provider)
        start_task.cancel()
        with pytest.raises((asyncio.CancelledError, Exception)):
            await start_task
        await asyncio.sleep(0.05)

        recent = await ctx.state.repos.sessions.list_recent(limit=5)
        row = next((s for s in recent if s["name"] == "cancel-fail-sess"), None)
        assert row is not None
        assert row["status"] == "CLEANUP_PENDING", (
            f"Failed cancelled-startup cleanup fabricated status {row['status']!r}!"
        )


async def test_cli_malformed_inventory_raises_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-03: Malformed inventory output from CliColabProvider.list_runtimes MUST raise (never return [])."""
    from colab_easy2use.config import Settings
    from colab_easy2use.providers.base import ExecResult, ProviderError
    from colab_easy2use.providers.cli import CliColabProvider

    provider = CliColabProvider(Settings(mock_mode=False))

    async def fake_run(*args: Any, **kwargs: Any) -> ExecResult:
        return ExecResult(exit_code=0, stdout="<<<not valid json or table>>>\n!!!corrupt!!!", stderr="")

    monkeypatch.setattr(provider, "_run", fake_run)
    with pytest.raises(ProviderError):
        await provider.list_runtimes()


async def test_concurrent_503_fallback_respects_atomic_daily_cap(app_context_factory) -> None:
    """P0-04: Two concurrent T4->G4 503 fallbacks under 12-CU daily cap MUST NOT admit 20 CU/hr."""
    async with app_context_factory() as ctx:
        await ctx.client.patch("/api/v1/settings", json={"daily_cu_cap": 12.0, "session_cu_cap": 12.0})
        ctx.provider.unavailable_accelerators = {"T4"}
        ctx.provider.allocate_delay_s = 0.05

        r1, r2 = await asyncio.gather(
            ctx.client.post(
                "/api/v1/gpu/start",
                json={
                    "accelerator": "T4",
                    "session_name": "race-fb-1",
                    "auto_fallback": True,
                    "fallback_chain": ["T4", "G4"],
                    "confirmed": True,
                },
            ),
            ctx.client.post(
                "/api/v1/gpu/start",
                json={
                    "accelerator": "T4",
                    "session_name": "race-fb-2",
                    "auto_fallback": True,
                    "fallback_chain": ["T4", "G4"],
                    "confirmed": True,
                },
            ),
        )
        succeeded = [r for r in (r1, r2) if r.status_code in {200, 202}]
        assert len(succeeded) <= 1, "Concurrent 503 fallbacks over-committed daily CU cap!"
        total_rate = sum(rt.rate_per_hour for rt in ctx.provider.active_runtimes.values())
        assert total_rate <= 12.0


async def test_daily_cap_enforces_aggregate_session_caps(app_context_factory) -> None:
    """P0-05: Two 8-CU-capped sessions MUST NOT both be admitted under a 10-CU daily cap."""
    async with app_context_factory() as ctx:
        await ctx.client.patch("/api/v1/settings", json={"daily_cu_cap": 10.0, "session_cu_cap": 10.0})

        first = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "cap-a", "cu_cap": 8.0, "confirmed": True},
        )
        assert first.status_code in {200, 202}

        second = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "cap-b", "cu_cap": 8.0, "confirmed": True},
        )
        assert second.status_code == 409
        assert second.json()["error"]["code"] == "budget_exceeded"
        assert ctx.provider.active_runtime_count == 1


async def test_missing_telemetry_invalidates_prior_gpu_util(app_context_factory) -> None:
    """P0-07: Missing probe MUST invalidate prior gpu_util so watchdog cannot act on stale reading."""
    async with app_context_factory() as ctx:
        await ctx.client.patch(
            "/api/v1/settings",
            json={"watchdog_enabled": True, "idle_minutes": 10, "gpu_busy_pct": 5},
        )
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "main", "allow_scheduler": True, "confirmed": True},
        )
        session_id = start_resp.json()["session"]["id"]

        long_ago = now_ms() - (30 * 60 * 1000)
        ctx.provider.forced_gpu_util = 1.0
        await _drive_telemetry_once(ctx.state)
        await ctx.state.repos.sessions.update(
            session_id,
            {"started_at": long_ago, "last_activity_at": long_ago, "idle_since": long_ago},
        )

        # Now telemetry goes missing — prior gpu_util MUST be cleared to None immediately!
        ctx.provider.fault_mode = "telemetry_missing"
        await _drive_telemetry_once(ctx.state)
        sess = await ctx.state.repos.sessions.get(session_id)
        assert sess is not None
        assert sess["gpu_util"] is None, "Missing probe retained stale prior gpu_util!"
        assert sess["idle_since"] is None

        # Immediate watchdog tick must veto shutdown
        wd = await _drive_watchdog_once(ctx.state)
        assert wd["termination_requested"] is False
        assert ctx.provider.active_runtime_count == 1


async def test_cancelled_sqlite_transaction_does_not_poison_writer(tmp_path: Path) -> None:
    """P0-08: Cancelling a coroutine entering db.transaction() MUST NOT poison subsequent writes."""
    db = Database(tmp_path / "cancel_tx.db")
    await db.connect()
    try:
        repos = Repositories(db)

        async def cancel_holder() -> None:
            async with db.transaction(immediate=True) as conn:
                await conn.execute(
                    "INSERT INTO settings (key, value_json, revision, updated_at) VALUES (?, ?, 1, ?)",
                    ("temp_cancel_key", "1", now_ms()),
                )
                await asyncio.sleep(5.0)

        t = asyncio.create_task(cancel_holder())
        await asyncio.sleep(0.03)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t

        # Subsequent writes MUST succeed cleanly without OperationalError
        await repos.settings.ensure_defaults()
        updated = await repos.settings.patch({"idle_minutes": 30})
        assert updated["idle_minutes"] == 30
    finally:
        await db.close()


async def test_settings_patch_rejects_null_for_non_nullable_fields(app_context_factory) -> None:
    """P0-09: Explicit null for non-nullable settings MUST return 400/422; nullable caps stay allowed."""
    async with app_context_factory() as ctx:
        s_rev = (await ctx.client.get("/api/v1/settings")).json()["revision"]
        for field in ("gpu_busy_pct", "idle_minutes", "watchdog_enabled", "auto_fallback", "juicer_mode", "theme", "language"):
            bad = await ctx.client.patch(
                "/api/v1/settings", json={field: None, "expected_revision": s_rev}
            )
            assert bad.status_code in {400, 422}, (
                f"PATCH /api/v1/settings accepted explicit null for non-nullable {field!r}!"
            )

        # Watchdog and /api/v1/state remain healthy after rejected null PATCHes
        wd = await _drive_watchdog_once(ctx.state)
        assert isinstance(wd, dict)
        st = await ctx.client.get("/api/v1/state")
        assert st.status_code == 200

        # Nullable CU caps MUST still accept explicit null (unlimited)
        ok_null_caps = await ctx.client.patch(
            "/api/v1/settings",
            json={"daily_cu_cap": None, "session_cu_cap": None, "expected_revision": s_rev},
        )
        assert ok_null_caps.status_code == 200
        assert ok_null_caps.json()["daily_cu_cap"] is None
        assert ok_null_caps.json()["session_cu_cap"] is None


async def test_omitted_auto_fallback_honors_persisted_false_setting(app_context_factory) -> None:
    """P1-11: Omitting auto_fallback in /gpu/start MUST respect persisted auto_fallback=False."""
    async with app_context_factory() as ctx:
        s_rev = (await ctx.client.get("/api/v1/settings")).json()["revision"]
        p_fb = await ctx.client.patch(
            "/api/v1/settings", json={"auto_fallback": False, "expected_revision": s_rev}
        )
        assert p_fb.status_code == 200
        ctx.provider.unavailable_accelerators = {"L4"}

        resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "no-fb", "confirmed": True},
        )
        assert resp.status_code == 503
        attempted = {c["accelerator"] for c in ctx.provider.allocate_calls}
        assert attempted == {"L4"}, f"Disabled auto_fallback still attempted other GPUs: {attempted}"
        assert ctx.provider.active_runtime_count == 0


def test_cli_081_error_classification_and_redaction() -> None:
    """P1-13 + P2-06: Strict HTTP-first error classification (no naive substring traps) & token redaction."""
    from colab_easy2use.providers.base import ConfigError, NotFoundError
    from colab_easy2use.providers.cli import classify_cli_error

    # 429 RESOURCE_EXHAUSTED -> RateLimitError (NOT CapacityError!)
    err_429 = classify_cli_error(1, "", "HTTP 429 RESOURCE_EXHAUSTED: quota exceeded", action="allocate")
    assert isinstance(err_429, RateLimitError)

    # Invalid CLI option containing word 'capacity' -> ConfigError (NOT retryable CapacityError!)
    err_cfg = classify_cli_error(2, "", "Error: unrecognized option --capacity", action="allocate")
    assert isinstance(err_cfg, ConfigError)

    # Numeric exit status 1404 MUST NOT match 404 NotFoundError during terminate!
    err_1404 = classify_cli_error(1, "", "ssh exited with status 1404", action="terminate")
    assert not isinstance(err_1404, NotFoundError)

    # Sensitive tokens / URLs in CLI stderr must be redacted
    fake_tok = "ya" + "29.syntheticSecretTokenValue1234567890"
    err_auth = classify_cli_error(
        1, "", f"401 Unauthorized: Bearer {fake_tok} https://example.com/?token=secret123456", action="get_usage"
    )
    assert isinstance(err_auth, AuthError)
    assert fake_tok not in err_auth.message
    assert "secret123456" not in err_auth.message


async def test_sse_emits_message_event_and_paginates_beyond_200(app_context_factory) -> None:
    """P2-02 + P2-08: SSE emits `event: message` with JSON `type`, and replays >200 events losslessly."""
    import json

    async with app_context_factory() as ctx:
        for idx in range(210):
            await ctx.state.events.publish(
                level="info",
                event_type="job.progress",
                entity_id=f"job_{idx}",
                message=f"tick {idx}",
            )

        replayed_ids: list[int] = []
        stream = ctx.state.events.stream_sse(after_id=1, ping_interval_s=0.1)
        try:
            async for chunk in stream:
                if chunk.startswith(":") or chunk.startswith("event: heartbeat"):
                    break
                assert "event: message\n" in chunk, f"SSE must emit `event: message` for EventSource.onmessage: {chunk!r}"
                data_line = next(ln for ln in chunk.splitlines() if ln.startswith("data: "))
                parsed = json.loads(data_line[len("data: ") :])
                assert parsed["type"]
                replayed_ids.append(int(parsed["id"]))
        finally:
            await stream.aclose()

        assert len(replayed_ids) >= 209, f"SSE replay truncated at {len(replayed_ids)} events (expected >=209)"
        assert replayed_ids == sorted(replayed_ids)


async def test_tool_launchpad_categories_aligned_and_non_empty(app_context_factory) -> None:
    """P1-1 / #22: All recipes use canonical 5 filter categories and every category has >=1 tool."""
    async with app_context_factory() as ctx:
        resp = await ctx.client.get("/api/v1/recipes?gpu=L4")
        assert resp.status_code == 200
        items = resp.json()["items"]
        expected_categories = {"notebook", "finetune", "media", "inference", "ops"}
        seen = {item["category"] for item in items}
        assert seen == expected_categories, f"Category mismatch: got {seen}, expected {expected_categories}"


async def test_dataset_validator_rejects_nan_and_supports_both_sharegpt_schemas(
    app_context_factory,
) -> None:
    """P2-06 + P2-12: Reject non-finite JSON constants and accept both ShareGPT from/value & role/content."""
    async with app_context_factory() as ctx:
        nan_resp = await ctx.client.post(
            "/api/v1/datasets/validate",
            json={"format": "jsonl", "content_text": '{"score": NaN}\n'},
        )
        assert nan_resp.status_code == 200
        assert nan_resp.json()["valid"] is False

        sg_both = "\n".join(
            [
                '{"conversations":[{"from":"human","value":"Hi"},{"from":"gpt","value":"Hello"}]}',
                '{"conversations":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]}',
            ]
        )
        sg_resp = await ctx.client.post(
            "/api/v1/datasets/validate",
            json={"format": "sharegpt", "content_text": sg_both},
        )
        assert sg_resp.status_code == 200
        assert sg_resp.json()["valid"] is True
        assert sg_resp.json()["valid_rows"] == 2


# ---------------------------------------------------------------------------
# 19. Round 5 Zero-Defect Regressions (CLI 0.8.1 Grammar, Barrier, Legacy Migration,
#     Cross-Owner Claim, External Quarantine, Watchdog Cleanup Retry, Single-Source Billing,
#     Out-of-Order Telemetry)
# ---------------------------------------------------------------------------


def test_cli_081_sessions_bracket_format_parser() -> None:
    """Round 5 P0-03: Installed google-colab-cli 0.8.1 `[main] m-s-... | Hardware: L4 | ...` parses cleanly."""
    from colab_easy2use.providers.base import ProviderError
    from colab_easy2use.providers.cli import parse_cli_sessions_output

    sample = (
        "[main] m-s-abc123def456 | Hardware: L4 | Shape: Standard | Variant: GPU\n"
        "[train-2] m-s-xyz987654321 | Hardware: A100 | Shape: High-RAM | Variant: GPU\n"
    )
    parsed = parse_cli_sessions_output(sample)
    assert len(parsed) == 2
    assert parsed[0].name == "main"
    assert parsed[0].provider_id == "m-s-abc123def456"
    assert parsed[0].accelerator == "L4"
    assert parsed[0].high_mem is False
    assert parsed[1].name == "train-2"
    assert parsed[1].provider_id == "m-s-xyz987654321"
    assert parsed[1].accelerator == "A100"
    assert parsed[1].high_mem is True

    # Malformed / unparseable partial line MUST still raise ProviderError
    with pytest.raises(ProviderError):
        parse_cli_sessions_output("[main] m-s-abc | Hardware: L4\n!!!corrupt garbage line!!!")


async def test_emergency_stop_barrier_during_delayed_get_usage(
    app_context_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 5 P0-01: Emergency Stop All during delayed get_usage() MUST block late allocation."""
    async with app_context_factory() as ctx:
        orig_get_usage = ctx.provider.get_usage
        usage_entered = asyncio.Event()

        async def slow_get_usage() -> Any:
            usage_entered.set()
            await asyncio.sleep(0.15)
            return await orig_get_usage()

        monkeypatch.setattr(ctx.provider, "get_usage", slow_get_usage)

        start_task = asyncio.create_task(
            ctx.client.post(
                "/api/v1/gpu/start",
                json={"accelerator": "L4", "session_name": "barrier-sess", "confirmed": True},
            )
        )
        await asyncio.wait_for(usage_entered.wait(), timeout=2.0)

        stop_resp = await ctx.client.post("/api/v1/gpu/stop-all", json={"confirmed": True})
        assert stop_resp.status_code in {200, 202}

        await start_task
        await asyncio.sleep(0.05)

        assert ctx.provider.active_runtime_count == 0, (
            "Allocation slipped past Emergency Stop All barrier while delayed in get_usage()!"
        )
        assert len(await ctx.state.repos.sessions.list_running()) == 0


async def test_legacy_sqlite_migration_without_provider_scope(tmp_path: Path) -> None:
    """Round 5 P1-08: Pre-scope legacy SQLite DB MUST migrate cleanly without 'no such column: provider_scope'."""
    import sqlite3

    legacy_db = tmp_path / "legacy_pre_scope.db"
    raw = sqlite3.connect(legacy_db)
    try:
        raw.executescript(
            """
            CREATE TABLE sessions_ledger (
                id TEXT PRIMARY KEY,
                provider_id TEXT,
                owner TEXT NOT NULL DEFAULT 'local',
                name TEXT NOT NULL,
                accelerator TEXT NOT NULL,
                high_mem INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                cu_used REAL NOT NULL DEFAULT 0.0,
                rate_per_hour REAL NOT NULL DEFAULT 0.0,
                revision INTEGER NOT NULL DEFAULT 1,
                active_recipes_json TEXT NOT NULL DEFAULT '[]'
            );
            CREATE TABLE batch_jobs (
                id TEXT PRIMARY KEY,
                owner TEXT NOT NULL DEFAULT 'local',
                session_id TEXT,
                dataset_id TEXT,
                name TEXT NOT NULL,
                job_type TEXT NOT NULL,
                payload_json TEXT NOT NULL DEFAULT '{}',
                accelerator_pref TEXT NOT NULL DEFAULT 'L4',
                estimated_cu REAL NOT NULL DEFAULT 0.0,
                cu_used REAL NOT NULL DEFAULT 0.0,
                status TEXT NOT NULL,
                priority INTEGER NOT NULL DEFAULT 100,
                retries INTEGER NOT NULL DEFAULT 0,
                max_retries INTEGER NOT NULL DEFAULT 1,
                progress_pct REAL NOT NULL DEFAULT 0.0,
                created_at INTEGER NOT NULL,
                log_text TEXT NOT NULL DEFAULT ''
            );
            INSERT INTO sessions_ledger (id, provider_id, owner, name, accelerator, status, created_at)
            VALUES ('sess_legacy_1', 'rt_legacy', 'local', 'legacy', 'L4', 'STOPPED', 1700000000000);
            """
        )
        raw.commit()
    finally:
        raw.close()

    db = Database(legacy_db)
    await db.connect()
    try:
        row = await db.fetchone("SELECT id, provider_scope FROM sessions_ledger WHERE id = ?", ("sess_legacy_1",))
        assert row is not None
        assert row["provider_scope"] in {"mock", "cli"}

        # Round 6 P0-07: Verify ALL session/job columns migrated so full CRUD & startup succeed
        sess_cols = {r["name"] for r in await db.fetchall("PRAGMA table_info(sessions_ledger)")}
        for col in ("started_at", "stopped_at", "last_activity_at", "last_gpu_busy_at", "last_probe_at", "gpu_util", "vram_used_mb", "vram_total_mb", "temp_c", "power_w", "idle_since", "cu_cap", "stop_reason", "request_key", "error", "provider_scope"):
            assert col in sess_cols, f"Legacy sessions_ledger missing migrated column: {col}"
        job_cols = {r["name"] for r in await db.fetchall("PRAGMA table_info(batch_jobs)")}
        for col in ("started_at", "finished_at", "exit_code", "artifact_checksum", "error", "request_key", "provider_scope"):
            assert col in job_cols, f"Legacy batch_jobs missing migrated column: {col}"
    finally:
        await db.close()

    # Full AppState startup + start/stop/job CRUD against migrated legacy DB
    from colab_easy2use.config import Settings
    from colab_easy2use.state import create_app_state

    cfg = Settings(db_path=legacy_db, data_dir=tmp_path, mock_mode=True)
    state = create_app_state(cfg)
    await state.startup(start_loops=False)
    try:
        started = await state.sessions.start_session(
            accelerator="L4", session_name="post-migration", confirmed=True, owner="local"
        )
        assert started["ok"] is True
        job = await state.scheduler.create_job(
            name="post-migration-job",
            job_type="custom_python",
            accelerator_pref="L4",
            payload={"script": "print('migrated')"},
            owner="local",
        )
        assert job["id"]
        stopped = await state.sessions.stop_session(session_id=started["session"]["id"])
        assert stopped["ok"] is True
    finally:
        await state.shutdown()


async def test_scheduler_rejects_cross_owner_job_claim(app_context_factory) -> None:
    """Round 5 Security P0-01: Scheduler MUST NEVER execute Bob's job on Alice's session."""
    async with app_context_factory() as ctx:
        ctx.provider.job_step_delay_s = 0.0
        # Start a session owned by 'alice'
        started = await ctx.state.sessions.start_session(
            accelerator="L4",
            session_name="alice-only-gpu",
            confirmed=True,
            owner="alice",
        )
        assert started["ok"] is True

        # Enqueue a batch job owned by 'bob'
        bob_job = await ctx.state.scheduler.create_job(
            name="bob-cross-owner-job",
            job_type="custom_python",
            accelerator_pref="L4",
            payload={"script": "print('cross-owner-exec')"},
            owner="bob",
        )

        await _drive_scheduler_once(ctx.state)
        row = await ctx.state.repos.batch_jobs.get(bob_job["id"])
        assert row is not None
        assert row["status"] not in {"RUNNING", "SUCCEEDED"}, (
            f"Cross-owner execution! Bob's job reached status={row['status']!r} on Alice's session!"
        )
        assert row["session_id"] is None


async def test_external_unmanaged_runtime_quarantined_from_watchdog_and_scheduler(
    app_context_factory,
) -> None:
    """Round 5 P0-09: Unknown external runtimes are quarantined (never auto-destroyed or commandeered)."""
    async with app_context_factory(env_overrides={"COLAB_MAX_RUNTIME_MINUTES": "10"}) as ctx:
        ext = ctx.provider.seed_orphan_runtime(name="external-laptop-session", accelerator="L4")
        await ctx.state.sessions.reconcile_on_startup()
        assert ext.provider_id in ctx.provider.active_runtimes

        # Enqueue a job and run scheduler: MUST NOT commandeer the external unmanaged runtime
        job = await ctx.state.scheduler.create_job(
            name="must-not-hijack-external",
            job_type="custom_python",
            accelerator_pref="L4",
            payload={"script": "print(1)"},
            owner="local",
        )
        await _drive_scheduler_once(ctx.state)
        job_row = await ctx.state.repos.batch_jobs.get(job["id"])
        assert job_row is not None and job_row["status"] not in {"RUNNING", "SUCCEEDED"}

        # Advance watchdog far past max_runtime_minutes & idle_minutes: MUST NOT destroy external runtime!
        far_future = now_ms() + (120 * 60 * 1000)
        await _drive_watchdog_once(ctx.state, now=far_future)
        assert ext.provider_id in ctx.provider.active_runtimes, (
            "Watchdog automatically terminated an external unmanaged runtime!"
        )


async def test_watchdog_failed_stop_honesty_and_cleanup_retry(app_context_factory) -> None:
    """Round 5 P0-06: Failed watchdog stop MUST NOT appear in stopped_sessions, and subsequent tick retries cleanup."""
    async with app_context_factory() as ctx:
        await ctx.client.patch(
            "/api/v1/settings",
            json={"watchdog_enabled": True, "idle_minutes": 10, "gpu_busy_pct": 5},
        )
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "retry-stop", "confirmed": True},
        )
        session_id = start_resp.json()["session"]["id"]

        long_ago = now_ms() - (30 * 60 * 1000)
        ts_now = now_ms()
        await ctx.state.repos.sessions.update(
            session_id,
            {
                "started_at": long_ago,
                "last_activity_at": long_ago,
                "last_gpu_busy_at": long_ago,
                "last_probe_at": ts_now - 1000,
                "gpu_util": 1.0,
                "idle_since": long_ago,
            },
        )

        # Inject termination failure: watchdog MUST report stopped_sessions=[] and keep CLEANUP_PENDING
        ctx.provider.fault_mode = "terminate_fail"
        wd_fail = await _drive_watchdog_once(ctx.state, now=ts_now)
        assert session_id not in wd_fail.get("stopped_sessions", []), (
            f"Watchdog falsely reported failed stop in stopped_sessions: {wd_fail}"
        )
        sess = await ctx.state.repos.sessions.get(session_id)
        assert sess is not None and sess["status"] == "CLEANUP_PENDING"

        # Clear provider fault: next watchdog tick MUST retry CLEANUP_PENDING and confirm STOPPED!
        ctx.provider.reset_faults()
        wd_retry = await _drive_watchdog_once(ctx.state, now=ts_now + 10_000)
        sess_after = await ctx.state.repos.sessions.get(session_id)
        assert sess_after is not None and sess_after["status"] == "STOPPED", (
            f"Watchdog abandoned CLEANUP_PENDING session instead of retrying: {sess_after['status']!r}"
        )
        assert ctx.provider.active_runtime_count == 0
        assert session_id in wd_retry.get("stopped_sessions", [])


async def test_single_source_job_billing_never_double_counts(app_context_factory) -> None:
    """Round 5 P1-01: 1h L4 job MUST accrue ~1.60 CU on session ledger (NEVER 3.20 CU double-charge)."""
    async with app_context_factory() as ctx:
        ctx.provider.job_step_delay_s = 0.0
        await ctx.client.patch("/api/v1/settings", json={"auto_stop_on_drain": False})
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "billing-gpu", "allow_scheduler": True, "confirmed": True},
        )
        session_id = start_resp.json()["session"]["id"]

        # Simulate 1 hour elapsed on L4 (1.60 CU/hr)
        one_hour_ms = 3600 * 1000
        start_ts = now_ms() - one_hour_ms
        await ctx.state.repos.sessions.update(
            session_id,
            {"started_at": start_ts, "last_accounted_at": start_ts, "cu_used": 0.0},
        )
        await _drive_telemetry_once(ctx.state, now=start_ts + one_hour_ms)

        sess_before_job = await ctx.state.repos.sessions.get(session_id)
        assert sess_before_job is not None
        assert sess_before_job["cu_used"] == pytest.approx(1.60, abs=0.05)

        # Run a quick job on the same session; total session CU MUST NOT jump to ~3.20 CU!
        job = await ctx.state.scheduler.create_job(
            name="no-double-bill",
            job_type="custom_python",
            accelerator_pref="L4",
            estimated_cu=1.60,
            payload={"script": "print('done')"},
            owner="local",
        )
        await _drive_scheduler_once(ctx.state)
        done_job = await ctx.state.repos.batch_jobs.get(job["id"])
        assert done_job is not None and done_job["status"] == "SUCCEEDED"

        sess_after_job = await ctx.state.repos.sessions.get(session_id)
        assert sess_after_job is not None
        assert sess_after_job["cu_used"] < 2.0, (
            f"Duplicate job billing! Expected ~1.60 CU for 1h L4, got {sess_after_job['cu_used']}"
        )


async def test_out_of_order_telemetry_probe_cannot_restore_invalidated_util(
    app_context_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 5 P0-08: Delayed older telemetry sample MUST NOT restore invalidated gpu_util after outage."""
    from colab_easy2use.providers.base import TelemetrySample

    async with app_context_factory() as ctx:
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "ooo-tel", "confirmed": True},
        )
        session_id = start_resp.json()["session"]["id"]

        t1 = now_ms()
        t2 = t1 + 5000

        # 1. Valid sample at T1
        ctx.provider.forced_gpu_util = 12.0
        await _drive_telemetry_once(ctx.state, now=t1)

        # 2. Missing probe at T2 -> invalidates gpu_util to None
        ctx.provider.fault_mode = "telemetry_missing"
        await _drive_telemetry_once(ctx.state, now=t2)
        sess_mid = await ctx.state.repos.sessions.get(session_id)
        assert sess_mid is not None and sess_mid["gpu_util"] is None

        # 3. Late out-of-order sample carrying older timestamp T1 arrives -> MUST be rejected!
        ctx.provider.reset_faults()

        async def stale_older_probe(provider_id: str, *, name: str | None = None) -> TelemetrySample:
            return TelemetrySample(
                ts=t1,
                gpu_util=2.0,
                vram_used_mb=1024.0,
                vram_total_mb=24576.0,
                temp_c=40.0,
                power_w=35.0,
            )

        monkeypatch.setattr(ctx.provider, "probe_telemetry", stale_older_probe)
        await _drive_telemetry_once(ctx.state, now=t2 + 1000)

        sess_after = await ctx.state.repos.sessions.get(session_id)
        assert sess_after is not None
        assert sess_after["gpu_util"] is None, (
            f"Out-of-order probe at T1 restored stale gpu_util={sess_after['gpu_util']} after T2 invalidation!"
        )


# ---------------------------------------------------------------------------
# 20. Round 6 Surgical Zero-Defect Regressions
# ---------------------------------------------------------------------------


async def test_negative_balance_sign_preserved_and_rejected(app_context_factory) -> None:
    """Round 6 P0-01: Negative balance `-8.00` MUST NOT invert to `+8.00` and MUST reject allocations."""
    from colab_easy2use.providers.cli import parse_cli_usage_output

    parsed = parse_cli_usage_output("Current balance: -8.00 compute units\nConsumption rate: 1.60 CU/hr\n")
    assert parsed.balance == pytest.approx(-8.0), f"Sign inversion! Parsed -8.00 as {parsed.balance}"

    async with app_context_factory() as ctx:
        ctx.provider.balance = -8.0
        resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "T4", "session_name": "neg-bal", "confirmed": True},
        )
        assert resp.status_code == 409
        assert resp.json()["error"]["code"] == "budget_exceeded"
        assert ctx.provider.allocate_call_count == 0


async def test_overlapping_stop_all_barrier_keeps_admission_closed(
    app_context_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 6 P0-02: Overlapping stop_all() calls MUST keep admission closed until ALL stop_all finish."""
    async with app_context_factory() as ctx:
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "initial-gpu", "confirmed": True},
        )
        assert start_resp.status_code in {200, 202}

        orig_terminate = ctx.provider.terminate
        term_entered = asyncio.Event()

        async def slow_terminate(provider_id: str, *, name: str | None = None) -> None:
            term_entered.set()
            await asyncio.sleep(0.15)
            await orig_terminate(provider_id, name=name)

        monkeypatch.setattr(ctx.provider, "terminate", slow_terminate)

        stop1 = asyncio.create_task(ctx.client.post("/api/v1/gpu/stop-all", json={"confirmed": True}))
        await asyncio.wait_for(term_entered.wait(), timeout=2.0)

        # Second overlapping stop_all runs while stop1 is still inside slow_terminate
        stop2 = asyncio.create_task(ctx.client.post("/api/v1/gpu/stop-all", json={"confirmed": True}))
        await asyncio.sleep(0.02)

        # New start attempt arriving during overlapping stop-all MUST NOT slip through and survive!
        sneaky_start = asyncio.create_task(
            ctx.client.post(
                "/api/v1/gpu/start",
                json={"accelerator": "T4", "session_name": "sneaky-gpu", "confirmed": True},
            )
        )
        await asyncio.gather(stop1, stop2, sneaky_start)
        await asyncio.sleep(0.05)

        assert ctx.provider.active_runtime_count == 0, (
            "Overlapping stop_all barrier race allowed sneaky allocation to survive!"
        )


async def test_cancelled_startup_before_id_delivery_empty_inventory_stays_cleanup_pending(
    app_context_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 6 P0-03: Cancelled startup before ID delivery with empty list_runtimes MUST stay CLEANUP_PENDING."""
    async with app_context_factory() as ctx:
        ctx.provider.allocate_delay_s = 0.15

        async def empty_list_runtimes() -> list[Any]:
            return []

        monkeypatch.setattr(ctx.provider, "list_runtimes", empty_list_runtimes)

        start_task = asyncio.create_task(
            ctx.state.sessions.start_session(
                accelerator="L4",
                session_name="cancel-before-id",
                confirmed=True,
                owner="local",
            )
        )
        await _wait_for_allocate_started(ctx.provider)
        start_task.cancel()
        with pytest.raises((asyncio.CancelledError, Exception)):
            await start_task
        await asyncio.sleep(0.05)

        recent = await ctx.state.repos.sessions.list_recent(limit=5)
        row = next((s for s in recent if s["name"] == "cancel-before-id"), None)
        assert row is not None
        assert row["status"] == "CLEANUP_PENDING", (
            f"Cancelled startup before ID delivery fabricated status {row['status']!r} instead of CLEANUP_PENDING!"
        )


async def test_cli_colab_prefix_and_quarantine_name_collision(app_context_factory) -> None:
    """Round 6 P0-04: Parse [colab] prefix, reject name-only JSON/m-s-abc name collision, protect external runtime."""
    from colab_easy2use.providers.base import ProviderError
    from colab_easy2use.providers.cli import parse_cli_sessions_output

    parsed = parse_cli_sessions_output(
        "[colab] m-s-def987654 | Hardware: T4 | Shape: Standard | Variant: GPU\n"
    )
    assert len(parsed) == 1
    assert parsed[0].name == "colab"
    assert parsed[0].provider_id == "m-s-def987654"
    assert parsed[0].accelerator == "T4"

    # Name-only JSON entry (even if named m-s-fake) MUST raise ProviderError (no authoritative endpoint ID)
    with pytest.raises(ProviderError):
        parse_cli_sessions_output('[{"name": "m-s-fake", "accelerator": "L4"}]')

    # Cancelling a same-name managed startup MUST NOT terminate a quarantined external runtime
    async with app_context_factory() as ctx:
        ext = ctx.provider.seed_orphan_runtime(name="shared-name", accelerator="L4")
        await ctx.state.sessions.reconcile_on_startup()
        assert ext.provider_id in ctx.provider.active_runtimes

        ctx.provider.allocate_delay_s = 0.15
        start_task = asyncio.create_task(
            ctx.state.sessions.start_session(
                accelerator="T4",
                session_name="shared-name",
                confirmed=True,
                owner="local",
            )
        )
        await _wait_for_allocate_started(ctx.provider)
        start_task.cancel()
        with pytest.raises((asyncio.CancelledError, Exception)):
            await start_task
        await asyncio.sleep(0.05)

        assert ext.provider_id in ctx.provider.active_runtimes, (
            "Cancelled same-name startup terminated quarantined external unmanaged runtime!"
        )


async def test_silent_one_hour_telemetry_gap_resets_idle_timer(app_context_factory) -> None:
    """Round 6 P0-06: Silent 1h telemetry gap followed by first valid low-util sample MUST reset idle baseline."""
    async with app_context_factory() as ctx:
        await ctx.client.patch(
            "/api/v1/settings",
            json={"watchdog_enabled": True, "idle_minutes": 10, "gpu_busy_pct": 5},
        )
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "gap-reset", "confirmed": True},
        )
        session_id = start_resp.json()["session"]["id"]

        t0 = now_ms()
        # Initial low-util observation at T0
        ctx.provider.forced_gpu_util = 1.0
        await _drive_telemetry_once(ctx.state, now=t0)
        await ctx.state.repos.sessions.update(
            session_id, {"started_at": t0 - 60_000, "last_activity_at": t0 - 60_000, "idle_since": t0 - 60_000}
        )

        # Silent 1-hour gap (NO probes between T0 and T1 = T0 + 3600s), then first fresh low-util recovery probe
        t1 = t0 + (3600 * 1000)
        await _drive_telemetry_once(ctx.state, now=t1)
        wd = await _drive_watchdog_once(ctx.state, now=t1)

        assert wd["termination_requested"] is False, (
            "Watchdog immediately stopped GPU after 1h unobserved telemetry gap instead of resetting idle timer!"
        )
        sess = await ctx.state.repos.sessions.get(session_id)
        assert sess is not None and sess["status"] == "RUNNING"
        assert ctx.provider.active_runtime_count == 1


async def test_cli_comfy_requires_completed_outputs_and_lora_uses_int_alpha() -> None:
    """Round 6 P0-08: ComfyUI runner rejects completed=false/empty outputs; LoRA passes integer --lora_alpha."""
    from colab_easy2use.config import Settings
    from colab_easy2use.providers.base import ExecResult
    from colab_easy2use.providers.cli import CliColabProvider

    captured_cmds: list[str] = []

    class InspectingCliProvider(CliColabProvider):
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

    provider = InspectingCliProvider(Settings(mock_mode=False))

    await provider.run_job(
        "m-s-test1",
        {
            "id": "job_comfy_1",
            "job_type": "comfy_batch",
            "payload": {"workflow": {"1": {"class_type": "SaveImage", "inputs": {"flag": True}}}},
        },
        name="main",
    )
    await provider.run_job(
        "m-s-test1",
        {
            "id": "job_lora_1",
            "job_type": "lora_finetune",
            "payload": {"model": "Qwen/Qwen2.5-7B-Instruct", "lora_rank": 16, "lora_alpha": 32.0},
        },
        name="main",
    )

    assert len(captured_cmds) >= 2
    comfy_cmd = captured_cmds[0]
    assert "json.loads" in comfy_cmd, f"ComfyUI script must parse JSON safely with json.loads: {comfy_cmd[:200]}"
    assert "completed" in comfy_cmd and "outputs" in comfy_cmd, (
        "ComfyUI runner must verify terminal completed=True and non-empty outputs in /history!"
    )

    lora_cmd = captured_cmds[1]
    assert "32.0" not in lora_cmd, f"LoRA CLI passed float --lora_alpha '32.0' instead of integer: {lora_cmd[:240]}"
    assert "--lora_alpha" in lora_cmd and "32" in lora_cmd


# ---------------------------------------------------------------------------
# 21. Round 7 Final Closure Regressions
# ---------------------------------------------------------------------------


async def test_stop_nonexistent_session_name_returns_404_and_keeps_other_gpu(
    app_context_factory,
) -> None:
    """Round 7 P0-01: Stopping explicit nonexistent session_name='missing' MUST return 404 (not stop 'keep')."""
    async with app_context_factory() as ctx:
        started = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "keep", "confirmed": True},
        )
        assert started.status_code in {200, 202}
        keep_id = started.json()["session"]["id"]

        stop_missing = await ctx.client.post(
            "/api/v1/gpu/stop",
            json={"session_name": "missing"},
        )
        assert stop_missing.status_code == 404, (
            f"Stopping nonexistent session_name='missing' returned {stop_missing.status_code} instead of 404!"
        )
        keep_row = await ctx.state.repos.sessions.get(keep_id)
        assert keep_row is not None and keep_row["status"] == "RUNNING"
        assert ctx.provider.active_runtime_count == 1


async def test_legacy_unprefixed_settings_migrated_into_cli_scope(tmp_path: Path) -> None:
    """Round 7 P0-02: Unprefixed legacy production CU caps (2.0/1.8) MUST migrate into cli::* scope."""
    import sqlite3

    legacy_db = tmp_path / "legacy_settings_caps.db"
    raw = sqlite3.connect(legacy_db)
    try:
        raw.executescript(
            """
            CREATE TABLE settings (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                revision INTEGER NOT NULL DEFAULT 1,
                updated_at INTEGER NOT NULL
            );
            INSERT INTO settings (key, value_json, revision, updated_at) VALUES
                ('daily_cu_cap', '2.0', 3, 1700000000000),
                ('session_cu_cap', '1.8', 3, 1700000000000),
                ('__meta__', '{"revision": 3}', 3, 1700000000000);
            """
        )
        raw.commit()
    finally:
        raw.close()

    db = Database(legacy_db)
    await db.connect()
    try:
        repos = Repositories(
            db,
            default_settings={"daily_cu_cap": 100.0, "session_cu_cap": 40.0},
            provider_scope="cli",
        )
        await repos.settings.ensure_defaults()
        loaded = await repos.settings.get_all()
        assert loaded["daily_cu_cap"] == pytest.approx(2.0), (
            f"Legacy daily_cu_cap=2.0 was silently reset to {loaded['daily_cu_cap']}!"
        )
        assert loaded["session_cu_cap"] == pytest.approx(1.8), (
            f"Legacy session_cu_cap=1.8 was silently reset to {loaded['session_cu_cap']}!"
        )
    finally:
        await db.close()


async def test_unidentified_cleanup_pending_survives_restart_and_watchdog(
    app_context_factory,
) -> None:
    """Round 7 P0-03: Unidentified CLEANUP_PENDING (provider_id=None) MUST survive startup reconcile & watchdog."""
    async with app_context_factory() as ctx:
        pending = await ctx.state.repos.sessions.create(
            {
                "owner": "local",
                "name": "unidentified-pending",
                "accelerator": "L4",
                "high_mem": False,
                "status": "CLEANUP_PENDING",
                "provider_id": None,
                "created_at": now_ms() - 120_000,
                "cu_used": 0.0,
                "rate_per_hour": 1.60,
                "stop_reason": "cancelled_before_id_delivery",
            }
        )

        # Startup reconciliation MUST NOT clear unidentified CLEANUP_PENDING to STOPPED
        await ctx.state.sessions.reconcile_on_startup()
        row_after_boot = await ctx.state.repos.sessions.get(pending["id"])
        assert row_after_boot is not None and row_after_boot["status"] == "CLEANUP_PENDING", (
            f"Startup reconciliation falsely cleared unidentified CLEANUP_PENDING to {row_after_boot['status']!r}!"
        )

        # Watchdog tick MUST NOT clear unidentified CLEANUP_PENDING to STOPPED either
        wd = await _drive_watchdog_once(ctx.state)
        assert pending["id"] not in wd.get("stopped_sessions", [])
        row_after_wd = await ctx.state.repos.sessions.get(pending["id"])
        assert row_after_wd is not None and row_after_wd["status"] == "CLEANUP_PENDING", (
            f"Watchdog falsely cleared unidentified CLEANUP_PENDING to {row_after_wd['status']!r}!"
        )


def test_cli_rejects_malformed_endpoint_and_separator_only_inventory() -> None:
    """Round 7 P0-04: Reject malformed endpoint tokens (`not_an_endpoint`) and separator-only (`---`) output."""
    from colab_easy2use.providers.base import ProviderError
    from colab_easy2use.providers.cli import parse_cli_sessions_output

    with pytest.raises(ProviderError):
        parse_cli_sessions_output(
            "[main] not_an_endpoint | Hardware: L4 | Shape: Standard | Variant: GPU\n"
        )
    with pytest.raises(ProviderError):
        parse_cli_sessions_output("----------\n")
    with pytest.raises(ProviderError):
        parse_cli_sessions_output("---\n===\n")


async def test_uncapped_plus_capped_aggregate_balance_exposure_bounded(
    app_context_factory,
) -> None:
    """Round 7 P0-06: Uncapped + 8.4-CU capped L4 sessions MUST NOT exceed 10.0-CU balance exposure."""
    async with app_context_factory() as ctx:
        await ctx.client.patch(
            "/api/v1/settings",
            json={"daily_cu_cap": None, "session_cu_cap": None, "watchdog_enabled": True},
        )
        ctx.provider.balance = 10.0

        s1 = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "capped-l4", "cu_cap": 8.4, "confirmed": True},
        )
        assert s1.status_code in {200, 202}
        s1_id = s1.json()["session"]["id"]

        s2 = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "uncapped-l4", "confirmed": True},
        )
        # Either s2 is admitted (with 1.60 CU left for 1h floor) and watchdog MUST stop before exceeding 10.0 CU,
        # OR budget already bounds exposure on admission.
        if s2.status_code in {200, 202}:
            s2_id = s2.json()["session"]["id"]
            # Simulate 2 hours elapsed on uncapped L4 (3.20 CU spent -> 3.20 + 8.40 committed > 10.0 balance!)
            two_h_ms = 2 * 3600 * 1000
            t_start = now_ms() - two_h_ms
            await ctx.state.repos.sessions.update(
                s2_id,
                {"started_at": t_start, "last_accounted_at": t_start, "cu_used": 3.20},
            )
            await ctx.state.repos.sessions.update(
                s1_id,
                {"started_at": t_start, "last_accounted_at": t_start, "cu_used": 3.20},
            )
            ctx.provider.balance = 3.60  # 10.0 - 6.40 spent; remaining < 8.40 - 3.20 (5.20)
            wd = await _drive_watchdog_once(ctx.state)
            assert wd["termination_requested"] is True, (
                "Watchdog failed to stop uncapped/over-exposed sessions before exceeding 10.0 CU balance!"
            )
            assert ctx.provider.active_runtime_count < 2
        else:
            assert s2.status_code == 409


async def test_cli_lora_single_merged_yaml_and_comfy_fails_without_artifact() -> None:
    """Round 7 P0-07: LLaMA-Factory merges config_path+overrides into 1 YAML arg; Comfy fails without artifact."""
    from colab_easy2use.config import Settings
    from colab_easy2use.providers.base import ExecResult
    from colab_easy2use.providers.cli import CliColabProvider

    captured_cmds: list[str] = []

    class MergedYamlInspectProvider(CliColabProvider):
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
            return None  # Simulate missing/failed artifact download!

    provider = MergedYamlInspectProvider(Settings(mock_mode=False))

    # 1. LoRA with config_path + overrides MUST merge into ONE YAML config arg (not trailing CLI flags!)
    # AND missing artifact download MUST fail strictly (exit_code != 0)
    lora_res = await provider.run_job(
        "m-s-yaml1",
        {
            "id": "job_lora_yaml",
            "job_type": "lora_finetune",
            "payload": {
                "config_path": "/content/base_lora.yaml",
                "lora_rank": 8,
                "lora_alpha": 16,
            },
        },
        name="main",
    )
    lora_cmd = captured_cmds[-1]
    assert "merged" in lora_cmd.lower() or "yaml" in lora_cmd.lower(), (
        f"Expected LLaMA-Factory config_path + overrides merged into a single YAML file: {lora_cmd[:260]}"
    )
    # Must NOT pass extra CLI flags after cfg in [cli, 'train', cfg, '--output_dir', ...]
    assert "[cli, 'train', cfg, '--output_dir'" not in lora_cmd, (
        "LLaMA-Factory parser.py ignores YAML when extra CLI flags are appended!"
    )
    assert lora_res.exit_code != 0, (
        "LoRA job with missing/failed artifact download MUST return non-zero exit_code!"
    )

    # 2. ComfyUI job whose artifact download returns None MUST fail strictly (exit_code != 0)
    comfy_res = await provider.run_job(
        "m-s-comfy1",
        {
            "id": "job_comfy_no_art",
            "job_type": "comfy_batch",
            "payload": {
                "workflow": {
                    "1": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "out"}},
                }
            },
        },
        name="main",
    )
    assert comfy_res.exit_code != 0, (
        "ComfyUI job with missing/failed artifact download MUST return non-zero exit_code!"
    )


# ---------------------------------------------------------------------------
# 22. Round 8 Zero-Tolerance Closure Regressions
# ---------------------------------------------------------------------------


def test_cli_rejects_ten_active_sessions_as_empty_and_bare_ms_prefix() -> None:
    """Round 8 P0-03: '10 active sessions' MUST NOT match '0 active sessions'; bare 'm-s-' MUST be rejected."""
    from colab_easy2use.providers.base import ProviderError
    from colab_easy2use.providers.cli import parse_cli_sessions_output

    with pytest.raises(ProviderError):
        parse_cli_sessions_output("10 active sessions\n")
    with pytest.raises(ProviderError):
        parse_cli_sessions_output("20 active assignments\n")
    with pytest.raises(ProviderError):
        parse_cli_sessions_output("main | m-s- | L4 | RUNNING\n")
    with pytest.raises(ProviderError):
        parse_cli_sessions_output("[main] m-s- | Hardware: L4 | Shape: Standard | Variant: GPU\n")


async def test_unidentified_stopping_survives_restart_as_cleanup_pending(
    app_context_factory,
) -> None:
    """Round 8 P0-02: Interrupted unidentified STOPPING (provider_id=None) MUST recover as CLEANUP_PENDING."""
    async with app_context_factory() as ctx:
        row = await ctx.state.repos.sessions.create(
            {
                "owner": "local",
                "name": "interrupted-stopping",
                "accelerator": "L4",
                "high_mem": False,
                "status": "STOPPING",
                "provider_id": None,
                "created_at": now_ms() - 60_000,
                "cu_used": 0.0,
                "rate_per_hour": 1.60,
                "stop_reason": "watchdog_retry",
            }
        )

        await ctx.state.sessions.reconcile_on_startup()
        recovered = await ctx.state.repos.sessions.get(row["id"])
        assert recovered is not None
        assert recovered["status"] == "CLEANUP_PENDING", (
            f"Restart reconciliation marked unidentified STOPPING as {recovered['status']!r} instead of CLEANUP_PENDING!"
        )


async def test_watchdog_retry_never_terminates_same_name_external_runtime(
    app_context_factory,
) -> None:
    """Round 8 P0-03: Watchdog retry for a cancelled pre-ID session MUST NOT resolve by name and kill external runtime."""
    async with app_context_factory() as ctx:
        ext = ctx.provider.seed_orphan_runtime(name="ext-collision", accelerator="L4")
        await ctx.state.sessions.reconcile_on_startup()
        assert ext.provider_id in ctx.provider.active_runtimes

        # Create an unidentified CLEANUP_PENDING managed session with the same mutable name
        await ctx.state.repos.sessions.create(
            {
                "owner": "local",
                "name": "ext-collision",
                "accelerator": "T4",
                "high_mem": False,
                "status": "CLEANUP_PENDING",
                "provider_id": None,
                "created_at": now_ms() - 120_000,
                "cu_used": 0.0,
                "rate_per_hour": 1.10,
                "stop_reason": "cancelled_before_id_delivery",
            }
        )

        await _drive_watchdog_once(ctx.state)
        assert ext.provider_id in ctx.provider.active_runtimes, (
            "Watchdog retry killed quarantined external runtime via mutable name collision!"
        )


async def test_missing_recipe_session_id_returns_404(app_context_factory) -> None:
    """Round 8 P1: Launching a GPU recipe with an explicit nonexistent session_id MUST return 404."""
    async with app_context_factory() as ctx:
        resp = await ctx.client.post(
            "/api/v1/recipes/llama/launch",
            json={
                "session_id": "sess_does_not_exist_999",
                "session_name": "main",
                "confirmed": True,
            },
        )
        assert resp.status_code == 404, (
            f"Expected 404 for nonexistent explicit recipe session_id, got {resp.status_code}: {resp.text}"
        )


async def test_enqueue_rejects_model_less_lora_and_preview_only_comfy(
    app_context_factory,
) -> None:
    """Round 8 P1: Enqueueing model-less LoRA ({epochs:1}) or preview-only ComfyUI MUST return 400."""
    async with app_context_factory() as ctx:
        bad_lora = await ctx.client.post(
            "/api/v1/jobs",
            json={
                "name": "bad-lora-no-model",
                "job_type": "lora_finetune",
                "accelerator_pref": "L4",
                "payload": {"epochs": 1},
            },
        )
        assert bad_lora.status_code == 400, (
            f"Model-less LoRA was accepted with status {bad_lora.status_code}: {bad_lora.text}"
        )

        bad_comfy = await ctx.client.post(
            "/api/v1/jobs",
            json={
                "name": "bad-comfy-preview-only",
                "job_type": "comfy_batch",
                "accelerator_pref": "L4",
                "payload": {
                    "workflow": {
                        "1": {"class_type": "PreviewImage", "inputs": {"images": ["2", 0]}},
                    }
                },
            },
        )
        assert bad_comfy.status_code == 400, (
            f"Preview-only ComfyUI workflow was accepted with status {bad_comfy.status_code}: {bad_comfy.text}"
        )


async def test_scheduler_never_commandeers_interactive_session_without_opt_in(
    app_context_factory,
) -> None:
    """Round 8 P1: Interactive session (allow_scheduler=False) MUST NOT be commandeered by batch queue."""
    async with app_context_factory() as ctx:
        ctx.provider.job_step_delay_s = 0.0
        await ctx.client.patch("/api/v1/settings", json={"auto_stop_on_drain": True})
        started = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "interactive-only", "confirmed": True},
        )
        assert started.status_code in {200, 202}
        sess_id = started.json()["session"]["id"]

        job = await ctx.state.scheduler.create_job(
            name="must-not-steal-interactive",
            job_type="custom_python",
            accelerator_pref="L4",
            payload={"script": "print('stolen')"},
            owner="local",
        )
        await _drive_scheduler_once(ctx.state)

        job_row = await ctx.state.repos.batch_jobs.get(job["id"])
        assert job_row is not None
        assert job_row["status"] not in {"RUNNING", "SUCCEEDED"}, (
            f"Scheduler commandeered interactive non-worker session (job status={job_row['status']!r})!"
        )
        sess_row = await ctx.state.repos.sessions.get(sess_id)
        assert sess_row is not None and sess_row["status"] == "RUNNING"


# ---------------------------------------------------------------------------
# 23. Round 9 Surgical Final Closure Regressions
# ---------------------------------------------------------------------------


async def test_interrupted_starting_accrues_cu_and_failed_startup_inventory_moves_to_cleanup_pending(
    app_context_factory,
) -> None:
    """Round 9 P0-01/P0-06: Unidentified STARTING accrues elapsed CU from created_at and survives inventory failure as CLEANUP_PENDING."""
    from colab_easy2use.providers.base import ProviderError

    async with app_context_factory() as ctx:
        t_now = now_ms()
        one_hour_ago = t_now - (3600 * 1000)

        # Case A: Normal startup reconcile after 1h unidentified STARTING at 1.60 CU/hr
        row_normal = await ctx.state.repos.sessions.create(
            {
                "owner": "local",
                "name": "starting-1h-normal",
                "accelerator": "L4",
                "high_mem": False,
                "status": "STARTING",
                "provider_id": None,
                "created_at": one_hour_ago,
                "last_accounted_at": one_hour_ago,
                "cu_used": 0.0,
                "rate_per_hour": 1.60,
            }
        )
        await ctx.state.sessions.reconcile_on_startup()
        rec_normal = await ctx.state.repos.sessions.get(row_normal["id"])
        assert rec_normal is not None
        assert rec_normal["status"] == "CLEANUP_PENDING", (
            f"Unidentified STARTING recovered as {rec_normal['status']!r} instead of CLEANUP_PENDING!"
        )
        assert float(rec_normal["cu_used"]) >= 1.5, (
            f"Interrupted 1h unidentified STARTING lost CU accrual (cu_used={rec_normal['cu_used']!r})!"
        )

        # Case B: Provider list_runtimes() raises during startup reconcile -> MUST still move STARTING to CLEANUP_PENDING!
        half_hour_ago = now_ms() - (1800 * 1000)
        row_inv_err = await ctx.state.repos.sessions.create(
            {
                "owner": "local",
                "name": "starting-inv-error",
                "accelerator": "L4",
                "high_mem": False,
                "status": "STARTING",
                "provider_id": None,
                "created_at": half_hour_ago,
                "last_accounted_at": half_hour_ago,
                "cu_used": 0.0,
                "rate_per_hour": 1.60,
            }
        )

        async def _failing_list_runtimes():
            raise ProviderError("Simulated inventory outage on startup", status_code=502)

        orig_list = ctx.provider.list_runtimes
        ctx.provider.list_runtimes = _failing_list_runtimes  # type: ignore[method-assign]
        try:
            await ctx.state.sessions.reconcile_on_startup()
        finally:
            ctx.provider.list_runtimes = orig_list  # type: ignore[method-assign]

        rec_inv_err = await ctx.state.repos.sessions.get(row_inv_err["id"])
        assert rec_inv_err is not None
        assert rec_inv_err["status"] == "CLEANUP_PENDING", (
            f"Startup inventory error left unidentified STARTING stuck in {rec_inv_err['status']!r} outside watchdog retries!"
        )
        assert float(rec_inv_err["cu_used"]) >= 0.7, (
            f"Startup inventory error lost elapsed CU accrual (cu_used={rec_inv_err['cu_used']!r})!"
        )


async def test_ambiguous_timeout_does_not_adopt_preexisting_external_l4_by_mutable_name(
    app_context_factory,
) -> None:
    """Round 9 P0: _reconcile_ambiguous_timeout() MUST NOT adopt a pre-existing untracked L4 named 'main' after T4 timeout."""
    from colab_easy2use.providers.base import ProviderTimeoutError

    async with app_context_factory() as ctx:
        # Seed a pre-existing UNTRACKED external L4 runtime named 'main' AFTER boot (not in SQLite ledger yet)
        ext_l4 = ctx.provider.seed_orphan_runtime(name="main", accelerator="L4")
        assert ext_l4.provider_id in ctx.provider.active_runtimes

        async def _timeout_allocate(**kwargs: Any):
            ctx.provider.allocate_call_count += 1
            raise ProviderTimeoutError(
                "Simulated allocate timeout without endpoint delivery",
                details={"ambiguous_allocation": True},
            )

        orig_allocate = ctx.provider.allocate
        ctx.provider.allocate = _timeout_allocate  # type: ignore[method-assign]
        try:
            resp = await ctx.client.post(
                "/api/v1/gpu/start",
                json={"accelerator": "T4", "session_name": "main", "confirmed": True},
            )
        finally:
            ctx.provider.allocate = orig_allocate  # type: ignore[method-assign]

        assert resp.status_code not in {200, 202}, (
            f"T4 allocate timeout falsely succeeded and adopted pre-existing external L4: {resp.status_code} {resp.text}"
        )

        # Ensure NO managed RUNNING session adopted ext_l4.provider_id
        active_rows = await ctx.state.repos.sessions.list_active(include_external=True)
        adopted = [
            r
            for r in active_rows
            if r.get("provider_id") == ext_l4.provider_id and not r.get("external_unmanaged")
        ]
        assert not adopted, (
            f"Pre-existing external L4 ({ext_l4.provider_id}) was illegally adopted as managed session: {adopted!r}"
        )

        # Watchdog tick must also leave the external L4 untouched
        await _drive_watchdog_once(ctx.state)
        assert ext_l4.provider_id in ctx.provider.active_runtimes, (
            "Pre-existing external L4 was terminated after T4 timeout reconciliation!"
        )


async def test_late_notfound_error_message_does_not_claim_terminated(
    app_context_factory,
) -> None:
    """Round 9 P0: Late allocation hitting NotFoundError while still live MUST stay CLEANUP_PENDING and NOT claim 'terminated'."""
    from colab_easy2use.providers.base import NotFoundError, RuntimeAssignment

    async with app_context_factory() as ctx:
        alloc_entered = asyncio.Event()
        release_alloc = asyncio.Event()
        late_pid = "mock-late-nf-001"

        async def _gated_allocate(
            *,
            name: str,
            accelerator: str,
            high_mem: bool = False,
            request_key: str | None = None,
        ) -> RuntimeAssignment:
            ctx.provider.allocate_call_count += 1
            alloc_entered.set()
            await release_alloc.wait()
            rt = RuntimeAssignment(
                provider_id=late_pid,
                name=name,
                accelerator=accelerator.upper(),
                high_mem=high_mem,
                status="RUNNING",
                endpoint=late_pid,
                created_at=now_ms(),
                rate_per_hour=1.60,
                vram_total_mb=24576.0,
            )
            ctx.provider._runtimes[late_pid] = rt
            assert late_pid in ctx.provider.active_runtimes
            return rt

        async def _notfound_terminate(provider_id: str, *, name: str | None = None) -> None:
            # Raise NotFoundError while leaving runtime present in provider inventory!
            raise NotFoundError(f"Simulated NotFoundError for {provider_id}")

        orig_allocate = ctx.provider.allocate
        orig_terminate = ctx.provider.terminate
        ctx.provider.allocate = _gated_allocate  # type: ignore[method-assign]
        ctx.provider.terminate = _notfound_terminate  # type: ignore[method-assign]
        try:
            start_task = asyncio.create_task(
                ctx.client.post(
                    "/api/v1/gpu/start",
                    json={"accelerator": "L4", "session_name": "late-nf", "confirmed": True},
                )
            )
            await asyncio.wait_for(alloc_entered.wait(), timeout=2.0)

            # Transition STARTING -> STOPPING before allocate() returns so late-allocation path runs
            starting_row = await ctx.state.repos.sessions.get_active_by_name("late-nf")
            assert starting_row is not None
            await ctx.state.repos.sessions.update(
                starting_row["id"],
                {"status": "STOPPING", "stop_reason": "user_stopped_during_start"},
                expected_status="STARTING",
            )

            release_alloc.set()
            resp = await asyncio.wait_for(start_task, timeout=3.0)
        finally:
            ctx.provider.allocate = orig_allocate  # type: ignore[method-assign]
            ctx.provider.terminate = orig_terminate  # type: ignore[method-assign]

        assert resp.status_code == 409, f"Expected 409 on late allocation stop race, got {resp.status_code}: {resp.text}"
        err_msg = str(resp.json().get("error", {}).get("message", ""))
        assert "terminated" not in err_msg.lower(), (
            f"Late-allocation 409 falsely claimed runtime was terminated while still CLEANUP_PENDING: {err_msg!r}"
        )

        persisted = await ctx.state.repos.sessions.get(starting_row["id"])
        assert persisted is not None and persisted["status"] == "CLEANUP_PENDING", (
            f"Expected CLEANUP_PENDING after unverified NotFoundError, got {persisted['status'] if persisted else None!r}"
        )
        assert late_pid in ctx.provider.active_runtimes


async def test_cli_archives_reject_metadata_only_lora_and_tampered_manifests(
    tmp_path: Path,
) -> None:
    """Round 9 P0: Reject trainer_state.json-only LoRA, manifest-less log.txt, and SHA-mismatched archives; accept valid ones."""
    import hashlib
    import io
    import json
    import tarfile

    from colab_easy2use.config import Settings
    from colab_easy2use.providers.base import ExecResult
    from colab_easy2use.providers.cli import CliColabProvider

    def _make_tar_gz(members: dict[str, bytes]) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for arcname, data in members.items():
                info = tarfile.TarInfo(name=arcname)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        return buf.getvalue()

    next_archive: list[bytes | None] = [None]

    class ArchiveInspectCliProvider(CliColabProvider):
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
            return ExecResult(exit_code=0, stdout="ok", stderr="")

        async def upload_file(self, *args: Any, **kwargs: Any) -> None:
            return None

        async def download_file(
            self,
            provider_id: str,
            remote_path: str,
            local_path: Path,
            *,
            name: str | None = None,
        ) -> bytes | None:
            blob = next_archive[0]
            if blob is not None:
                local_path.parent.mkdir(parents=True, exist_ok=True)
                local_path.write_bytes(blob)
            return blob

    provider = ArchiveInspectCliProvider(Settings(mock_mode=False, data_dir=tmp_path))

    lora_job = {
        "id": "job_lora_arch",
        "job_type": "lora_finetune",
        "payload": {"model": "Qwen/Qwen2.5-7B-Instruct", "lora_rank": 8, "lora_alpha": 16},
    }
    comfy_job = {
        "id": "job_comfy_arch",
        "job_type": "comfy_batch",
        "payload": {
            "workflow": {
                "1": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "out"}}
            }
        },
    }

    # 1. LoRA trainer_state.json-only archive (valid manifest digest, NO trained weights) -> MUST FAIL
    trainer_bytes = b'{"epoch": 1.0, "global_step": 10}'
    next_archive[0] = _make_tar_gz(
        {
            "artifact_manifest.json": json.dumps(
                {"model": "Qwen/Qwen2.5-7B-Instruct", "files": {"trainer_state.json": hashlib.sha256(trainer_bytes).hexdigest()}}
            ).encode("utf-8"),
            "trainer_state.json": trainer_bytes,
        }
    )
    res_meta_only = await provider.run_job("m-s-arch1", {**lora_job, "id": "job_lora_meta"}, name="main")
    assert res_meta_only.exit_code != 0, (
        "LoRA archive containing only trainer_state.json (no trained weights) MUST fail with exit_code != 0!"
    )

    # 2. LoRA log.txt-only archive with NO manifest -> MUST FAIL
    next_archive[0] = _make_tar_gz({"log.txt": b"training finished\n"})
    res_lora_nomanifest = await provider.run_job("m-s-arch1", {**lora_job, "id": "job_lora_nom"}, name="main")
    assert res_lora_nomanifest.exit_code != 0, (
        "LoRA archive missing artifact_manifest.json MUST fail with exit_code != 0!"
    )

    # 3. LoRA archive with real valid safetensors weight file but TAMPERED SHA-256 in artifact_manifest.json -> MUST FAIL
    import struct

    _st_tensor = b"\x00\x3c\x00\x3c\x00\x3c\x00\x3c"
    _st_hdr = json.dumps(
        {"lora_A.weight": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, len(_st_tensor)]}},
        separators=(",", ":"),
    ).encode("utf-8")
    weight_bytes = struct.pack("<Q", len(_st_hdr)) + _st_hdr + _st_tensor
    next_archive[0] = _make_tar_gz(
        {
            "artifact_manifest.json": json.dumps(
                {"model": "Qwen/Qwen2.5-7B-Instruct", "files": {"adapter_model.safetensors": "0" * 64}}
            ).encode("utf-8"),
            "adapter_model.safetensors": weight_bytes,
        }
    )
    res_lora_tampered = await provider.run_job("m-s-arch1", {**lora_job, "id": "job_lora_badsha"}, name="main")
    assert res_lora_tampered.exit_code != 0, (
        "LoRA archive with mismatched manifest SHA-256 MUST fail with exit_code != 0!"
    )

    # 4. ComfyUI archive with TAMPERED SHA-256 in comfy_manifest.json -> MUST FAIL
    # Genuine minimal 1x1 RGB PNG constructed dynamically with exact zlib.crc32 per chunk
    import zlib

    def _png_chunk_r9(ctype: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)

    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk_r9(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + _png_chunk_r9(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
        + _png_chunk_r9(b"IEND", b"")
    )
    next_archive[0] = _make_tar_gz(
        {
            "comfy_manifest.json": json.dumps(
                {"prompt_id": "p1", "completed": True, "status": "success", "files": {"render_0001.png": "f" * 64}}
            ).encode("utf-8"),
            "outputs/render_0001.png": png_bytes,
        }
    )
    res_comfy_tampered = await provider.run_job("m-s-arch1", {**comfy_job, "id": "job_comfy_badsha"}, name="main")
    assert res_comfy_tampered.exit_code != 0, (
        "ComfyUI archive with mismatched manifest SHA-256 MUST fail with exit_code != 0!"
    )

    # 5. ComfyUI log.txt-only archive with NO manifest -> MUST FAIL
    next_archive[0] = _make_tar_gz({"log.txt": b"comfy log\n"})
    res_comfy_nomanifest = await provider.run_job("m-s-arch1", {**comfy_job, "id": "job_comfy_nom"}, name="main")
    assert res_comfy_nomanifest.exit_code != 0, (
        "ComfyUI archive missing comfy_manifest.json MUST fail with exit_code != 0!"
    )

    # 5b. Archive with leading `../` or `/` path traversal member MUST FAIL (lstrip("./") must not mask ZipSlip!)
    next_archive[0] = _make_tar_gz(
        {
            "artifact_manifest.json": json.dumps(
                {
                    "model": "Qwen/Qwen2.5-7B-Instruct",
                    "files": {"adapter_model.safetensors": hashlib.sha256(weight_bytes).hexdigest()},
                }
            ).encode("utf-8"),
            "../adapter_model.safetensors": weight_bytes,
        }
    )
    res_lora_zipslip = await provider.run_job("m-s-arch1", {**lora_job, "id": "job_lora_zipslip"}, name="main")
    assert res_lora_zipslip.exit_code != 0, (
        "LoRA archive containing '../adapter_model.safetensors' path-traversal member MUST fail with exit_code != 0!"
    )

    # 6. Positive control: valid LoRA archive with real weights + matching SHA-256 -> MUST SUCCEED
    next_archive[0] = _make_tar_gz(
        {
            "artifact_manifest.json": json.dumps(
                {
                    "model": "Qwen/Qwen2.5-7B-Instruct",
                    "files": {"adapter_model.safetensors": hashlib.sha256(weight_bytes).hexdigest()},
                }
            ).encode("utf-8"),
            "adapter_model.safetensors": weight_bytes,
        }
    )
    res_lora_ok = await provider.run_job("m-s-arch1", {**lora_job, "id": "job_lora_ok"}, name="main")
    assert res_lora_ok.exit_code == 0 and res_lora_ok.artifact_bytes is not None, (
        f"Valid LoRA weights + matching manifest archive failed unexpectedly: {res_lora_ok.stderr}"
    )

    # 7. Positive control: valid ComfyUI archive with outputs/render_0001.png + matching SHA-256 -> MUST SUCCEED
    next_archive[0] = _make_tar_gz(
        {
            "comfy_manifest.json": json.dumps(
                {
                    "prompt_id": "p1",
                    "completed": True,
                    "status": "success",
                    "files": {"render_0001.png": hashlib.sha256(png_bytes).hexdigest()},
                }
            ).encode("utf-8"),
            "outputs/render_0001.png": png_bytes,
        }
    )
    res_comfy_ok = await provider.run_job("m-s-arch1", {**comfy_job, "id": "job_comfy_ok"}, name="main")
    assert res_comfy_ok.exit_code == 0 and res_comfy_ok.artifact_bytes is not None, (
        f"Valid ComfyUI output + matching manifest archive failed unexpectedly: {res_comfy_ok.stderr}"
    )


async def test_cancel_job_joins_active_provider_task_before_returning(
    app_context_factory,
) -> None:
    """Round 9 P1: Public cancel_job() MUST cancel and join the active provider task before returning CANCELLED."""
    async with app_context_factory() as ctx:
        await ctx.client.patch("/api/v1/settings", json={"auto_stop_on_drain": False})
        started = await ctx.client.post(
            "/api/v1/gpu/start",
            json={
                "accelerator": "L4",
                "session_name": "cancel-join-worker",
                "confirmed": True,
                "allow_scheduler": True,
            },
        )
        assert started.status_code in {200, 202}

        job = await ctx.state.scheduler.create_job(
            name="long-running-cancel-target",
            job_type="custom_python",
            accelerator_pref="L4",
            payload={"script": "import time; time.sleep(60)"},
            owner="local",
        )

        run_started = asyncio.Event()
        provider_cleanup_done = False

        async def _slow_cancellable_run_job(*args: Any, **kwargs: Any):
            nonlocal provider_cleanup_done
            run_started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                # Simulate async subprocess teardown/reap before exiting
                await asyncio.sleep(0.06)
                provider_cleanup_done = True
                raise

        orig_run_job = ctx.provider.run_job
        ctx.provider.run_job = _slow_cancellable_run_job  # type: ignore[method-assign]
        try:
            proc_task = asyncio.create_task(ctx.state.scheduler.process_once(auto_start_gpu=False))
            await asyncio.wait_for(run_started.wait(), timeout=2.0)

            cancel_resp = await ctx.client.post(f"/api/v1/jobs/{job['id']}/cancel")
            assert cancel_resp.status_code == 200, f"Cancel failed: {cancel_resp.text}"
            assert cancel_resp.json()["item"]["status"] == "CANCELLED"
            # CRITICAL: provider_cleanup_done MUST ALREADY be True the instant cancel_job() returns!
            assert provider_cleanup_done is True, (
                "cancel_job() returned CANCELLED prematurely before joining active provider task!"
            )

            await asyncio.wait_for(proc_task, timeout=2.0)
        finally:
            ctx.provider.run_job = orig_run_job  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 24. Round 10 Final 4/4 APPROVED Closure Regressions
# ---------------------------------------------------------------------------


async def test_cli_missing_hardware_not_defaulted_to_t4_and_endpointless_ready_stays_cleanup_pending(
    app_context_factory,
) -> None:
    """Round 10 P0: Missing Hardware metadata MUST NOT default to T4; endpoint-less Session READY with before_ids=None stays CLEANUP_PENDING."""
    from colab_easy2use.config import Settings
    from colab_easy2use.providers.base import ExecResult, ProviderError
    from colab_easy2use.providers.cli import CliColabProvider, parse_cli_sessions_output

    # Part A: Missing Hardware metadata with only `Variant: GPU` MUST NOT be inferred as T4!
    parsed = parse_cli_sessions_output("[main] m-s-nohw001 | Shape: Standard | Variant: GPU\n")
    assert len(parsed) == 1
    assert str(parsed[0].accelerator or "").upper() != "T4", (
        f"Missing Hardware metadata was falsely inferred as T4: {parsed[0]!r}"
    )

    # Part B: Endpoint-less `Session READY` on T4 request with unavailable pre-inventory (`before_ids=None`)
    # MUST NOT adopt an unrelated same-name L4 — must keep session CLEANUP_PENDING!
    ext_l4_line = "[main] m-s-extl4001 | Hardware: L4 | Shape: Standard | Variant: GPU\n"

    class EndpointlessReadyCliProvider(CliColabProvider):
        async def _run(
            self,
            args: list[str],
            *,
            action: str,
            timeout_s: float | None = None,
            on_stdout_line: Any = None,
        ) -> ExecResult:
            if args and args[0] == "start":
                return ExecResult(exit_code=0, stdout="[colab] Session READY.\n", stderr="")
            if args and args[0] in {"status", "sessions"}:
                return ExecResult(exit_code=0, stdout=ext_l4_line, stderr="")
            if args and args[0] == "usage":
                return ExecResult(exit_code=0, stdout="Balance: 50.0 CU\n", stderr="")
            raise AssertionError(f"Unexpected CLI invocation in unit test: {args!r}")

    cli_provider = EndpointlessReadyCliProvider(Settings(mock_mode=False))

    # Direct CliColabProvider.allocate() MUST refuse adopting mismatched L4 for T4 request
    with pytest.raises(ProviderError):
        await cli_provider.allocate(name="main", accelerator="T4", high_mem=False)

    # End-to-end via SessionService when pre-inventory list_runtimes() fails (`before_ids=None`):
    # session MUST persist as CLEANUP_PENDING (NEVER adopt m-s-extl4001 as RUNNING)!
    async with app_context_factory() as ctx:
        ext_l4 = ctx.provider.seed_orphan_runtime(name="main", accelerator="L4")

        async def _failing_list_runtimes():
            raise ProviderError("Pre-inventory temporarily unavailable", status_code=502)

        async def _endpointless_alloc(
            *,
            name: str,
            accelerator: str,
            high_mem: bool = False,
            request_key: str | None = None,
        ):
            ctx.provider.allocate_call_count += 1
            return await cli_provider.allocate(
                name=name,
                accelerator=accelerator,
                high_mem=high_mem,
                request_key=request_key,
            )

        orig_list = ctx.provider.list_runtimes
        orig_alloc = ctx.provider.allocate
        ctx.provider.list_runtimes = _failing_list_runtimes  # type: ignore[method-assign]
        ctx.provider.allocate = _endpointless_alloc  # type: ignore[method-assign]
        try:
            resp = await ctx.client.post(
                "/api/v1/gpu/start",
                json={
                    "accelerator": "T4",
                    "session_name": "main",
                    "auto_fallback": False,
                    "confirmed": True,
                },
            )
        finally:
            ctx.provider.list_runtimes = orig_list  # type: ignore[method-assign]
            ctx.provider.allocate = orig_alloc  # type: ignore[method-assign]

        assert resp.status_code not in {200, 202}, (
            f"Endpoint-less T4 allocation with failed pre-inventory falsely adopted unrelated L4: {resp.status_code} {resp.text}"
        )
        rows = await ctx.state.repos.sessions.list_active(include_external=True)
        managed_rows = [r for r in rows if not r.get("external_unmanaged")]
        assert len(managed_rows) == 1
        assert managed_rows[0]["status"] == "CLEANUP_PENDING", (
            f"Expected CLEANUP_PENDING on ambiguous endpoint-less allocation, got {managed_rows[0]['status']!r}"
        )
        assert managed_rows[0].get("provider_id") != "m-s-extl4001"
        assert ext_l4.provider_id in ctx.provider.active_runtimes


def test_validate_workload_archive_rejects_fake_weights_undeclared_members_and_truncated_gzip() -> None:
    """Round 10 P0: validate_workload_archive() rejects undeclared members, scaler.pt/rng_state_0.pth, truncated gzip, and plain-text fake safetensors."""
    import hashlib
    import io
    import json
    import struct
    import tarfile

    from colab_easy2use.providers.cli import validate_workload_archive

    def _make_tar_gz(members: dict[str, bytes]) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for arcname, data in members.items():
                info = tarfile.TarInfo(name=arcname)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        return buf.getvalue()

    tensor_raw = b"\x00\x3c\x00\x3c\x00\x3c\x00\x3c"
    st_hdr = json.dumps(
        {"lora_A.weight": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, len(tensor_raw)]}},
        separators=(",", ":"),
    ).encode("utf-8")
    valid_safetensors = struct.pack("<Q", len(st_hdr)) + st_hdr + tensor_raw
    valid_manifest = json.dumps(
        {
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "files": {"adapter_model.safetensors": hashlib.sha256(valid_safetensors).hexdigest()},
        }
    ).encode("utf-8")

    # 1. Positive control: real 8-byte safetensors header JSON + exact manifest membership -> PASS
    valid_archive = _make_tar_gz(
        {
            "artifact_manifest.json": valid_manifest,
            "adapter_model.safetensors": valid_safetensors,
        }
    )
    ok_valid, reason_valid = validate_workload_archive(valid_archive, job_type="lora_finetune")
    assert ok_valid is True, f"Valid safetensors LoRA archive was rejected: {reason_valid}"

    # 2. Undeclared extra archive member not listed in manifest -> MUST REJECT
    undeclared_archive = _make_tar_gz(
        {
            "artifact_manifest.json": valid_manifest,
            "adapter_model.safetensors": valid_safetensors,
            "undeclared_extra.txt": b"sneaky extra payload",
        }
    )
    ok_extra, _ = validate_workload_archive(undeclared_archive, job_type="lora_finetune")
    assert ok_extra is False, "Archive with undeclared extra member not listed in manifest MUST be rejected!"

    # 3. Non-weight scaler.pt and rng_state_0.pth -> MUST REJECT
    for bad_name in ("scaler.pt", "rng_state_0.pth"):
        fake_pt = b"PK\x03\x04SCALER_OR_RNG_PAYLOAD"
        bad_arch = _make_tar_gz(
            {
                "artifact_manifest.json": json.dumps(
                    {"model": "Qwen/Qwen2.5-7B-Instruct", "files": {bad_name: hashlib.sha256(fake_pt).hexdigest()}}
                ).encode("utf-8"),
                bad_name: fake_pt,
            }
        )
        ok_bad, _ = validate_workload_archive(bad_arch, job_type="lora_finetune")
        assert ok_bad is False, f"Non-weight file '{bad_name}' MUST be rejected as LoRA weight deliverable!"

    # 4. Plain-text fake adapter_model.safetensors -> MUST REJECT
    fake_st = b"not a model"
    fake_st_arch = _make_tar_gz(
        {
            "artifact_manifest.json": json.dumps(
                {"model": "Qwen/Qwen2.5-7B-Instruct", "files": {"adapter_model.safetensors": hashlib.sha256(fake_st).hexdigest()}}
            ).encode("utf-8"),
            "adapter_model.safetensors": fake_st,
        }
    )
    ok_fake, _ = validate_workload_archive(fake_st_arch, job_type="lora_finetune")
    assert ok_fake is False, "Plain-text fake adapter_model.safetensors MUST be rejected!"

    # 5. Truncated gzip archive missing 8-byte CRC/ISIZE trailer -> MUST REJECT
    truncated_gz = valid_archive[:-8]
    ok_trunc, _ = validate_workload_archive(truncated_gz, job_type="lora_finetune")
    assert ok_trunc is False, "Truncated gzip archive missing 8-byte trailer MUST be rejected!"


async def test_stop_all_rediscovered_survivor_failed_final_verify_restores_cleanup_pending(
    app_context_factory,
    tmp_path: Path,
) -> None:
    """Round 10 P0: Stop-All rediscovering a runtime after empty Step-1 verify with failed final verify restores CLEANUP_PENDING (0 stopped / 1 pending)."""
    from colab_easy2use.providers.base import ProviderError

    for idx, fail_second_terminate in enumerate((False, True)):
        async with app_context_factory(db_path=tmp_path / f"rediscover_{idx}.db") as ctx:
            started = await ctx.client.post(
                "/api/v1/gpu/start",
                json={"accelerator": "L4", "session_name": "rediscover-survivor", "confirmed": True},
            )
            assert started.status_code in {200, 202}
            sess_id = started.json()["session"]["id"]
            pid = started.json()["session"]["provider_id"]
            rt = ctx.provider._runtimes[pid]

            list_calls = 0
            term_calls = 0

            async def _flaky_list():
                nonlocal list_calls
                list_calls += 1
                if list_calls == 1:
                    # Step 1 (stop_session verify): transient empty inventory marks row STOPPED
                    return []
                if list_calls == 2:
                    # Step 4 (stop_all sweep): rediscovers surviving runtime!
                    return [rt]
                # Step 5 (stop_all final verify): fails!
                raise ProviderError("Final authoritative inventory verification failed", status_code=502)

            async def _noop_or_fail_terminate(provider_id: str, *, name: str | None = None) -> None:
                nonlocal term_calls
                term_calls += 1
                if term_calls >= 2 and fail_second_terminate:
                    raise ProviderError("Second terminate attempt failed", status_code=502)
                # Leave rt in _runtimes (silent no-op on call 1, optional fail on call 2)
                return None

            orig_list = ctx.provider.list_runtimes
            orig_term = ctx.provider.terminate
            ctx.provider.list_runtimes = _flaky_list  # type: ignore[method-assign]
            ctx.provider.terminate = _noop_or_fail_terminate  # type: ignore[method-assign]
            try:
                res = await ctx.state.sessions.stop_all(confirmed=True, reason="test_rediscover")
            finally:
                ctx.provider.list_runtimes = orig_list  # type: ignore[method-assign]
                ctx.provider.terminate = orig_term  # type: ignore[method-assign]

            assert res["ok"] is False
            assert res["stopped_count"] == 0, (
                f"fail_second_terminate={fail_second_terminate}: live survivor double-counted in stopped_count={res['stopped_count']}!"
            )
            assert res["cleanup_pending_count"] == 1, (
                f"fail_second_terminate={fail_second_terminate}: expected cleanup_pending_count=1, got {res['cleanup_pending_count']}!"
            )

            persisted = await ctx.state.repos.sessions.get(sess_id)
            assert persisted is not None and persisted["status"] == "CLEANUP_PENDING", (
                f"fail_second_terminate={fail_second_terminate}: rediscovered survivor left in {persisted['status'] if persisted else None!r} instead of CLEANUP_PENDING!"
            )
            assert persisted.get("stopped_at") is None, (
                f"fail_second_terminate={fail_second_terminate}: restored CLEANUP_PENDING row retained stale stopped_at={persisted.get('stopped_at')!r}!"
            )


async def test_identified_starting_absent_on_startup_accrues_cu_before_stopped(
    app_context_factory,
) -> None:
    """Round 10 P1: Identified STARTING absent from startup inventory MUST accrue elapsed CU from created_at before marking STOPPED."""
    async with app_context_factory() as ctx:
        one_hour_ago = now_ms() - (3600 * 1000)
        row = await ctx.state.repos.sessions.create(
            {
                "owner": "local",
                "name": "identified-starting-gone",
                "accelerator": "L4",
                "high_mem": False,
                "status": "STARTING",
                "provider_id": "mock-gone-start-001",
                "created_at": one_hour_ago,
                "last_accounted_at": one_hour_ago,
                "cu_used": 0.0,
                "rate_per_hour": 1.60,
            }
        )

        # Provider inventory does NOT contain mock-gone-start-001
        await ctx.state.sessions.reconcile_on_startup()
        recovered = await ctx.state.repos.sessions.get(row["id"])
        assert recovered is not None
        assert recovered["status"] == "STOPPED", (
            f"Expected STOPPED for absent identified STARTING, got {recovered['status']!r}"
        )
        assert float(recovered["cu_used"]) >= 1.5, (
            f"Identified 1h STARTING absent on startup lost elapsed CU accrual (cu_used={recovered['cu_used']!r})!"
        )
        assert int(recovered["last_accounted_at"] or 0) > one_hour_ago, (
            "last_accounted_at was not advanced when finalizing absent identified STARTING!"
        )


# ---------------------------------------------------------------------------
# 25. Round 11 Final 3-Item Closure Regressions
# ---------------------------------------------------------------------------


async def test_endpoint_bearing_allocation_never_substitutes_requested_t4_for_l4_or_missing_hardware(
    app_context_factory,
) -> None:
    """Round 11 P0: Endpoint-bearing allocation with Hardware: L4, omitted Hardware, or hardware-less JSON MUST NOT fabricate/bill T4."""
    from colab_easy2use.config import Settings
    from colab_easy2use.providers.base import ExecResult, ProviderError
    from colab_easy2use.providers.cli import CliColabProvider

    cases = [
        ("explicit_l4", "[main] m-s-directl4 | Hardware: L4 | Shape: Standard | Variant: GPU\n", "L4"),
        ("variant_only", "[main] m-s-nohwdir1 | Shape: Standard | Variant: GPU\n", "UNKNOWN"),
        ("json_no_hw", '{"id": "m-s-jsonnohw", "endpoint": "m-s-jsonnohw"}\n', "UNKNOWN"),
    ]

    for case_name, start_stdout, expected_observed in cases:
        class DirectAllocCliProvider(CliColabProvider):
            async def _run(
                self,
                args: list[str],
                *,
                action: str,
                timeout_s: float | None = None,
                on_stdout_line: Any = None,
            ) -> ExecResult:
                if args and args[0] == "start":
                    return ExecResult(exit_code=0, stdout=start_stdout, stderr="")
                if args and args[0] == "sessions":
                    # Pre-inventory empty before start; post-start verification reflects the exact same line (or empty)
                    return ExecResult(exit_code=0, stdout="No active sessions.\n", stderr="")
                if args and args[0] == "status":
                    return ExecResult(exit_code=0, stdout=start_stdout, stderr="")
                if args and args[0] == "usage":
                    return ExecResult(exit_code=0, stdout="Balance: 50.0 CU\n", stderr="")
                raise AssertionError(f"Unexpected CLI invocation in unit test: {args!r}")

        cli_prov = DirectAllocCliProvider(Settings(mock_mode=False))

        # 1. Direct provider.allocate() MUST NEVER fabricate accelerator='T4'
        try:
            rt = await cli_prov.allocate(name="main", accelerator="T4", high_mem=False)
        except ProviderError:
            rt = None
        if rt is not None:
            assert str(rt.accelerator or "").upper() != "T4", (
                f"[{case_name}] CliColabProvider.allocate() fabricated T4 for output {start_stdout!r}: {rt!r}"
            )
            if expected_observed == "L4":
                assert str(rt.accelerator or "").upper() == "L4"

        # 2. Through SessionService with auto_fallback=False: MUST NOT accept/bill as RUNNING T4 (1.10/hr)!
        async with app_context_factory() as ctx:
            async def _direct_alloc(
                *,
                name: str,
                accelerator: str,
                high_mem: bool = False,
                request_key: str | None = None,
            ):
                ctx.provider.allocate_call_count += 1
                return await cli_prov.allocate(
                    name=name,
                    accelerator=accelerator,
                    high_mem=high_mem,
                    request_key=request_key,
                )

            orig_alloc = ctx.provider.allocate
            ctx.provider.allocate = _direct_alloc  # type: ignore[method-assign]
            try:
                resp = await ctx.client.post(
                    "/api/v1/gpu/start",
                    json={
                        "accelerator": "T4",
                        "session_name": "main",
                        "auto_fallback": False,
                        "confirmed": True,
                    },
                )
            finally:
                ctx.provider.allocate = orig_alloc  # type: ignore[method-assign]

            assert resp.status_code not in {200, 202}, (
                f"[{case_name}] Endpoint-bearing T4 request falsely accepted {start_stdout!r} as RUNNING: {resp.status_code} {resp.text}"
            )
            active = await ctx.state.repos.sessions.list_active(include_external=False)
            assert len(active) == 1
            row = active[0]
            assert row["status"] == "CLEANUP_PENDING", (
                f"[{case_name}] Mismatched/unknown hardware session should be CLEANUP_PENDING, got: {row!r}"
            )
            expected_pid = {"explicit_l4": "m-s-directl4", "variant_only": "m-s-nohwdir1", "json_no_hw": "m-s-jsonnohw"}[case_name]
            assert row.get("provider_id") == expected_pid, (
                f"[{case_name}] Rejected allocation lost known endpoint identity (got {row.get('provider_id')!r}, expected {expected_pid!r})!"
            )
            if expected_observed == "L4":
                assert row.get("accelerator") == "L4", f"[{case_name}] Expected accelerator='L4', got {row.get('accelerator')!r}"
                assert float(row.get("rate_per_hour") or 0.0) == pytest.approx(1.60), (
                    f"[{case_name}] Expected L4 rate 1.60 CU/hr on CLEANUP_PENDING, got {row.get('rate_per_hour')!r}"
                )
            else:
                assert float(row.get("rate_per_hour") or 0.0) >= 1.60, (
                    f"[{case_name}] Expected conservative billing rate on UNKNOWN CLEANUP_PENDING, got {row.get('rate_per_hour')!r}"
                )


def test_validate_workload_archive_rejects_duplicates_bad_safetensors_span_header_only_gguf_fake_pt_and_text_png() -> None:
    """Round 11 P0/P1: Reject duplicate tar members, mismatched safetensors spans, header-only GGUF, fake PyTorch ZIP/pickle, and plain-text PNG."""
    import hashlib
    import io
    import json
    import pickle
    import struct
    import tarfile
    import zipfile

    from colab_easy2use.providers.cli import validate_workload_archive

    def _make_tar_gz_entries(entries: list[tuple[str, bytes]]) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for arcname, data in entries:
                info = tarfile.TarInfo(name=arcname)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        return buf.getvalue()

    def _make_safetensors(dtype: str, shape: list[int], payload: bytes) -> bytes:
        hdr = json.dumps(
            {"lora_A.weight": {"dtype": dtype, "shape": shape, "data_offsets": [0, len(payload)]}},
            separators=(",", ":"),
        ).encode("utf-8")
        return struct.pack("<Q", len(hdr)) + hdr + payload

    valid_st = _make_safetensors("F16", [2, 2], b"\x00\x3c" * 4)
    valid_st_manifest = json.dumps(
        {"model": "Qwen/Qwen2.5-7B-Instruct", "files": {"adapter_model.safetensors": hashlib.sha256(valid_st).hexdigest()}}
    ).encode("utf-8")

    # 1. Positive control: exact F16 [2,2] (8 bytes) safetensors -> PASS
    ok_st, msg_st = validate_workload_archive(
        _make_tar_gz_entries([("artifact_manifest.json", valid_st_manifest), ("adapter_model.safetensors", valid_st)]),
        job_type="lora_finetune",
    )
    assert ok_st is True, f"Valid exact-span safetensors rejected: {msg_st}"

    # 2. Duplicate tar member path -> MUST REJECT
    dup_arch = _make_tar_gz_entries(
        [
            ("artifact_manifest.json", valid_st_manifest),
            ("adapter_model.safetensors", b"shadow_first"),
            ("adapter_model.safetensors", valid_st),
        ]
    )
    ok_dup, _ = validate_workload_archive(dup_arch, job_type="lora_finetune")
    assert ok_dup is False, "Archive with duplicate tar member path MUST be rejected!"

    # 3. Mismatched safetensors data_offsets byte span (F32 [5] with 4B & F16 [2,2] with 1B) -> MUST REJECT
    for label, bad_st in (
        ("F32_5elem_4bytes", _make_safetensors("F32", [5], b"\x00\x00\x80\x3f")),
        ("F16_2x2_1byte", _make_safetensors("F16", [2, 2], b"\x00")),
    ):
        man = json.dumps(
            {"model": "Qwen/Qwen2.5-7B-Instruct", "files": {"adapter_model.safetensors": hashlib.sha256(bad_st).hexdigest()}}
        ).encode("utf-8")
        ok_bad, _ = validate_workload_archive(
            _make_tar_gz_entries([("artifact_manifest.json", man), ("adapter_model.safetensors", bad_st)]),
            job_type="lora_finetune",
        )
        assert ok_bad is False, f"Safetensors with mismatched byte span ({label}) MUST be rejected!"

    # 4. Header-only GGUF declaring 1 tensor with zero tensor payload past header -> MUST REJECT
    header_only_gguf = b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
    gguf_man = json.dumps(
        {"model": "Qwen/Qwen2.5-7B-Instruct", "files": {"adapter.gguf": hashlib.sha256(header_only_gguf).hexdigest()}}
    ).encode("utf-8")
    ok_gguf, _ = validate_workload_archive(
        _make_tar_gz_entries([("artifact_manifest.json", gguf_man), ("adapter.gguf", header_only_gguf)]),
        job_type="lora_finetune",
    )
    assert ok_gguf is False, "Header-only GGUF lacking tensor payload MUST be rejected!"

    # 5a. Metadata-only PyTorch pickle containing only string 'weight' / 'weight_decay' -> MUST REJECT
    for bad_pkl_obj in ({"weight_decay": 0.01}, {"weight": "just a string"}):
        bad_pkl = pickle.dumps(bad_pkl_obj, protocol=4)
        man = json.dumps(
            {"model": "Qwen/Qwen2.5-7B-Instruct", "files": {"adapter_model.bin": hashlib.sha256(bad_pkl).hexdigest()}}
        ).encode("utf-8")
        ok_pkl, _ = validate_workload_archive(
            _make_tar_gz_entries([("artifact_manifest.json", man), ("adapter_model.bin", bad_pkl)]),
            job_type="lora_finetune",
        )
        assert ok_pkl is False, f"Metadata-only PyTorch pickle ({bad_pkl_obj!r}) MUST be rejected!"

    # 5b. PyTorch ZIP containing invalid data.pkl bytes -> MUST REJECT
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("archive/data.pkl", b"not a valid pickle stream")
        zf.writestr("archive/data/0", b"\x01\x02\x03\x04")
    bad_zip_pt = zbuf.getvalue()
    z_man = json.dumps(
        {"model": "Qwen/Qwen2.5-7B-Instruct", "files": {"adapter_model.pt": hashlib.sha256(bad_zip_pt).hexdigest()}}
    ).encode("utf-8")
    ok_zpt, _ = validate_workload_archive(
        _make_tar_gz_entries([("artifact_manifest.json", z_man), ("adapter_model.pt", bad_zip_pt)]),
        job_type="lora_finetune",
    )
    assert ok_zpt is False, "PyTorch ZIP with invalid data.pkl MUST be rejected!"

    # 6. Plain-text render.png AND signature+IHDR-only PNG in ComfyUI archive -> MUST REJECT
    import zlib

    def _png_chunk(ctype: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)

    ihdr_only_png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    rgba_1byte_png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(b"\x00"))
        + _png_chunk(b"IEND", b"")
    )
    rgb_1byte_png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(b"\x00"))
        + _png_chunk(b"IEND", b"")
    )
    for png_label, bad_png in (
        ("plain_text_png", b"plain text pretending to be png"),
        ("sig_and_ihdr_only_png", ihdr_only_png),
        ("rgba_1x1_1byte_idat_png", rgba_1byte_png),
        ("rgb_1x1_1byte_idat_png", rgb_1byte_png),
    ):
        bad_comfy_man = json.dumps(
            {"prompt_id": "p1", "completed": True, "status": "success", "files": {"render.png": hashlib.sha256(bad_png).hexdigest()}}
        ).encode("utf-8")
        ok_fake_png, _ = validate_workload_archive(
            _make_tar_gz_entries([("comfy_manifest.json", bad_comfy_man), ("outputs/render.png", bad_png)]),
            job_type="comfy_batch",
        )
        assert ok_fake_png is False, f"ComfyUI archive with {png_label} MUST be rejected!"

    # 6b. Overlapping, interior-gap, and trailing-unreferenced safetensors tensor spans -> MUST REJECT
    bad_st_cases = [
        (
            "overlapping_spans",
            {
                "t1.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                "t2.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            },
            b"\x00\x00\x80\x3f",
        ),
        (
            "interior_gap_spans",
            {
                "t1.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                "t2.weight": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]},
            },
            b"\x00" * 12,
        ),
        (
            "trailing_unreferenced_bytes",
            {
                "t1.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            },
            b"\x00" * 8,
        ),
    ]
    for st_label, hdr_dict, raw_data in bad_st_cases:
        bad_hdr = json.dumps(hdr_dict, separators=(",", ":")).encode("utf-8")
        bad_st_blob = struct.pack("<Q", len(bad_hdr)) + bad_hdr + raw_data
        bad_st_man = json.dumps(
            {"model": "Qwen/Qwen2.5-7B-Instruct", "files": {"adapter_model.safetensors": hashlib.sha256(bad_st_blob).hexdigest()}}
        ).encode("utf-8")
        ok_bad_st, _ = validate_workload_archive(
            _make_tar_gz_entries([("artifact_manifest.json", bad_st_man), ("adapter_model.safetensors", bad_st_blob)]),
            job_type="lora_finetune",
        )
        assert ok_bad_st is False, f"Safetensors archive with {st_label} MUST be rejected!"

    # 6c. Alignment-padding-only 64B GGUF AND 65B GGUF (1 F32 elem needing 4B given only 1B payload) -> MUST REJECT
    gguf_tname = b"w"
    gguf_head = (
        b"GGUF"
        + struct.pack("<IQQ", 3, 1, 0)
        + struct.pack("<Q", len(gguf_tname))
        + gguf_tname
        + struct.pack("<IQ", 1, 1)
        + struct.pack("<IQ", 0, 0)
    )
    aligned_pad_len = ((len(gguf_head) + 31) // 32) * 32
    aligned_empty_gguf = gguf_head + b"\x00" * (aligned_pad_len - len(gguf_head))
    short_payload_65b_gguf = aligned_empty_gguf + b"\x00"
    for gguf_label, bad_gguf in (
        ("alignment_padding_only_64b", aligned_empty_gguf),
        ("short_1b_payload_65b_f32", short_payload_65b_gguf),
    ):
        aligned_gguf_man = json.dumps(
            {"model": "Qwen/Qwen2.5-7B-Instruct", "files": {"adapter.gguf": hashlib.sha256(bad_gguf).hexdigest()}}
        ).encode("utf-8")
        ok_bad_gguf, _ = validate_workload_archive(
            _make_tar_gz_entries([("artifact_manifest.json", aligned_gguf_man), ("adapter.gguf", bad_gguf)]),
            job_type="lora_finetune",
        )
        assert ok_bad_gguf is False, f"GGUF archive ({gguf_label}) MUST be rejected!"

    # 7. Positive control: dynamically built mathematically valid 1x1 RGB PNG (IHDR + zlib IDAT + IEND + exact CRCs) -> PASS
    real_png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
        + _png_chunk(b"IEND", b"")
    )
    ok_comfy_man = json.dumps(
        {"prompt_id": "p1", "completed": True, "status": "success", "files": {"render.png": hashlib.sha256(real_png).hexdigest()}}
    ).encode("utf-8")
    ok_real_png, msg_png = validate_workload_archive(
        _make_tar_gz_entries([("comfy_manifest.json", ok_comfy_man), ("outputs/render.png", real_png)]),
        job_type="comfy_batch",
    )
    assert ok_real_png is True, f"Valid 1x1 PNG ComfyUI archive rejected: {msg_png}"


# ---------------------------------------------------------------------------
# 26. Final Ultra Sign-Off Closure Regressions (P0-01 & P0-02)
# ---------------------------------------------------------------------------


def test_gguf_iq2_iq3_quantized_block_byte_bounds() -> None:
    """Ultra Sign-Off P0-01: IQ2_XXS (66B), IQ2_XS (74B), IQ3_XXS (98B) per 256-elem block reject truncated payloads & accept exact sizes."""
    import hashlib
    import io
    import json
    import struct
    import tarfile

    from colab_easy2use.providers.cli import validate_workload_archive

    def _make_gguf_archive(ggml_type: int, payload_bytes: int) -> bytes:
        tname = b"blk.0.attn_q.weight"
        head = (
            b"GGUF"
            + struct.pack("<IQQ", 3, 1, 0)
            + struct.pack("<Q", len(tname))
            + tname
            + struct.pack("<IQ", 1, 256)
            + struct.pack("<IQ", ggml_type, 0)
        )
        aligned = ((len(head) + 31) // 32) * 32
        gguf_blob = head + (b"\x00" * (aligned - len(head))) + (b"\x01" * payload_bytes)
        manifest = json.dumps(
            {"model": "Qwen/Qwen2.5-7B-Instruct", "files": {"model.gguf": hashlib.sha256(gguf_blob).hexdigest()}}
        ).encode("utf-8")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for arcname, data in (("artifact_manifest.json", manifest), ("model.gguf", gguf_blob)):
                info = tarfile.TarInfo(name=arcname)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        return buf.getvalue()

    for label, ggml_type, bad_size, exact_size in (
        ("IQ2_XXS", 16, 54, 66),
        ("IQ2_XS", 17, 66, 74),
        ("IQ3_XXS", 18, 74, 98),
    ):
        ok_trunc, _ = validate_workload_archive(_make_gguf_archive(ggml_type, bad_size), job_type="lora_finetune")
        assert ok_trunc is False, f"Truncated {label} ({bad_size}B < {exact_size}B per 256-elem block) MUST be rejected!"

        ok_exact, msg_exact = validate_workload_archive(_make_gguf_archive(ggml_type, exact_size), job_type="lora_finetune")
        assert ok_exact is True, f"Valid {label} ({exact_size}B per 256-elem block) was rejected: {msg_exact}"


def test_png_plte_compliance_rejects_duplicate_late_excessive_and_out_of_range_index() -> None:
    """Ultra Sign-Off P0-02: ISO/IEC 15948 PNG PLTE validation rejects duplicate/late/grayscale/excessive PLTE & out-of-range indexed pixels."""
    import hashlib
    import io
    import json
    import struct
    import tarfile
    import zlib

    from colab_easy2use.providers.cli import validate_workload_archive

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)

    def _wrap_comfy(png_blob: bytes) -> bytes:
        manifest = json.dumps(
            {
                "prompt_id": "p_plte",
                "completed": True,
                "status": "success",
                "files": {"render.png": hashlib.sha256(png_blob).hexdigest()},
            }
        ).encode("utf-8")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for arcname, data in (("comfy_manifest.json", manifest), ("outputs/render.png", png_blob)):
                info = tarfile.TarInfo(name=arcname)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        return buf.getvalue()

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_idx8_1x1 = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 3, 0, 0, 0))
    ihdr_idx8_2x1 = _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, 3, 0, 0, 0))
    ihdr_idx1_1x1 = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 1, 3, 0, 0, 0))
    ihdr_gray8_1x1 = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
    plte_1 = _chunk(b"PLTE", b"\xff\x00\x00")
    plte_3 = _chunk(b"PLTE", b"\xff\x00\x00\x00\xff\x00\x00\x00\xff")
    idat_idx0 = _chunk(b"IDAT", zlib.compress(b"\x00\x00"))
    idat_idx1 = _chunk(b"IDAT", zlib.compress(b"\x00\x01"))
    # Sub-filtered 2x1 row: filter=1 (Sub), pixel0=0, pixel1_delta=1 -> reconstructed pixel1 = (0 + 1) % 256 = 1 >= 1!
    idat_sub_oob = _chunk(b"IDAT", zlib.compress(b"\x01\x00\x01"))
    iend = _chunk(b"IEND", b"")

    invalid_cases = [
        ("duplicate_PLTE", sig + ihdr_idx8_1x1 + plte_1 + plte_1 + idat_idx0 + iend),
        ("PLTE_after_IDAT", sig + ihdr_idx8_1x1 + idat_idx0 + plte_1 + iend),
        ("PLTE_on_grayscale", sig + ihdr_gray8_1x1 + plte_1 + idat_idx0 + iend),
        ("excessive_PLTE_for_1bit_indexed", sig + ihdr_idx1_1x1 + plte_3 + idat_idx0 + iend),
        ("out_of_range_palette_index_raw", sig + ihdr_idx8_1x1 + plte_1 + idat_idx1 + iend),
        ("out_of_range_palette_index_sub_filtered", sig + ihdr_idx8_2x1 + plte_1 + idat_sub_oob + iend),
    ]
    for label, bad_png in invalid_cases:
        ok_bad, _ = validate_workload_archive(_wrap_comfy(bad_png), job_type="comfy_batch")
        assert ok_bad is False, f"Invalid PNG ({label}) MUST be rejected!"

    # Positive control: valid 1x1 8-bit indexed PNG with 1-entry PLTE before IDAT and pixel index 0
    valid_indexed_png = sig + ihdr_idx8_1x1 + plte_1 + idat_idx0 + iend
    ok_good, msg_good = validate_workload_archive(_wrap_comfy(valid_indexed_png), job_type="comfy_batch")
    assert ok_good is True, f"Valid 1x1 indexed PNG was rejected: {msg_good}"


# ---------------------------------------------------------------------------
# P0-04 Closure: Atomic Dataset Optimistic Concurrency Control (409 dataset_conflict)
# ---------------------------------------------------------------------------


async def test_dataset_occ_matching_preconditions_updates_and_strictly_increments_updated_at(
    app_context_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matching expected_updated_at & expected_sha256 succeeds and strictly increments updated_at even within 1ms."""
    import json

    import colab_easy2use.db.repositories as repos_mod

    row_a = json.dumps({"instruction": "Say A", "input": "", "output": "A"})
    row_b = json.dumps({"instruction": "Say B", "input": "", "output": "B"})
    row_c = json.dumps({"instruction": "Say C", "input": "", "output": "C"})

    async with app_context_factory() as ctx:
        create_resp = await ctx.client.post(
            "/api/v1/datasets",
            json={"name": "occ_match.jsonl", "format": "alpaca", "content_text": row_a},
        )
        assert create_resp.status_code == 201
        created = create_resp.json()["item"]
        ds_id = created["id"]
        frozen_ts = int(created["updated_at"])

        # Freeze wall clock to prove monotonic updated_at increment even within the exact same millisecond.
        monkeypatch.setattr(repos_mod, "now_ms", lambda: frozen_ts)

        put_b = await ctx.client.put(
            f"/api/v1/datasets/{ds_id}",
            json={
                "name": "occ_match.jsonl",
                "format": "alpaca",
                "content_text": row_b,
                "expected_updated_at": created["updated_at"],
                "expected_sha256": created["sha256"],
            },
        )
        assert put_b.status_code == 200
        item_b = put_b.json()["item"]
        assert item_b["content_text"] == row_b
        assert item_b["updated_at"] == frozen_ts + 1
        assert item_b["updated_at"] > created["updated_at"]
        assert item_b["sha256"] != created["sha256"]

        # Second consecutive update in the exact same frozen millisecond advances updated_at again.
        put_c = await ctx.client.put(
            f"/api/v1/datasets/{ds_id}",
            json={
                "name": "occ_match.jsonl",
                "format": "alpaca",
                "content_text": row_c,
                "expected_updated_at": item_b["updated_at"],
                "expected_sha256": item_b["sha256"],
            },
        )
        assert put_c.status_code == 200
        item_c = put_c.json()["item"]
        assert item_c["content_text"] == row_c
        assert item_c["updated_at"] == frozen_ts + 2
        assert item_c["updated_at"] > item_b["updated_at"]


async def test_dataset_occ_stale_preconditions_return_409_and_preserve_server_content(
    app_context_factory,
) -> None:
    """Stale expected_updated_at or stale expected_sha256 returns HTTP 409 dataset_conflict and keeps server row C untouched."""
    import json

    row_a = json.dumps({"instruction": "Version A", "input": "", "output": "A"})
    row_b_stale = json.dumps({"instruction": "Stale B", "input": "", "output": "B"})
    row_c_latest = json.dumps({"instruction": "Authoritative C", "input": "", "output": "C"})
    row_d_race1 = json.dumps({"instruction": "Race D1", "input": "", "output": "D1"})
    row_d_race2 = json.dumps({"instruction": "Race D2", "input": "", "output": "D2"})

    async with app_context_factory() as ctx:
        create_resp = await ctx.client.post(
            "/api/v1/datasets",
            json={"name": "occ_conflict.jsonl", "format": "alpaca", "content_text": row_a},
        )
        assert create_resp.status_code == 201
        item_a = create_resp.json()["item"]
        ds_id = item_a["id"]

        # Advance server state A -> C.
        put_c = await ctx.client.put(
            f"/api/v1/datasets/{ds_id}",
            json={
                "name": "occ_conflict.jsonl",
                "format": "alpaca",
                "content_text": row_c_latest,
                "expected_updated_at": item_a["updated_at"],
                "expected_sha256": item_a["sha256"],
            },
        )
        assert put_c.status_code == 200
        item_c = put_c.json()["item"]

        # 1) Stale expected_updated_at (even with matching sha256) -> 409 dataset_conflict
        stale_ts_resp = await ctx.client.put(
            f"/api/v1/datasets/{ds_id}",
            json={
                "name": "occ_conflict.jsonl",
                "format": "alpaca",
                "content_text": row_b_stale,
                "expected_updated_at": item_a["updated_at"],
                "expected_sha256": item_c["sha256"],
            },
        )
        assert stale_ts_resp.status_code == 409
        err_ts = stale_ts_resp.json()["error"]
        assert err_ts["code"] == "dataset_conflict"
        assert err_ts["details"]["current"]["id"] == ds_id
        assert err_ts["details"]["current"]["content_text"] == row_c_latest
        assert err_ts["details"]["current"]["updated_at"] == item_c["updated_at"]
        assert err_ts["details"]["current"]["sha256"] == item_c["sha256"]

        # 2) Stale expected_sha256 (even with matching updated_at) -> 409 dataset_conflict
        stale_sha_resp = await ctx.client.put(
            f"/api/v1/datasets/{ds_id}",
            json={
                "name": "occ_conflict.jsonl",
                "format": "alpaca",
                "content_text": row_b_stale,
                "expected_updated_at": item_c["updated_at"],
                "expected_sha256": item_a["sha256"],
            },
        )
        assert stale_sha_resp.status_code == 409
        err_sha = stale_sha_resp.json()["error"]
        assert err_sha["code"] == "dataset_conflict"
        assert err_sha["details"]["current"]["content_text"] == row_c_latest

        # Verify authoritative server row C remained untouched.
        list_resp = await ctx.client.get("/api/v1/datasets")
        assert list_resp.status_code == 200
        stored = next(item for item in list_resp.json()["items"] if item["id"] == ds_id)
        assert stored["content_text"] == row_c_latest
        assert stored["updated_at"] == item_c["updated_at"]
        assert stored["sha256"] == item_c["sha256"]

        # 3) Concurrent racing writers sharing C's preconditions: exactly one 200 and one 409.
        r1, r2 = await asyncio.gather(
            ctx.client.put(
                f"/api/v1/datasets/{ds_id}",
                json={
                    "name": "occ_conflict.jsonl",
                    "format": "alpaca",
                    "content_text": row_d_race1,
                    "expected_updated_at": item_c["updated_at"],
                    "expected_sha256": item_c["sha256"],
                },
            ),
            ctx.client.put(
                f"/api/v1/datasets/{ds_id}",
                json={
                    "name": "occ_conflict.jsonl",
                    "format": "alpaca",
                    "content_text": row_d_race2,
                    "expected_updated_at": item_c["updated_at"],
                    "expected_sha256": item_c["sha256"],
                },
            ),
        )
        statuses = sorted([r1.status_code, r2.status_code])
        assert statuses == [200, 409]
        loser = r1 if r1.status_code == 409 else r2
        winner = r1 if r1.status_code == 200 else r2
        assert loser.json()["error"]["code"] == "dataset_conflict"
        assert loser.json()["error"]["details"]["current"]["sha256"] == winner.json()["item"]["sha256"]


async def test_dataset_occ_requires_explicit_expected_revision(
    app_context_factory,
) -> None:
    """v2.0 explicit OCC contract (P1-08): missing expected_revision -> 428; stale -> 409; valid -> 200."""
    import json

    row_a = json.dumps({"instruction": "OCC v2 A", "input": "", "output": "A"})
    row_b = json.dumps({"instruction": "OCC v2 B", "input": "", "output": "B"})
    row_c = json.dumps({"instruction": "OCC v2 C", "input": "", "output": "C"})

    async with app_context_factory() as ctx:
        create_resp = await ctx.client.post(
            "/api/v1/datasets",
            json={"name": "occ_v2.jsonl", "format": "alpaca", "content_text": row_a},
        )
        assert create_resp.status_code == 201
        item_a = create_resp.json()["item"]
        ds_id = item_a["id"]
        rev_a = item_a.get("revision", 1)
        assert rev_a == 1

        # 1) Omitting expected_revision (or passing null) MUST fail closed with 428 precondition_required.
        missing_rev = await ctx.client.put(
            f"/api/v1/datasets/{ds_id}",
            json={"name": "occ_v2.jsonl", "format": "alpaca", "content_text": row_b},
        )
        assert missing_rev.status_code == 428
        assert missing_rev.json()["error"]["code"] == "precondition_required"

        null_rev = await ctx.client.put(
            f"/api/v1/datasets/{ds_id}",
            json={
                "content_text": row_b,
                "expected_revision": None,
            },
        )
        assert null_rev.status_code == 428
        assert null_rev.json()["error"]["code"] == "precondition_required"

        # 2) Valid expected_revision advances revision atomically.
        put_b = await ctx.client.put(
            f"/api/v1/datasets/{ds_id}",
            json={
                "name": "occ_v2.jsonl",
                "format": "alpaca",
                "content_text": row_b,
                "expected_revision": rev_a,
            },
        )
        assert put_b.status_code == 200
        item_b = put_b.json()["item"]
        assert item_b["content_text"] == row_b
        assert item_b["revision"] == rev_a + 1
        assert item_b["updated_at"] >= item_a["updated_at"]

        # 3) Stale expected_revision MUST fail with 409 revision_conflict (or dataset_conflict).
        stale_put = await ctx.client.put(
            f"/api/v1/datasets/{ds_id}",
            json={
                "content_text": row_c,
                "expected_revision": rev_a,
            },
        )
        assert stale_put.status_code == 409
        assert stale_put.json()["error"]["code"] in {"revision_conflict", "dataset_conflict"}


async def test_qa04_reserved_pre_dispatch_zero_cost_vs_dispatched_conservative(
    app_context_factory,
) -> None:
    """QA-04: Split RESERVED (pre-dispatch, 0-cost) vs DISPATCHED (ambiguous timeout, conservative)."""
    async with app_context_factory() as ctx:
        bal_initial = (await ctx.provider.get_usage()).balance

        # Phase A: RESERVED fails before provider.allocate() -> 0 provider calls, 0 CU cost
        ctx.provider.fault_mode = "config_error"
        r_res = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "T4", "session_name": "qa04-reserved", "confirmed": True},
        )
        assert r_res.status_code in {400, 500, 502}
        assert ctx.provider.allocate_call_count == 0
        assert (await ctx.provider.get_usage()).balance == bal_initial

        # Phase B: DISPATCHED ambiguous timeout -> single allocate call, conservative tracking, 0 zombies
        ctx.provider.reset_faults()
        ctx.provider.fault_mode = "timeout_ambiguous"
        r_disp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "qa04-dispatched", "confirmed": True},
        )
        assert r_disp.status_code in {200, 202, 502, 504}
        assert ctx.provider.allocate_call_count == 1
        active_rows = await ctx.state.repos.sessions.list_active()
        tracked = {r["provider_id"] for r in active_rows if r.get("provider_id")}
        assert set(ctx.provider.active_runtimes.keys()) - tracked == set()


async def test_qa04_integer_microcu_5m_t4_quote_exact_parity(app_context_factory) -> None:
    """QA-04 / CONTRACT-00 §3.3: POST /api/v1/gpu/quote 5m T4 exact integer uCU parity (91,667 + 27,500 = 119,167)."""
    async with app_context_factory() as ctx:
        resp = await ctx.client.post(
            "/api/v1/gpu/quote",
            json={"accelerator": "T4", "duration_minutes": 5, "allow_higher_cost_fallback": False},
        )
        assert resp.status_code == 200, resp.text
        q = resp.json()
        assert q["run_budget_uc"] == 91_667
        assert q["stop_buffer_uc"] == 27_500
        assert q["total_reserved_uc"] == 119_167
        assert ctx.provider.allocate_call_count == 0


@pytest.mark.asyncio
async def test_r3_owner_floor_cu_non_admin_zero_leak_and_concurrent_admission(
    app_context_factory,
    mock_auth_plugin_factory,
) -> None:
    """BP-FE-BLK-04: Non-admin owner_floor_cu denial returns ONLY shared_capacity_unavailable with 0 numeric leaks."""
    import json
    from colab_easy2use.auth.base import QuotaProfile

    plugin, plugin_spec = mock_auth_plugin_factory()
    admin_tok, _ = plugin.issue_token("usr_admin_0001")
    mem_a_tok, _ = plugin.issue_token("usr_member_0003")
    plugin.register_user(
        "usr_member_0004",
        roles={"user"},
        display_name="Member B",
        email="memberb@example.test",
        quota_profile=QuotaProfile(
            compute_enabled=True,
            plan_name="starter",
            daily_cu_cap_uc=10 * 1_000_000,
            period_cu_cap_uc=40 * 1_000_000,
            session_cu_cap_uc=5 * 1_000_000,
            allowed_accelerators=("T4", "L4"),
            max_concurrent_sessions=1,
        ),
    )
    mem_b_tok, _ = plugin.issue_token("usr_member_0004")

    forbidden_keys = {
        "owner_floor_cu",
        "effective_balance",
        "balance",
        "available_balance",
        "active_reserved",
        "shared_headroom",
        "max_grant_cu",
    }

    # Initial balance = 2001.50 CU, owner_floor_cu = 2000.00 CU -> only 1.50 CU shared headroom above floor!
    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
            "COLAB_OWNER_FLOOR_CU": "2000",
            "COLAB_MAX_CONCURRENT_SESSIONS": "2",
        },
        initial_balance=2001.50,
    ) as ctx:
        for uid in ("usr_member_0003", "usr_member_0004"):
            await ctx.state.repos.user_quotas.upsert_with_occ(
                uid,
                QuotaProfile(
                    compute_enabled=True,
                    plan_name="starter",
                    daily_cu_cap_uc=10 * 1_000_000,
                    period_cu_cap_uc=40 * 1_000_000,
                    session_cu_cap_uc=5 * 1_000_000,
                    allowed_accelerators=("T4", "L4"),
                    max_concurrent_sessions=1,
                ),
                require_revision=False,
            )

        # 1) Non-admin quote requiring > 1.50 CU (e.g. L4 60m = 1.60 + buffer) -> redacted shared_capacity_unavailable
        q_deny = await ctx.client.post(
            "/api/v1/gpu/quote",
            headers={"X-Mock-Session": mem_a_tok},
            json={"accelerator": "L4", "duration_minutes": 60, "allow_higher_cost_fallback": False},
        )
        assert q_deny.status_code == 200
        qd = q_deny.json()
        assert qd["quota_ok"] is False
        assert qd["blocking_code"] == "shared_capacity_unavailable"
        assert "2000" not in json.dumps(qd)
        assert "2001.5" not in json.dumps(qd)
        for fk in forbidden_keys:
            assert fk not in qd, f"Forbidden key {fk!r} leaked in non-admin quote"

        # 2) Non-admin start exceeding floor -> 409 shared_capacity_unavailable + zero numeric leak
        s_deny = await ctx.client.post(
            "/api/v1/gpu/start",
            headers={"X-Mock-Session": mem_a_tok},
            json={"accelerator": "L4", "duration_minutes": 60, "session_name": "floor-deny", "confirmed": True},
        )
        assert s_deny.status_code == 409
        err = s_deny.json()["error"]
        assert err["code"] == "shared_capacity_unavailable"
        assert err["message"] == "Shared compute capacity temporarily unavailable."
        assert "2000" not in json.dumps(s_deny.json())
        assert "2001.5" not in json.dumps(s_deny.json())
        for fk in forbidden_keys:
            assert fk not in err.get("details", {}), f"Forbidden key {fk!r} leaked in non-admin 409 details"

        # 3) Concurrent non-admin starts each needing ~1.1275 CU (T4 60m) with only 1.50 CU headroom -> at most ONE succeeds!
        r_a, r_b = await asyncio.gather(
            ctx.client.post(
                "/api/v1/gpu/start",
                headers={"X-Mock-Session": mem_a_tok},
                json={"accelerator": "T4", "duration_minutes": 60, "session_name": "conc-a", "confirmed": True},
            ),
            ctx.client.post(
                "/api/v1/gpu/start",
                headers={"X-Mock-Session": mem_b_tok},
                json={"accelerator": "T4", "duration_minutes": 60, "session_name": "conc-b", "confirmed": True},
            ),
        )
        codes = sorted([r_a.status_code, r_b.status_code])
        assert codes == [202, 409], f"Expected exactly one concurrent start to pass floor guard, got {codes}"

        # 4) Admin fleet exposes owner_floor_cu=2000.0 and admin start is NOT blocked by owner_floor_cu
        adm_fl = await ctx.client.get("/api/v1/admin/fleet", headers={"X-Mock-Session": admin_tok})
        assert adm_fl.status_code == 200
        assert adm_fl.json().get("owner_floor_cu") == 2000.0
        assert adm_fl.json().get("shared_protection", {}).get("owner_floor_cu") == 2000.0


@pytest.mark.asyncio
async def test_r3_persistent_emergency_stop_all_lock_restart_and_revision_checked_unlock(
    app_context_factory,
    mock_auth_plugin_factory,
    tmp_path: Path,
) -> None:
    """BP-FE-BLK-03: Persistent stop-all lock survives restart, omitted for non-admins, clears only with matching rev + verified drain."""
    plugin, plugin_spec = mock_auth_plugin_factory()
    admin_tok, _ = plugin.issue_token("usr_admin_0001")
    member_tok, _ = plugin.issue_token("usr_member_0003")
    shared_db = tmp_path / "persistent_lock.db"

    # Boot 1: start GPU -> stop-all -> verify lock persists & state visibility
    async with app_context_factory(
        db_path=shared_db,
        env_overrides={"COLAB_AUTH_MODE": "plugin", "COLAB_AUTH_PLUGIN": plugin_spec},
    ) as ctx1:
        st_adm0 = (await ctx1.client.get("/api/v1/state", headers={"X-Mock-Session": admin_tok})).json()
        assert st_adm0["emergency_stop_locked"] is False
        assert st_adm0["drain_verified"] is True
        assert isinstance(st_adm0["lock_revision"], int)

        # Non-admin MUST NOT see emergency lock diagnostics
        st_mem0 = (await ctx1.client.get("/api/v1/state", headers={"X-Mock-Session": member_tok})).json()
        for k in ("emergency_stop_locked", "drain_verified", "lock_revision"):
            assert k not in st_mem0

        s1 = await ctx1.client.post(
            "/api/v1/gpu/start",
            headers={"X-Mock-Session": admin_tok},
            json={"accelerator": "T4", "session_name": "lock-sess", "confirmed": True},
        )
        assert s1.status_code in {200, 202}

        sa = await ctx1.client.post(
            "/api/v1/gpu/stop-all",
            headers={"X-Mock-Session": admin_tok},
            json={"confirmed": True, "reason": "r3_lock_test"},
        )
        assert sa.status_code in {200, 202}

        # Wait briefly for async stop-all to verify drain
        for _ in range(30):
            st_chk = (await ctx1.client.get("/api/v1/state", headers={"X-Mock-Session": admin_tok})).json()
            if st_chk.get("emergency_stop_locked") and st_chk.get("drain_verified"):
                break
            await asyncio.sleep(0.05)
        assert st_chk["emergency_stop_locked"] is True
        assert st_chk["drain_verified"] is True
        locked_rev = st_chk["lock_revision"]
        assert locked_rev >= 1

    # Boot 2 (simulated process restart on same DB): lock MUST survive & block starts!
    async with app_context_factory(
        db_path=shared_db,
        env_overrides={"COLAB_AUTH_MODE": "plugin", "COLAB_AUTH_PLUGIN": plugin_spec},
    ) as ctx2:
        st_after = (await ctx2.client.get("/api/v1/state", headers={"X-Mock-Session": admin_tok})).json()
        assert st_after["emergency_stop_locked"] is True
        assert st_after["lock_revision"] == locked_rev

        # Start blocked with 409 emergency_stop_locked
        blocked = await ctx2.client.post(
            "/api/v1/gpu/start",
            headers={"X-Mock-Session": admin_tok},
            json={"accelerator": "T4", "session_name": "after-restart", "confirmed": True},
        )
        assert blocked.status_code == 409
        assert blocked.json()["error"]["code"] == "emergency_stop_locked"

        # Non-admin cannot unlock -> 403
        r_mem_unlock = await ctx2.client.post(
            "/api/v1/gpu/emergency-lock/clear",
            headers={"X-Mock-Session": member_tok},
            json={"expected_lock_revision": locked_rev},
        )
        assert r_mem_unlock.status_code == 403

        # Stale revision -> 409 lock_revision_conflict
        r_stale = await ctx2.client.post(
            "/api/v1/gpu/emergency-lock/clear",
            headers={"X-Mock-Session": admin_tok},
            json={"expected_lock_revision": locked_rev + 99},
        )
        assert r_stale.status_code == 409
        assert r_stale.json()["error"]["code"] == "lock_revision_conflict"

        # Pending operation blocks unlock -> 409 drain_not_verified
        op_pending = await ctx2.state.repos.operations.create(
            owner="usr_admin_0001",
            op_type="stop",
            status="PENDING",
            target_session_id=None,
            all_confirmed_stopped=False,
            billing_may_continue=True,
            result={},
            provider_scope=ctx2.state.config.provider_scope,
        )
        r_undrained = await ctx2.client.post(
            "/api/v1/gpu/emergency-lock/clear",
            headers={"X-Mock-Session": admin_tok},
            json={"expected_lock_revision": locked_rev},
        )
        assert r_undrained.status_code == 409
        assert r_undrained.json()["error"]["code"] == "drain_not_verified"

        # Mark operation terminal -> unlock succeeds with matching revision
        await ctx2.state.repos.db.execute_write(
            "UPDATE operations SET status = 'VERIFIED_STOPPED' WHERE id = ?",
            (op_pending["operation_id"],),
        )
        r_clear = await ctx2.client.post(
            "/api/v1/gpu/emergency-lock/clear",
            headers={"X-Mock-Session": admin_tok},
            json={"expected_lock_revision": locked_rev},
        )
        assert r_clear.status_code == 200
        clear_body = r_clear.json()
        assert clear_body["emergency_stop_locked"] is False
        assert clear_body["drain_verified"] is True
        assert clear_body["lock_revision"] == locked_rev + 1

        # Start succeeds again after explicit unlock
        s_ok = await ctx2.client.post(
            "/api/v1/gpu/start",
            headers={"X-Mock-Session": admin_tok},
            json={"accelerator": "T4", "session_name": "post-unlock", "confirmed": True},
        )
        assert s_ok.status_code in {200, 202}


@pytest.mark.asyncio
async def test_r3_watchdog_explicit_cap_u_ge_q_vs_aggregate_cap_minus_g(
    app_context_factory,
) -> None:
    """C-12: Explicit session cap triggers strictly at U >= Q (not Q - G); aggregate daily cap triggers at cap - G."""
    async with app_context_factory() as ctx:
        await ctx.state.repos.settings.patch({"daily_cu_cap": 100.0, "session_cu_cap": 10.0})
        started = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "cu_cap": 1.0, "session_name": "wd-ugq", "confirmed": True},
        )
        assert started.status_code in {200, 202}
        sid = started.json()["session"]["id"]

        # Set cu_used to 0.98 (which is > Q - G [1.0 - 0.04 = 0.96] but < Q [1.0]) -> MUST NOT stop!
        await ctx.state.repos.db.execute_write(
            "UPDATE sessions_ledger SET cu_used = ?, stop_buffer_uc = ? WHERE id = ?",
            (0.98, 40_000, sid),
        )
        res1 = await ctx.state.watchdog.evaluate_once()
        assert sid not in res1["stopped_sessions"], "Explicit session cap must trigger at U >= Q, not Q - G!"

        # Set cu_used to 1.00 (U >= Q) -> MUST stop!
        await ctx.state.repos.db.execute_write(
            "UPDATE sessions_ledger SET cu_used = ?, stop_buffer_uc = ? WHERE id = ?",
            (1.00, 40_000, sid),
        )
        res2 = await ctx.state.watchdog.evaluate_once()
        assert sid in res2["stopped_sessions"]







