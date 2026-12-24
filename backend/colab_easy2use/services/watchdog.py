"""Dual-signal Smart Watchdog with atomic final stop gate, persistent cleanup retries & external quarantine."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import TYPE_CHECKING, Any

from ..config import Settings
from ..db.repositories import Repositories, now_ms
from .budget import utc_midnight_ms
from .events import EventBus

if TYPE_CHECKING:
    from .sessions import SessionService
    from .tunnels import TunnelService

logger = logging.getLogger(__name__)


class WatchdogService:
    """Evaluates BOTH HTTP/WS/job inactivity AND fresh GPU utilization before stopping managed GPUs."""

    def __init__(
        self,
        settings: Settings,
        repos: Repositories,
        events: EventBus,
    ) -> None:
        self.settings = settings
        self.repos = repos
        self.events = events
        self._sessions: SessionService | None = None
        self._tunnels: TunnelService | None = None

        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._telemetry_reset_at: dict[str, int] = {}
        self._last_http_activity_ms: int = 0
        self._activity_tasks: set[asyncio.Task[None]] = set()

        self._status: dict[str, Any] = {
            "enabled": True,
            "idle_minutes": settings.default_idle_minutes,
            "gpu_busy_pct": settings.default_gpu_busy_pct,
            "idle_seconds": 0,
            "veto_reason": None,
        }

    def bind_sessions(self, sessions: SessionService) -> None:
        self._sessions = sessions

    def bind_tunnels(self, tunnels: TunnelService) -> None:
        self._tunnels = tunnels

    def get_status(self) -> dict[str, Any]:
        return dict(self._status)

    def record_activity(
        self,
        *,
        source: str = "http",
        session_id: str | None = None,
        now: int | None = None,
    ) -> None:
        """Synchronously record HTTP/WS/user interaction activity scoped to the owning session."""
        ts = now if now is not None else now_ms()
        self._last_http_activity_ms = max(self._last_http_activity_ms, ts)
        resolved_sid = session_id
        if resolved_sid is None and self._tunnels is not None and source.startswith("proxy:"):
            resolved_sid = self._tunnels.active_session_id
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(
            self.record_activity_async(session_id=resolved_sid, now=ts, source=source)
        )
        self._activity_tasks.add(task)
        task.add_done_callback(self._activity_tasks.discard)

    async def record_activity_async(
        self,
        *,
        session_id: str | None = None,
        now: int | None = None,
        source: str = "http",
    ) -> None:
        """Awaitable monotonic activity update (`MAX(last_activity_at, ts)`) scoped to managed session."""
        ts = now if now is not None else now_ms()
        self._last_http_activity_ms = max(self._last_http_activity_ms, ts)

        target_ids: list[str] = []
        if session_id:
            target_ids = [session_id]
        elif self._tunnels is not None and self._tunnels.active_session_id:
            target_ids = [self._tunnels.active_session_id]
        else:
            running = await self.repos.sessions.list_running(
                provider_scope=self.settings.provider_scope,
                include_external=False,
            )
            if len(running) == 1:
                target_ids = [running[0]["id"]]

        for sid in target_ids:
            lock = self._sessions.get_lock(sid) if self._sessions is not None else None
            if lock is not None:
                async with lock:
                    await self.repos.sessions.touch_activity_monotonic(sid, ts)
            else:
                await self.repos.sessions.touch_activity_monotonic(sid, ts)

    def clear_session(self, session_id: str) -> None:
        self._telemetry_reset_at.pop(session_id, None)

    async def _retry_cleanup_pending(self, *, now: int) -> tuple[list[str], int]:
        """Persistently retry CLEANUP_PENDING/STOPPING managed sessions until provider confirms absent."""
        if self._sessions is None:
            return [], 0
        pending = await self.repos.sessions.list_cleanup_pending(
            provider_scope=self.settings.provider_scope
        )
        if not pending:
            return [], 0

        # Continue accruing elapsed CU while runtimes remain unconfirmed on provider
        with contextlib.suppress(Exception):
            await self._sessions.telemetry.accrue_pending_cleanup_sessions(now=now)

        recovered_stopped: list[str] = []
        for sess in pending:
            sid = sess["id"]
            if sess.get("external_unmanaged"):
                continue
            reason = str(sess.get("stop_reason") or "cleanup_retry")
            try:
                stop_res = await self._sessions.stop_session(
                    session_id=sid,
                    reason=reason,
                    now=now,
                )
            except Exception as exc:
                logger.warning("Cleanup retry failed for session %s: %s", sid, exc)
                continue

            if (
                stop_res.get("ok")
                and not stop_res.get("cleanup_pending")
                and not stop_res.get("already_stopped")
            ):
                recovered_stopped.append(sid)
                self._telemetry_reset_at.pop(sid, None)
                if reason in {
                    "watchdog_idle_auto_stop",
                    "max_runtime_reached",
                    "session_cu_cap_reached",
                    "daily_cu_cap_reached",
                    "queue_drained_auto_stop",
                }:
                    final_sess = stop_res.get("session") or sess
                    est_saved = await self._compute_bounded_cu_saved(final_sess, now=now)
                    if est_saved > 0:
                        await self.repos.settings.increment_cu_saved(
                            est_saved, credit_key=f"watchdog:{sid}"
                        )
        return recovered_stopped, len(pending)

    async def evaluate_once(self, *, now: int | None = None) -> dict[str, Any]:
        """Run one deterministic watchdog tick: retry pending cleanups + evaluate managed running GPUs."""
        ts = now if now is not None else now_ms()
        runtime_settings = await self.repos.settings.get_all()
        enabled = bool(runtime_settings.get("watchdog_enabled", True))
        idle_minutes = max(
            1, int(runtime_settings.get("idle_minutes", self.settings.default_idle_minutes))
        )
        gpu_busy_pct = float(
            runtime_settings.get("gpu_busy_pct", self.settings.default_gpu_busy_pct)
        )
        max_runtime_min = max(
            1,
            int(
                runtime_settings.get(
                    "max_runtime_minutes", self.settings.default_max_runtime_minutes
                )
            ),
        )
        global_daily_cap = runtime_settings.get("daily_cu_cap")
        global_session_cap = runtime_settings.get("session_cu_cap")

        # 0. Persistent recovery loop for CLEANUP_PENDING/STOPPING managed sessions (P0-06!)
        stopped_sessions, retried_count = await self._retry_cleanup_pending(now=ts)

        # HARD INVARIANT (P0-09): NEVER evaluate or auto-stop quarantined external_unmanaged runtimes!
        running = await self.repos.sessions.list_running(
            provider_scope=self.settings.provider_scope,
            include_external=False,
        )
        if not running:
            self._status = {
                "enabled": enabled,
                "idle_minutes": idle_minutes,
                "gpu_busy_pct": int(gpu_busy_pct),
                "idle_seconds": 0,
                "veto_reason": None,
            }
            return {
                "checked": retried_count,
                "stopped_sessions": stopped_sessions,
                "termination_requested": len(stopped_sessions) > 0,
                "status": self.get_status(),
            }

        idle_threshold_ms = idle_minutes * 60 * 1000
        max_runtime_ms = max_runtime_min * 60 * 1000
        stale_ms = int(self.settings.telemetry_stale_s * 1000)

        daily_used = await self.repos.sessions.sum_daily_cu_used(
            utc_midnight_ms(ts), provider_scope=self.settings.provider_scope
        )
        daily_cap_breached = (
            global_daily_cap is not None and daily_used >= float(global_daily_cap)
        )

        # Round 7 P0-06: Enforce aggregate account-balance exposure across uncapped + capped sessions!
        # Evaluate uncapped sessions first so capped sessions' reserved grants are protected first.
        running_ordered = sorted(
            running, key=lambda s: (0 if s.get("cu_cap") is None else 1, int(s.get("created_at") or 0))
        )
        live_balance: float | None = None
        if self._sessions is not None:
            with contextlib.suppress(Exception):
                live_usage = await self._sessions.provider.get_usage()
                live_balance = float(live_usage.balance)
        has_bal_snap = await self.repos.cu_snapshots.has_authoritative_snapshot(
            as_of_ts=ts, provider_scope=self.settings.provider_scope
        )
        snap_balance: float | None = None
        if has_bal_snap:
            # estimated_current_balance() already anchors at latest authoritative snapshot
            # and deducts strictly post-anchor accruals — never double-subtract lifetime cu_used!
            snap_balance = await self.repos.cu_snapshots.estimated_current_balance(
                as_of_ts=ts, provider_scope=self.settings.provider_scope
            )

        eff_balance_candidates = [b for b in (live_balance, snap_balance) if b is not None]
        eff_remaining_balance: float | None = (
            min(eff_balance_candidates) if eff_balance_candidates else None
        )
        global_sess_cap_f = float(global_session_cap) if global_session_cap is not None else None

        max_idle_seconds = 0
        last_veto_reason: str | None = None

        for sess in running_ordered:
            if sess.get("external_unmanaged"):
                continue
            session_id = sess["id"]
            started_at = int(sess.get("started_at") or sess.get("created_at") or ts)

            # 1. Hard guard: aggregate daily CU cap breached
            if daily_cap_breached:
                stopped = await self._stop_with_final_gate(
                    session_id,
                    reason="daily_cu_cap_reached",
                    now=ts,
                    bypass_idle_checks=True,
                )
                if stopped:
                    stopped_sessions.append(session_id)
                continue

            # 1b. Hard guard (P0-06): aggregate account balance + other active sessions' commitments!
            if eff_remaining_balance is not None:
                other_committed = await self.repos.sessions.sum_active_reserved_cu(
                    exclude_session_id=session_id,
                    provider_scope=self.settings.provider_scope,
                    default_session_cap=global_sess_cap_f,
                )
                sess_used = float(sess.get("cu_used") or 0.0)
                over_balance = (
                    eff_remaining_balance <= 0.0
                    or (
                        other_committed > 0.0
                        and eff_remaining_balance <= other_committed
                        and (sess.get("cu_cap") is None or sess_used > 0.0)
                    )
                )
                if over_balance:
                    stopped = await self._stop_with_final_gate(
                        session_id,
                        reason="account_balance_limit_reached",
                        now=ts,
                        bypass_idle_checks=True,
                    )
                    if stopped:
                        stopped_sessions.append(session_id)
                    continue

            # 2. Hard guard: maximum runtime deadline reached
            if (ts - started_at) >= max_runtime_ms:
                stopped = await self._stop_with_final_gate(
                    session_id,
                    reason="max_runtime_reached",
                    now=ts,
                    bypass_idle_checks=True,
                )
                if stopped:
                    stopped_sessions.append(session_id)
                continue

            # 3. Hard guard: per-session OR global session CU cap reached
            eff_sess_cap = sess.get("cu_cap")
            if eff_sess_cap is None:
                eff_sess_cap = global_session_cap
            elif global_session_cap is not None:
                eff_sess_cap = min(float(eff_sess_cap), float(global_session_cap))
            if eff_sess_cap is not None and float(sess.get("cu_used") or 0.0) >= float(eff_sess_cap):
                stopped = await self._stop_with_final_gate(
                    session_id,
                    reason="session_cu_cap_reached",
                    now=ts,
                    bypass_idle_checks=True,
                )
                if stopped:
                    stopped_sessions.append(session_id)
                continue

            if not enabled:
                last_veto_reason = "watchdog_disabled"
                continue

            # 4. Veto if any batch job is RUNNING on this session (monotonic activity touch!)
            if await self.repos.batch_jobs.has_running_jobs(session_id):
                await self.repos.sessions.touch_activity_monotonic(session_id, ts)
                last_veto_reason = "active_batch_job"
                continue

            # 5. Telemetry freshness check — missing or stale MUST invalidate ALL sensors atomically under lock!
            last_probe_at = sess.get("last_probe_at")
            gpu_util = sess.get("gpu_util")
            if (
                last_probe_at is None
                or gpu_util is None
                or (ts - int(last_probe_at)) > stale_ms
            ):
                self._telemetry_reset_at[session_id] = ts
                if self._sessions is not None:
                    async with self._sessions.get_lock(session_id):
                        await self.repos.sessions.invalidate_telemetry_atomic(session_id, ts)
                else:
                    await self.repos.sessions.invalidate_telemetry_atomic(session_id, ts)
                last_veto_reason = "telemetry_stale_or_missing"
                continue

            # 6. GPU utilization signal check — active GPU vetoes shutdown!
            if float(gpu_util) >= gpu_busy_pct:
                await self.repos.sessions.update(
                    session_id,
                    {"last_gpu_busy_at": ts, "idle_since": None},
                    expected_status="RUNNING",
                )
                last_veto_reason = f"gpu_busy ({float(gpu_util):.1f}% >= {gpu_busy_pct:.0f}%)"
                continue

            # 7. Dual-signal idle calculation (HTTP/WS activity + fresh low GPU util + post-gap recovery baseline)
            last_act = max(int(sess.get("last_activity_at") or 0), started_at)
            last_gpu_busy = int(sess.get("last_gpu_busy_at") or 0)
            persisted_reset = int(sess.get("idle_reset_at") or 0)
            mem_reset = int(self._telemetry_reset_at.get(session_id, 0))
            baseline = max(last_act, last_gpu_busy, persisted_reset, mem_reset)

            idle_since = sess.get("idle_since")
            if idle_since is None or int(idle_since) < baseline:
                idle_since = baseline
                await self.repos.sessions.update(
                    session_id,
                    {"idle_since": idle_since},
                    expected_status="RUNNING",
                )

            http_idle_ms = max(0, ts - last_act)
            dual_idle_ms = max(0, ts - int(idle_since))
            effective_idle_ms = min(http_idle_ms, dual_idle_ms)
            max_idle_seconds = max(max_idle_seconds, int(effective_idle_ms // 1000))

            if http_idle_ms >= idle_threshold_ms and dual_idle_ms >= idle_threshold_ms:
                stopped = await self._stop_with_final_gate(
                    session_id,
                    reason="watchdog_idle_auto_stop",
                    now=ts,
                    bypass_idle_checks=False,
                    idle_threshold_ms=idle_threshold_ms,
                    gpu_busy_pct=gpu_busy_pct,
                    stale_ms=stale_ms,
                )
                if stopped:
                    stopped_sessions.append(session_id)
                else:
                    last_veto_reason = "final_gate_veto"

        self._status = {
            "enabled": enabled,
            "idle_minutes": idle_minutes,
            "gpu_busy_pct": int(gpu_busy_pct),
            "idle_seconds": max_idle_seconds,
            "veto_reason": last_veto_reason,
        }
        return {
            "checked": len(running) + retried_count,
            "stopped_sessions": stopped_sessions,
            "termination_requested": len(stopped_sessions) > 0,
            "status": self.get_status(),
        }

    async def _stop_with_final_gate(
        self,
        session_id: str,
        *,
        reason: str,
        now: int,
        bypass_idle_checks: bool,
        idle_threshold_ms: int = 0,
        gpu_busy_pct: float = 5.0,
        stale_ms: int = 30_000,
    ) -> bool:
        """Atomically re-verify & claim RUNNING -> STOPPING under lock; return True ONLY on confirmed STOPPED."""
        if self._sessions is None:
            return False

        lock = self._sessions.get_lock(session_id)
        async with lock:
            claimed: dict[str, Any] | None = None
            async with self.repos.db.transaction(immediate=True) as conn:
                sess = await self.repos.sessions.get(session_id, conn=conn)
                if (
                    sess is None
                    or sess["status"] != "RUNNING"
                    or sess.get("external_unmanaged")
                ):
                    return False

                if not bypass_idle_checks:
                    if await self.repos.batch_jobs.has_running_jobs(session_id, conn=conn):
                        await self.repos.sessions.update(
                            session_id, {"idle_since": None}, expected_status="RUNNING", conn=conn
                        )
                        return False

                    last_probe = sess.get("last_probe_at")
                    gpu_util = sess.get("gpu_util")
                    if (
                        last_probe is None
                        or gpu_util is None
                        or (now - int(last_probe)) > stale_ms
                        or float(gpu_util) >= gpu_busy_pct
                    ):
                        await self.repos.sessions.update(
                            session_id,
                            {"idle_since": None, "idle_reset_at": now},
                            expected_status="RUNNING",
                            conn=conn,
                        )
                        return False

                    started_at = int(sess.get("started_at") or sess.get("created_at") or now)
                    last_act = max(int(sess.get("last_activity_at") or 0), started_at)
                    persisted_reset = int(sess.get("idle_reset_at") or 0)
                    mem_reset = int(self._telemetry_reset_at.get(session_id, 0))
                    last_gpu_busy = int(sess.get("last_gpu_busy_at") or 0)
                    baseline = max(last_act, last_gpu_busy, persisted_reset, mem_reset)
                    if (now - last_act) < idle_threshold_ms or (now - baseline) < idle_threshold_ms:
                        return False

                # Atomically claim RUNNING -> STOPPING BEFORE any event or provider call!
                claimed = await self.repos.sessions.update(
                    session_id,
                    {"status": "STOPPING", "stop_reason": reason},
                    expected_status="RUNNING",
                    conn=conn,
                )

            if claimed is None:
                return False

            await self.events.publish(
                level="warn",
                event_type="watchdog.auto_stop",
                entity_id=session_id,
                owner=str(claimed.get("owner") or "local"),
                message=f"Smart Watchdog stopping runtime '{claimed['name']}' ({reason})",
                payload={"reason": reason},
            )
            stop_res = await self._sessions._stop_locked(
                claimed, reason=reason, already_claimed_stopping=True, now=now
            )

            # HARD INVARIANT (P0-06 & P2-08): Report success & compute savings ONLY AFTER
            # confirmed STOPPED using final accrued session state!
            confirmed_stopped = bool(
                stop_res.get("ok")
                and not stop_res.get("already_stopped")
                and not stop_res.get("cleanup_pending")
            )
            if not confirmed_stopped:
                return False

            final_sess = stop_res.get("session") or claimed
            est_saved = await self._compute_bounded_cu_saved(final_sess, now=now)
            if est_saved > 0:
                await self.repos.settings.increment_cu_saved(
                    est_saved, credit_key=f"watchdog:{session_id}"
                )
            self._telemetry_reset_at.pop(session_id, None)
            return True

    async def _compute_bounded_cu_saved(
        self, session: dict[str, Any], *, now: int | None = None
    ) -> float:
        """Bound estimated CU savings by rate, caps, remaining runtime deadline, AND authoritative balance."""
        rate = float(session.get("rate_per_hour") or 0.0)
        if rate <= 0:
            return 0.0
        ts = now if now is not None else now_ms()
        settings = await self.repos.settings.get_all()
        cu_used = float(session.get("cu_used") or 0.0)
        bounds: list[float] = [rate * 2.0]

        sess_cap = session.get("cu_cap")
        if sess_cap is not None:
            bounds.append(max(0.0, float(sess_cap) - cu_used))
        global_sess_cap = settings.get("session_cu_cap")
        if global_sess_cap is not None:
            bounds.append(max(0.0, float(global_sess_cap) - cu_used))
        daily_cap = settings.get("daily_cu_cap")
        if daily_cap is not None:
            daily_used = await self.repos.sessions.sum_daily_cu_used(
                utc_midnight_ms(ts), provider_scope=self.settings.provider_scope
            )
            bounds.append(max(0.0, float(daily_cap) - daily_used))

        # Bound by remaining max_runtime_minutes deadline (including 0.0 as a binding limit — P2-08!)
        max_rt_min = int(
            settings.get("max_runtime_minutes", self.settings.default_max_runtime_minutes)
        )
        started_at = int(session.get("started_at") or session.get("created_at") or ts)
        rem_rt_ms = max(0, (max_rt_min * 60 * 1000) - max(0, ts - started_at))
        bounds.append((rem_rt_ms / 3_600_000.0) * rate)

        # Bound by authoritative remaining CU balance when observed (including 0.0 as binding — P2-08!)
        has_bal = await self.repos.cu_snapshots.has_authoritative_snapshot(
            as_of_ts=ts, provider_scope=self.settings.provider_scope
        )
        if has_bal:
            est_bal = await self.repos.cu_snapshots.estimated_current_balance(
                as_of_ts=ts, provider_scope=self.settings.provider_scope
            )
            bounds.append(max(0.0, est_bal))

        return round(max(0.0, min(bounds)), 4)

    async def start_loop(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="colab-watchdog-loop")

    async def stop_loop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None
        # Cancel & await ALL pending background activity tasks BEFORE closing SQLite (Security P2-18!)
        pending_acts = list(self._activity_tasks)
        for act_task in pending_acts:
            act_task.cancel()
        if pending_acts:
            await asyncio.gather(*pending_acts, return_exceptions=True)
        self._activity_tasks.clear()

    async def _run_loop(self) -> None:
        interval = max(1.0, float(self.settings.watchdog_interval_s))
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
                break
            except asyncio.TimeoutError:
                pass
            try:
                await self.evaluate_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Watchdog loop error: %s", exc)
