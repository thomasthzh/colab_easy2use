"""Dual-signal Smart Watchdog with atomic final stop gate, persistent cleanup retries & external quarantine."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..auth.base import MICRO_CU_SCALE, cu_to_micro_cu
from ..config import Settings
from ..db.repositories import Repositories, now_ms
from .budget import utc_midnight_ms
from .events import EventBus
from .telemetry import TELEMETRY_UNKNOWN_FUSE_MS
from .usage_cache import UsageCache

if TYPE_CHECKING:
    from .sessions import SessionService
    from .tunnels import TunnelService

logger = logging.getLogger(__name__)

BUDGET_GUARD_INTERVAL_S: float = 2.0
IDLE_GUARD_INTERVAL_S: float = 10.0
CLEANUP_RECONCILER_CONCURRENCY: int = 2
CLEANUP_FAST_PHASE_MS: int = 30_000
CLEANUP_FAST_INTERVAL_S: float = 3.0
CLEANUP_BACKOFF_SCHEDULE_S: tuple[float, ...] = (5.0, 15.0, 30.0, 60.0, 120.0)
ACTIVITY_COALESCE_MIN_INTERVAL_MS: int = 2_000  # <= 0.5 SQLite writes/s/session
WATCHDOG_SAVED_STOP_REASONS: frozenset[str] = frozenset(
    {
        "watchdog_idle_auto_stop",
        "max_runtime_reached",
        "session_cu_cap_reached",
        "daily_cu_cap_reached",
        "queue_drained_auto_stop",
        "owner_daily_quota_reached",
        "owner_period_quota_reached",
        "owner_session_quota_reached",
    }
)


def _make_loop_metrics(expected_interval_ms: int) -> dict[str, Any]:
    return {
        "last_successful_completion_mono": None,
        "last_attempt_mono": None,
        "expected_interval_ms": int(expected_interval_ms),
        "stale_after_ms": max(15_000, int(expected_interval_ms) * 4),
        "consecutive_failures": 0,
        "last_duration_ms": None,
    }


class WatchdogService:
    """Decoupled Budget Guard (2s), Idle Guard (10s), and Cleanup Reconciler (conc=2, 3s->5/15/30/60/120s)."""

    def __init__(
        self,
        settings: Settings,
        repos: Repositories,
        events: EventBus,
        *,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.settings = settings
        self.repos = repos
        self.events = events
        self._rng = rng
        self._sessions: SessionService | None = None
        self._tunnels: TunnelService | None = None
        self._usage_cache: UsageCache | None = None
        self._outbox_dispatcher: Any = None
        self._last_cleanup_had_total_failure: bool = False
        self._last_cleanup_backoff_only: bool = False

        self._task: asyncio.Task[None] | None = None
        self._budget_task: asyncio.Task[None] | None = None
        self._cleanup_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._initial_ready_event = asyncio.Event()
        self._telemetry_reset_at: dict[str, int] = {}
        self._unknown_since: dict[str, int] = {}
        self._cleanup_first_seen: dict[str, int] = {}
        self._cleanup_attempts: dict[str, int] = {}
        self._cleanup_slow_attempts: dict[str, int] = {}
        self._cleanup_alerted: set[str] = set()
        self._cleanup_next_retry: dict[str, int] = {}
        self._cleanup_sem = asyncio.Semaphore(CLEANUP_RECONCILER_CONCURRENCY)
        self._last_http_activity_ms: int = 0
        self._last_coalesced_write_ms: dict[str, int] = {}
        self._activity_tasks: set[asyncio.Task[None]] = set()
        self.last_heartbeat_mono: float = 0.0
        self._loops_started: bool = False
        self._first_round_completed: bool = False
        self._on_first_round_complete: Any = None
        self.loop_metrics: dict[str, dict[str, Any]] = {
            "idle_guard": _make_loop_metrics(int(max(1.0, float(settings.watchdog_interval_s)) * 1000)),
            "budget_guard": _make_loop_metrics(int(min(BUDGET_GUARD_INTERVAL_S, max(0.5, float(settings.watchdog_interval_s))) * 1000)),
            "cleanup": _make_loop_metrics(int(min(CLEANUP_FAST_INTERVAL_S, max(0.5, float(settings.watchdog_interval_s))) * 1000)),
        }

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

    def bind_usage_cache(self, usage_cache: UsageCache) -> None:
        self._usage_cache = usage_cache

    def bind_outbox_dispatcher(self, dispatcher: Any) -> None:
        self._outbox_dispatcher = dispatcher

    def get_status(self) -> dict[str, Any]:
        return dict(self._status)

    def _record_loop_success(self, loop_name: str, started_mono: float) -> None:
        finished = time.monotonic()
        m = self.loop_metrics[loop_name]
        m["last_attempt_mono"] = started_mono
        m["last_successful_completion_mono"] = finished
        m["consecutive_failures"] = 0
        m["last_duration_ms"] = round(max(0.0, (finished - started_mono) * 1000.0), 3)
        self.last_heartbeat_mono = finished
        if not self._first_round_completed and all(
            lm["last_successful_completion_mono"] is not None for lm in self.loop_metrics.values()
        ):
            self._first_round_completed = True
            self._initial_ready_event.set()
            cb = self._on_first_round_complete
            if callable(cb):
                with contextlib.suppress(Exception):
                    cb()

    async def wait_initial_ready(self, timeout_s: float = 1.0) -> bool:
        """Await first successful completion across all 3 watchdog loops (prevents cold-start 503)."""
        if self._first_round_completed:
            return True
        try:
            await asyncio.wait_for(self._initial_ready_event.wait(), timeout=max(0.05, float(timeout_s)))
            return True
        except asyncio.TimeoutError:
            return False

    def _record_loop_failure(self, loop_name: str, started_mono: float) -> None:
        finished = time.monotonic()
        m = self.loop_metrics[loop_name]
        m["last_attempt_mono"] = started_mono
        m["consecutive_failures"] = int(m["consecutive_failures"]) + 1
        m["last_duration_ms"] = round(max(0.0, (finished - started_mono) * 1000.0), 3)
        # NEVER update last_successful_completion_mono on error!

    def get_protection_status(
        self,
        *,
        now_mono: float | None = None,
        deployment_role: str = "active",
        stop_all_in_progress: bool = False,
        emergency_stop_locked: bool = False,
    ) -> dict[str, Any]:
        """Evaluate 3-loop watchdog liveness & paid-start gate (BE-07 / AL-P1-06)."""
        now_t = time.monotonic() if now_mono is None else float(now_mono)
        loops_report: dict[str, dict[str, Any]] = {}
        stale_loops: list[str] = []
        loop_tasks: dict[str, asyncio.Task[None] | None] = {
            "idle_guard": self._task,
            "budget_guard": self._budget_task,
            "cleanup": self._cleanup_task,
        }

        for name, m in self.loop_metrics.items():
            last_ok = m["last_successful_completion_mono"]
            stale_after = int(m["stale_after_ms"])
            age_ms = round(max(0.0, (now_t - float(last_ok)) * 1000.0), 2) if last_ok is not None else None
            task_obj = loop_tasks.get(name)
            task_dead = self._loops_started and (task_obj is None or task_obj.done())
            is_stale = False
            if task_dead:
                is_stale = True
            elif int(m["consecutive_failures"]) > 0 and name == "cleanup" and self._last_cleanup_had_total_failure:
                is_stale = True
            elif last_ok is None:
                # When background loops are active (or active non-mock mode), not-ready until first completion!
                if (
                    self._loops_started
                    or int(m["consecutive_failures"]) > 0
                    or (deployment_role == "active" and not self.settings.mock_mode)
                ):
                    is_stale = True
            elif age_ms is not None and age_ms > stale_after:
                is_stale = True
            if is_stale:
                stale_loops.append(name)
            loops_report[name] = {
                "last_successful_completion_mono": last_ok,
                "last_attempt_mono": m["last_attempt_mono"],
                "expected_interval_ms": int(m["expected_interval_ms"]),
                "stale_after_ms": stale_after,
                "consecutive_failures": int(m["consecutive_failures"]),
                "last_duration_ms": m["last_duration_ms"],
                "age_ms": age_ms,
                "task_alive": (not task_dead) if self._loops_started else None,
                "healthy": not is_stale,
            }

        if deployment_role == "preview":
            return {
                "ok": True,
                "accept_paid_starts": False,
                "reason": "preview_mode",
                "loops": loops_report,
            }
        if stop_all_in_progress:
            return {
                "ok": False,
                "accept_paid_starts": False,
                "reason": "stop_all_in_progress",
                "loops": loops_report,
            }
        if emergency_stop_locked:
            return {
                "ok": False,
                "accept_paid_starts": False,
                "reason": "emergency_stop_locked",
                "loops": loops_report,
            }
        if stale_loops:
            return {
                "ok": False,
                "accept_paid_starts": False,
                "reason": f"loop_stale:{','.join(stale_loops)}",
                "loops": loops_report,
            }
        return {
            "ok": True,
            "accept_paid_starts": True,
            "reason": None,
            "loops": loops_report,
        }

    def record_activity(
        self,
        *,
        source: str = "http",
        session_id: str | None = None,
        now: int | None = None,
    ) -> None:
        """Memory-coalesced activity recording (<= 0.5 writes/s/session, never bumping revision)."""
        ts = now if now is not None else now_ms()
        self._last_http_activity_ms = max(self._last_http_activity_ms, ts)
        resolved_sid = session_id
        if resolved_sid is None and self._tunnels is not None and source.startswith("proxy:"):
            resolved_sid = self._tunnels.active_session_id
        if resolved_sid is not None:
            last_w = self._last_coalesced_write_ms.get(resolved_sid, 0)
            if (ts - last_w) < ACTIVITY_COALESCE_MIN_INTERVAL_MS:
                return
            self._last_coalesced_write_ms[resolved_sid] = ts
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
        """Awaitable monotonic activity update without bumping `sessions_ledger.revision`."""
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
            self._last_coalesced_write_ms[sid] = max(self._last_coalesced_write_ms.get(sid, 0), ts)
            if self._sessions is not None:
                async with self._sessions.session_lock(sid):
                    await self.repos.sessions.touch_activity_coalesced(sid, ts)
            else:
                await self.repos.sessions.touch_activity_coalesced(sid, ts)

    def clear_session(self, session_id: str) -> None:
        self._telemetry_reset_at.pop(session_id, None)
        self._unknown_since.pop(session_id, None)
        self._cleanup_first_seen.pop(session_id, None)
        self._cleanup_attempts.pop(session_id, None)
        self._cleanup_slow_attempts.pop(session_id, None)
        self._cleanup_alerted.discard(session_id)
        self._cleanup_next_retry.pop(session_id, None)
        self._last_coalesced_write_ms.pop(session_id, None)

    def _prune_dead_sessions(self, live_session_ids: set[str]) -> None:
        tracked = (
            set(self._telemetry_reset_at.keys())
            | set(self._unknown_since.keys())
            | set(self._cleanup_first_seen.keys())
            | set(self._cleanup_attempts.keys())
            | set(self._cleanup_slow_attempts.keys())
            | set(self._cleanup_alerted)
            | set(self._cleanup_next_retry.keys())
            | set(self._last_coalesced_write_ms.keys())
        )
        for dead_sid in tracked - live_session_ids:
            self.clear_session(dead_sid)

    async def _check_owner_personal_quota(
        self,
        sess: dict[str, Any],
        *,
        ts: int,
        global_max_runtime_min: int,
        global_idle_min: int,
    ) -> tuple[str | None, int, int]:
        """Enforce per-owner `user_quotas` caps, expiry, compute_enabled & access_epoch (BE-P0-08 / AL-P0-05)."""
        owner = str(sess.get("billing_owner") or sess.get("owner") or "local")
        q_row = await self.repos.user_quotas.get(owner)
        if q_row is None:
            return None, global_max_runtime_min, global_idle_min

        profile = self.repos.user_quotas.dict_to_profile(q_row)
        eff_max_runtime = (
            min(global_max_runtime_min, int(profile.max_runtime_minutes))
            if profile.max_runtime_minutes is not None
            else global_max_runtime_min
        )
        eff_idle = (
            min(global_idle_min, int(profile.max_idle_minutes))
            if profile.max_idle_minutes is not None
            else global_idle_min
        )

        if not profile.compute_enabled:
            return "owner_compute_disabled", eff_max_runtime, eff_idle
        if int(profile.access_epoch) > int(sess.get("access_epoch") or 1):
            return "owner_access_epoch_revoked", eff_max_runtime, eff_idle
        if profile.expires_at_ms is not None and ts >= int(profile.expires_at_ms):
            return "owner_quota_expired", eff_max_runtime, eff_idle

        sess_used_uc = cu_to_micro_cu(float(sess.get("cu_used_exact") or sess.get("cu_used") or 0.0))
        sess_stop_buf_uc = max(0, int(sess.get("stop_buffer_uc") or 0))
        # Explicit session cap triggers strictly at U >= Q (buffered by +G reserved upfront, AL-P0-05)
        if profile.session_cu_cap_uc is not None and sess_used_uc >= int(profile.session_cu_cap_uc):
            return "owner_session_quota_reached", eff_max_runtime, eff_idle

        # Aggregate daily & period caps trigger at cap - G (reserve 90s release cushion BEFORE breach, AL-P0-05)
        if profile.daily_cu_cap_uc is not None:
            daily_used_uc = await self.repos.sessions.sum_ledger_consumed_uc(
                since_ms=utc_midnight_ms(ts),
                owner=owner,
                provider_scope=self.settings.provider_scope,
            )
            if (daily_used_uc + sess_stop_buf_uc) >= int(profile.daily_cu_cap_uc):
                return "owner_daily_quota_reached", eff_max_runtime, eff_idle

        if profile.period_cu_cap_uc is not None:
            total_used_uc = await self.repos.sessions.sum_ledger_consumed_uc(
                since_ms=None,
                owner=owner,
                provider_scope=self.settings.provider_scope,
            )
            if (total_used_uc + sess_stop_buf_uc) >= int(profile.period_cu_cap_uc):
                return "owner_period_quota_reached", eff_max_runtime, eff_idle

        return None, eff_max_runtime, eff_idle

    async def _is_non_admin_session(self, sess: dict[str, Any]) -> bool:
        """Identify non-admin member sessions subject to optional COLAB_OWNER_FLOOR_CU.

        CRIT-P1-01: In plugin/token mode, never misclassify an owner/admin session without a
        user_quotas override row as non-admin (which would kill the owner's own GPU).
        """
        owner = str(sess.get("billing_owner") or sess.get("owner") or "local")
        if owner == "local":
            return False
        if bool(sess.get("owner_is_admin", False)):
            return False
        q_row = await self.repos.user_quotas.get(owner)
        if q_row is not None:
            return str(q_row.get("plan_name") or "").strip().lower() != "admin"
        return False

    async def _resolve_effective_balance(
        self,
        running_ordered: list[dict[str, Any]],
        *,
        ts: int,
        global_sess_cap_f: float | None,
    ) -> float | None:
        live_balance: float | None = None
        live_updated_at: int = 0
        if self._sessions is not None:
            with contextlib.suppress(Exception):
                active_rate = sum(float(s.get("rate_per_hour") or 0.0) for s in running_ordered)
                total_active_cu_used = sum(
                    float(s.get("cu_used") or 0.0)
                    for s in running_ordered
                    if not s.get("external_unmanaged")
                )
                default_cap_uc = (
                    cu_to_micro_cu(global_sess_cap_f)
                    if global_sess_cap_f is not None
                    else None
                )
                total_active_reserved_uc, _ = await self.repos.sessions.sum_active_reserved_uc(
                    provider_scope=self.settings.provider_scope,
                    default_session_cap_uc=default_cap_uc,
                )
                total_active_reserved = total_active_reserved_uc / MICRO_CU_SCALE
                if self._usage_cache is not None:
                    live_usage = await self._usage_cache.get(
                        active_rate_per_hour=active_rate,
                        active_sessions=len(running_ordered),
                        now_ms=ts,
                    )
                    live_updated_at = int(getattr(live_usage, "updated_at", 0) or 0)
                    live_balance = float(
                        self._usage_cache.interpolate_balance(
                            active_rate_per_hour=active_rate, now_ms=ts
                        )
                    )
                    if (
                        total_active_cu_used > 0.0
                        and (live_balance - total_active_cu_used) <= total_active_reserved
                    ) or (
                        total_active_reserved > 0.0 and live_balance <= total_active_reserved
                    ):
                        live_usage = await self._usage_cache.get(
                            force=True,
                            active_rate_per_hour=active_rate,
                            active_sessions=len(running_ordered),
                            now_ms=ts,
                        )
                        live_updated_at = int(getattr(live_usage, "updated_at", 0) or ts)
                        live_balance = float(live_usage.balance)
                else:
                    live_usage = await self._sessions.provider.get_usage()
                    live_updated_at = int(getattr(live_usage, "updated_at", 0) or ts)
                    live_balance = float(live_usage.balance)
        latest_auth = await self.repos.cu_snapshots.latest_authoritative(
            provider_scope=self.settings.provider_scope
        )
        snap_balance: float | None = None
        snap_ts: int = 0
        if latest_auth is not None:
            snap_ts = int(latest_auth.get("sampled_at") or 0)
            snap_balance = await self.repos.cu_snapshots.estimated_current_balance(
                as_of_ts=ts, provider_scope=self.settings.provider_scope
            )
        # AL-P1-07: Compare authoritative timestamps so a stale cached live_balance never overrides a fresher snapshot
        if live_balance is not None and snap_balance is not None:
            if live_updated_at > 0 and snap_ts > live_updated_at:
                return snap_balance
            return min(live_balance, snap_balance)
        return live_balance if live_balance is not None else snap_balance

    def _compute_cleanup_backoff_ms(
        self,
        session_id: str,
        now_done_ms: int,
        *,
        failure_since_ms: int | None = None,
    ) -> tuple[int, bool]:
        """Compute completion-time retry backoff (fast 3s x 10 / 30s -> slow 5..120s w/ jitter, AL-P1-05)."""
        if failure_since_ms is not None and failure_since_ms > 0:
            first_seen = self._cleanup_first_seen.setdefault(session_id, failure_since_ms)
        else:
            first_seen = self._cleanup_first_seen.setdefault(session_id, now_done_ms)
        fast_attempts = self._cleanup_attempts.get(session_id, 0)
        if (now_done_ms - first_seen) < CLEANUP_FAST_PHASE_MS and fast_attempts < 10:
            self._cleanup_attempts[session_id] = fast_attempts + 1
            return int(CLEANUP_FAST_INTERVAL_S * 1000), False

        slow_idx = self._cleanup_slow_attempts.get(session_id, 0)
        base_s = CLEANUP_BACKOFF_SCHEDULE_S[min(slow_idx, len(CLEANUP_BACKOFF_SCHEDULE_S) - 1)]
        self._cleanup_slow_attempts[session_id] = slow_idx + 1
        jitter_mult = 0.85 + (0.30 * max(0.0, min(1.0, float(self._rng()))))
        return max(1000, int(round(base_s * jitter_mult * 1000.0))), True

    async def evaluate_once(
        self,
        *,
        now: int | None = None,
        include_cleanup: bool | None = None,
    ) -> dict[str, Any]:
        """Run one deterministic watchdog tick evaluating managed running GPUs.

        When the dedicated Cleanup Reconciler loop (`reconcile_cleanup_once`) is running (or
        `include_cleanup=False`), `evaluate_once()` does NOT perform synchronous cleanup retries.
        """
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

        # Cleanup retries are handled by dedicated reconcile_cleanup_once() loop in production
        # (`_run_loop()` always calls `evaluate_once(include_cleanup=False)`). Only delegate to
        # `reconcile_cleanup_once(now=ts)` when explicitly requested or in deterministic single-tick
        # test invocations (`now is not None` or cleanup loop not running).
        run_cleanup = (
            bool(include_cleanup)
            if include_cleanup is not None
            else (now is not None or self._cleanup_task is None or self._cleanup_task.done())
        )
        stopped_sessions: list[str] = []
        retried_count = 0
        if run_cleanup:
            stopped_sessions = await self.reconcile_cleanup_once(now=ts)
            retried_count = len(stopped_sessions)

        # HARD INVARIANT (P0-09): NEVER evaluate or auto-stop quarantined external_unmanaged runtimes!
        running = await self.repos.sessions.list_running(
            provider_scope=self.settings.provider_scope,
            include_external=False,
        )
        pending_after_retry = await self.repos.sessions.list_cleanup_pending(
            provider_scope=self.settings.provider_scope
        )
        self._prune_dead_sessions(
            {str(s["id"]) for s in running} | {str(s["id"]) for s in pending_after_retry}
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
        global_sess_cap_f = float(global_session_cap) if global_session_cap is not None else None
        eff_remaining_balance = await self._resolve_effective_balance(
            running_ordered, ts=ts, global_sess_cap_f=global_sess_cap_f
        )

        max_idle_seconds = 0
        last_veto_reason: str | None = None

        for sess in running_ordered:
            if sess.get("external_unmanaged"):
                continue
            session_id = sess["id"]
            started_at = int(sess.get("started_at") or sess.get("created_at") or ts)

            # 0b. Hard guard (BE-P0-08): Per-owner user_quotas enforcement
            personal_stop_reason, eff_max_runtime_min, eff_owner_idle_min = (
                await self._check_owner_personal_quota(
                    sess,
                    ts=ts,
                    global_max_runtime_min=max_runtime_min,
                    global_idle_min=idle_minutes,
                )
            )
            if personal_stop_reason is not None:
                stopped = await self._stop_with_final_gate(
                    session_id,
                    reason=personal_stop_reason,
                    now=ts,
                    bypass_idle_checks=True,
                )
                if stopped:
                    stopped_sessions.append(session_id)
                continue

            # 1. Hard guard: aggregate daily CU cap breached (deducting stop_buffer_uc G, AL-P0-05)
            sess_stop_buf_uc = max(0, int(sess.get("stop_buffer_uc") or 0))
            sess_daily_breached = daily_cap_breached or (
                global_daily_cap is not None
                and (cu_to_micro_cu(daily_used) + sess_stop_buf_uc) >= cu_to_micro_cu(float(global_daily_cap))
            )
            if sess_daily_breached:
                stopped = await self._stop_with_final_gate(
                    session_id,
                    reason="daily_cu_cap_reached",
                    now=ts,
                    bypass_idle_checks=True,
                )
                if stopped:
                    stopped_sessions.append(session_id)
                continue

            # 1b. Hard guard (P0-06 / AL-P0-05): aggregate account balance + other commitments + G + optional non-admin owner_floor_cu
            if eff_remaining_balance is not None:
                default_cap_uc = (
                    cu_to_micro_cu(global_sess_cap_f)
                    if global_sess_cap_f is not None
                    else None
                )
                other_committed_uc, _ = await self.repos.sessions.sum_active_reserved_uc(
                    exclude_session_id=session_id,
                    provider_scope=self.settings.provider_scope,
                    default_session_cap_uc=default_cap_uc,
                )
                eff_bal_uc = cu_to_micro_cu(eff_remaining_balance)
                sess_used = float(sess.get("cu_used") or 0.0)
                owner_floor_cfg = getattr(self.settings, "owner_floor_cu", None)
                floor_breached = False
                if (
                    owner_floor_cfg is not None
                    and float(owner_floor_cfg) > 0.0
                    and await self._is_non_admin_session(sess)
                ):
                    floor_uc = cu_to_micro_cu(float(owner_floor_cfg))
                    if (eff_bal_uc - other_committed_uc - sess_stop_buf_uc) <= floor_uc:
                        floor_breached = True
                over_balance = (
                    eff_bal_uc <= 0
                    or (eff_bal_uc - other_committed_uc) <= sess_stop_buf_uc
                    or (
                        other_committed_uc > 0
                        and eff_bal_uc <= other_committed_uc
                        and (sess.get("cu_cap") is None or sess_used > 0.0)
                    )
                )
                if floor_breached or over_balance:
                    stopped = await self._stop_with_final_gate(
                        session_id,
                        reason="shared_capacity_unavailable" if (floor_breached and not over_balance) else "account_balance_limit_reached",
                        now=ts,
                        bypass_idle_checks=True,
                    )
                    if stopped:
                        stopped_sessions.append(session_id)
                    continue

            # 2. Hard guard: maximum runtime deadline reached (honors stricter owner quota max_runtime_minutes)
            eff_max_runtime_ms = max(1, eff_max_runtime_min) * 60 * 1000
            if (ts - started_at) >= eff_max_runtime_ms:
                stopped = await self._stop_with_final_gate(
                    session_id,
                    reason="max_runtime_reached",
                    now=ts,
                    bypass_idle_checks=True,
                )
                if stopped:
                    stopped_sessions.append(session_id)
                continue

            # 3. Hard guard: explicit per-session OR global session CU cap triggers strictly at U >= Q (AL-P0-05)
            eff_sess_cap = sess.get("cu_cap")
            if eff_sess_cap is None:
                eff_sess_cap = global_session_cap
            elif global_session_cap is not None:
                eff_sess_cap = min(float(eff_sess_cap), float(global_session_cap))
            if eff_sess_cap is not None and cu_to_micro_cu(float(sess.get("cu_used_exact") or sess.get("cu_used") or 0.0)) >= cu_to_micro_cu(float(eff_sess_cap)):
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

            # 5. Telemetry freshness check + 600s unknown_since blackout fuse
            last_probe_at = sess.get("last_probe_at")
            gpu_util = sess.get("gpu_util")
            if (
                last_probe_at is None
                or gpu_util is None
                or (ts - int(last_probe_at)) > stale_ms
            ):
                unknown_start = self._unknown_since.setdefault(session_id, ts)
                if self._sessions is not None:
                    tel_unknown = self._sessions.telemetry.get_unknown_since(session_id)
                    if tel_unknown is not None:
                        unknown_start = min(unknown_start, tel_unknown)
                        self._unknown_since[session_id] = unknown_start

                self._telemetry_reset_at[session_id] = ts
                if self._sessions is not None:
                    async with self._sessions.session_lock(session_id):
                        await self.repos.sessions.invalidate_telemetry_atomic(session_id, ts)
                else:
                    await self.repos.sessions.invalidate_telemetry_atomic(session_id, ts)

                # Hard 600s telemetry blackout fuse: stop runaway blind GPU if telemetry stays dark >= 600s
                if (ts - unknown_start) >= TELEMETRY_UNKNOWN_FUSE_MS:
                    stopped = await self._stop_with_final_gate(
                        session_id,
                        reason="telemetry_blackout_fuse",
                        now=ts,
                        bypass_idle_checks=True,
                    )
                    if stopped:
                        stopped_sessions.append(session_id)
                        self._unknown_since.pop(session_id, None)
                    continue

                last_veto_reason = "telemetry_stale_or_missing"
                continue

            self._unknown_since.pop(session_id, None)

            # 6. GPU utilization signal check (raw + time-adaptive EMA hysteresis) — active GPU vetoes shutdown!
            ema_busy = (
                self._sessions.telemetry.is_gpu_ema_busy(session_id)
                if self._sessions is not None
                else False
            )
            if float(gpu_util) >= gpu_busy_pct or ema_busy:
                await self.repos.sessions.update(
                    session_id,
                    {"last_gpu_busy_at": ts, "idle_since": None},
                    expected_status="RUNNING",
                )
                last_veto_reason = f"gpu_busy ({float(gpu_util):.1f}% >= {gpu_busy_pct:.0f}%)"
                continue

            # Tiered idle threshold: honor per-session quota/tier cap when stricter than global default
            sess_idle_min = eff_owner_idle_min
            if idle_minutes == self.settings.default_idle_minutes:
                sess_idle_min = min(
                    eff_owner_idle_min,
                    self.settings.idle_minutes_for(str(sess.get("accelerator") or "L4")),
                )
            eff_idle_threshold_ms = max(1, sess_idle_min) * 60 * 1000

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

            if http_idle_ms >= eff_idle_threshold_ms and dual_idle_ms >= eff_idle_threshold_ms:
                stopped = await self._stop_with_final_gate(
                    session_id,
                    reason="watchdog_idle_auto_stop",
                    now=ts,
                    bypass_idle_checks=False,
                    idle_threshold_ms=eff_idle_threshold_ms,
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

        async with self._sessions.session_lock(session_id):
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
                    ema_busy = (
                        self._sessions.telemetry.is_gpu_ema_busy(session_id)
                        if self._sessions is not None
                        else False
                    )
                    if (
                        last_probe is None
                        or gpu_util is None
                        or (now - int(last_probe)) > stale_ms
                        or float(gpu_util) >= gpu_busy_pct
                        or ema_busy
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

    async def evaluate_budget_guard_once(self, *, now: int | None = None) -> list[str]:
        """Fast 2s Budget Guard evaluating personal quotas, hard CU caps, account balance, owner_floor_cu, and max_runtime."""
        ts = now if now is not None else now_ms()
        running = await self.repos.sessions.list_running(
            provider_scope=self.settings.provider_scope,
            include_external=False,
        )
        if not running:
            return []
        runtime_settings = await self.repos.settings.get_all()
        global_daily_cap = runtime_settings.get("daily_cu_cap")
        global_session_cap = runtime_settings.get("session_cu_cap")
        global_sess_cap_f = float(global_session_cap) if global_session_cap is not None else None
        max_runtime_min = max(
            1, int(runtime_settings.get("max_runtime_minutes", self.settings.default_max_runtime_minutes))
        )
        idle_minutes = max(
            1, int(runtime_settings.get("idle_minutes", self.settings.default_idle_minutes))
        )
        daily_used = await self.repos.sessions.sum_daily_cu_used(
            utc_midnight_ms(ts), provider_scope=self.settings.provider_scope
        )
        daily_used_uc = cu_to_micro_cu(daily_used)
        global_daily_cap_uc = (
            cu_to_micro_cu(float(global_daily_cap)) if global_daily_cap is not None else None
        )
        running_ordered = sorted(
            running, key=lambda s: (0 if s.get("cu_cap") is None else 1, int(s.get("created_at") or 0))
        )
        eff_remaining_balance = await self._resolve_effective_balance(
            running_ordered, ts=ts, global_sess_cap_f=global_sess_cap_f
        )

        stopped: list[str] = []
        for sess in running_ordered:
            sid = sess["id"]
            started_at = int(sess.get("started_at") or sess.get("created_at") or ts)
            sess_stop_buf_uc = max(0, int(sess.get("stop_buffer_uc") or 0))
            personal_reason, eff_max_rt_min, _ = await self._check_owner_personal_quota(
                sess,
                ts=ts,
                global_max_runtime_min=max_runtime_min,
                global_idle_min=idle_minutes,
            )
            eff_max_runtime_ms = max(1, eff_max_rt_min) * 60 * 1000
            reason: str | None = personal_reason
            if (
                reason is None
                and global_daily_cap_uc is not None
                and (daily_used_uc + sess_stop_buf_uc) >= global_daily_cap_uc
            ):
                reason = "daily_cu_cap_reached"
            if reason is None and eff_remaining_balance is not None:
                default_cap_uc = (
                    cu_to_micro_cu(global_sess_cap_f)
                    if global_sess_cap_f is not None
                    else None
                )
                other_committed_uc, _ = await self.repos.sessions.sum_active_reserved_uc(
                    exclude_session_id=sid,
                    provider_scope=self.settings.provider_scope,
                    default_session_cap_uc=default_cap_uc,
                )
                eff_bal_uc = cu_to_micro_cu(eff_remaining_balance)
                sess_used = float(sess.get("cu_used") or 0.0)
                owner_floor_cfg = getattr(self.settings, "owner_floor_cu", None)
                if (
                    eff_bal_uc <= 0
                    or (eff_bal_uc - other_committed_uc) <= sess_stop_buf_uc
                    or (
                        other_committed_uc > 0
                        and eff_bal_uc <= other_committed_uc
                        and (sess.get("cu_cap") is None or sess_used > 0.0)
                    )
                ):
                    reason = "account_balance_limit_reached"
                elif (
                    owner_floor_cfg is not None
                    and float(owner_floor_cfg) > 0.0
                    and await self._is_non_admin_session(sess)
                    and (eff_bal_uc - other_committed_uc - sess_stop_buf_uc)
                    <= cu_to_micro_cu(float(owner_floor_cfg))
                ):
                    reason = "shared_capacity_unavailable"
            if reason is None and (ts - started_at) >= eff_max_runtime_ms:
                reason = "max_runtime_reached"
            if reason is None:
                eff_cap = sess.get("cu_cap")
                if eff_cap is None:
                    eff_cap = global_session_cap
                elif global_session_cap is not None:
                    eff_cap = min(float(eff_cap), float(global_session_cap))
                # AL-P0-05: Explicit session cap triggers strictly at U >= Q (buffered by +G reserved upfront)
                if eff_cap is not None and cu_to_micro_cu(
                    float(sess.get("cu_used_exact") or sess.get("cu_used") or 0.0)
                ) >= cu_to_micro_cu(float(eff_cap)):
                    reason = "session_cu_cap_reached"
            if reason is not None:
                if await self._stop_with_final_gate(
                    sid, reason=reason, now=ts, bypass_idle_checks=True
                ):
                    stopped.append(sid)
        return stopped

    async def reconcile_cleanup_once(self, *, now: int | None = None) -> list[str]:
        """Bounded-concurrency (conc=2) Cleanup Reconciler with fast 3s x 10 -> slow 5..120s jittered backoff."""
        self._last_cleanup_backoff_only = False
        if self._sessions is None:
            self._last_cleanup_had_total_failure = False
            return []
        ts = now if now is not None else now_ms()
        pending = await self.repos.sessions.list_cleanup_pending(
            provider_scope=self.settings.provider_scope
        )
        if not pending:
            self._last_cleanup_had_total_failure = False
            return []

        with contextlib.suppress(Exception):
            await self._sessions.telemetry.accrue_pending_cleanup_sessions(now=ts)

        due = [
            s
            for s in pending
            if not s.get("external_unmanaged")
            and ts >= self._cleanup_next_retry.get(s["id"], 0)
        ]
        if not due:
            # AL-P0-09: Pending sessions are strictly in backoff — do NOT whitewash prior total failures!
            self._last_cleanup_backoff_only = True
            return []

        self._last_cleanup_had_total_failure = False
        recovered: list[str] = []
        attempted = 0
        failed = 0

        async def _schedule_retry(sess: dict[str, Any], sid: str, reason: str, err_detail: str) -> None:
            done_ts = ts if now is not None else now_ms()
            failure_since = int(
                sess.get("stop_requested_at_ms")
                or sess.get("stop_decided_at_ms")
                or self._cleanup_first_seen.get(sid)
                or done_ts
            )
            backoff_ms, entered_slow = self._compute_cleanup_backoff_ms(
                sid, done_ts, failure_since_ms=failure_since
            )
            self._cleanup_next_retry[sid] = done_ts + backoff_ms
            if entered_slow and sid not in self._cleanup_alerted:
                self._cleanup_alerted.add(sid)
                with contextlib.suppress(Exception):
                    await self.events.publish(
                        level="error",
                        event_type="cleanup_pending_alert",
                        entity_id=sid,
                        owner=str(sess.get("owner") or "local"),
                        message=f"Runtime '{sess.get('name', sid)}' stuck in CLEANUP_PENDING; entered slow backoff.",
                        payload={"reason": reason, "error": err_detail[:240], "backoff_ms": backoff_ms},
                    )
                if self._outbox_dispatcher is not None:
                    from .notifications import NotificationEvent

                    with contextlib.suppress(Exception):
                        await self._outbox_dispatcher.enqueue_notification(
                            NotificationEvent(
                                event_type="cleanup_pending_alert",
                                principal_id=str(sess.get("owner") or "local"),
                                dedupe_key=f"cleanup_pending_alert:{sid}",
                                occurred_at_ms=done_ts,
                                payload={
                                    "session_id": sid,
                                    "session_name": sess.get("name"),
                                    "reason": reason,
                                },
                            )
                        )

        async def _reconcile_one(sess: dict[str, Any]) -> None:
            nonlocal attempted, failed
            sid = sess["id"]
            async with self._cleanup_sem:
                attempted += 1
                reason = str(sess.get("stop_reason") or "cleanup_retry")
                try:
                    res = await self._sessions.stop_session(
                        session_id=sid, reason=reason, now=ts
                    )
                except Exception as exc:
                    failed += 1
                    logger.warning("Cleanup reconciler failed for %s: %s", sid, exc)
                    await _schedule_retry(sess, sid, reason, str(exc))
                    return
                if res.get("ok") and not res.get("cleanup_pending"):
                    recovered.append(sid)
                    if not res.get("already_stopped") and reason in WATCHDOG_SAVED_STOP_REASONS:
                        final_sess = res.get("session") or sess
                        est_saved = await self._compute_bounded_cu_saved(final_sess, now=ts)
                        if est_saved > 0:
                            await self.repos.settings.increment_cu_saved(
                                est_saved, credit_key=f"watchdog:{sid}"
                            )
                    if self._outbox_dispatcher is not None:
                        from .notifications import NotificationEvent

                        with contextlib.suppress(Exception):
                            await self._outbox_dispatcher.enqueue_notification(
                                NotificationEvent(
                                    event_type="cleanup_recovered",
                                    principal_id=str(sess.get("owner") or "local"),
                                    dedupe_key=f"cleanup_recovered:{sid}",
                                    occurred_at_ms=ts,
                                    payload={
                                        "session_id": sid,
                                        "session_name": sess.get("name"),
                                        "reason": reason,
                                    },
                                )
                            )
                    self.clear_session(sid)
                else:
                    failed += 1
                    logger.warning(
                        "Cleanup reconciler returned non-terminal result for %s: ok=%s cleanup_pending=%s error=%s",
                        sid,
                        res.get("ok"),
                        res.get("cleanup_pending"),
                        res.get("error"),
                    )
                    await _schedule_retry(sess, sid, reason, str(res.get("error") or "cleanup_pending"))

        results = await asyncio.gather(*(_reconcile_one(s) for s in due), return_exceptions=True)
        for res_item in results:
            if isinstance(res_item, Exception):
                failed += 1
                logger.warning("Unexpected exception in cleanup reconciler task: %s", res_item)
        self._last_cleanup_had_total_failure = attempted > 0 and failed >= attempted
        return recovered

    async def start_loop(self) -> None:
        self._stop_event.clear()
        self._loops_started = True
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run_loop(), name="colab-watchdog-idle-loop")
        if self._budget_task is None or self._budget_task.done():
            self._budget_task = asyncio.create_task(
                self._run_budget_loop(), name="colab-watchdog-budget-loop"
            )
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.create_task(
                self._run_cleanup_loop(), name="colab-watchdog-cleanup-loop"
            )

    async def stop_loop(self) -> None:
        self._stop_event.set()
        self._loops_started = False
        for attr in ("_task", "_budget_task", "_cleanup_task"):
            t = getattr(self, attr, None)
            if t is not None:
                t.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t
                setattr(self, attr, None)
        pending_acts = list(self._activity_tasks)
        for act_task in pending_acts:
            act_task.cancel()
        if pending_acts:
            await asyncio.gather(*pending_acts, return_exceptions=True)
        self._activity_tasks.clear()

    async def _run_budget_loop(self) -> None:
        interval = min(BUDGET_GUARD_INTERVAL_S, max(0.5, float(self.settings.watchdog_interval_s)))
        first_run = True
        while not self._stop_event.is_set():
            if not first_run:
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
                    break
                except asyncio.TimeoutError:
                    pass
            first_run = False
            t0 = time.monotonic()
            try:
                await self.evaluate_budget_guard_once()
                self._record_loop_success("budget_guard", t0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._record_loop_failure("budget_guard", t0)
                logger.warning("Budget guard loop error: %s", exc)

    async def _run_cleanup_loop(self) -> None:
        interval = min(CLEANUP_FAST_INTERVAL_S, max(0.5, float(self.settings.watchdog_interval_s)))
        first_run = True
        while not self._stop_event.is_set():
            if not first_run:
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
                    break
                except asyncio.TimeoutError:
                    pass
            first_run = False
            t0 = time.monotonic()
            try:
                await self.reconcile_cleanup_once()
                if self._last_cleanup_had_total_failure:
                    self._record_loop_failure("cleanup", t0)
                elif self._last_cleanup_backoff_only:
                    # AL-P0-09: Update last_attempt_mono ONLY; NEVER whitewash consecutive_failures during backoff!
                    m = self.loop_metrics["cleanup"]
                    m["last_attempt_mono"] = t0
                    m["last_duration_ms"] = round(max(0.0, (time.monotonic() - t0) * 1000.0), 3)
                else:
                    self._record_loop_success("cleanup", t0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._record_loop_failure("cleanup", t0)
                logger.warning("Cleanup reconciler loop error: %s", exc)

    async def _run_loop(self) -> None:
        interval = max(1.0, float(self.settings.watchdog_interval_s))
        first_run = True
        while not self._stop_event.is_set():
            if not first_run:
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
                    break
                except asyncio.TimeoutError:
                    pass
            first_run = False
            t0 = time.monotonic()
            try:
                await self.evaluate_once(include_cleanup=False)
                self._record_loop_success("idle_guard", t0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._record_loop_failure("idle_guard", t0)
                logger.warning("Watchdog loop error: %s", exc)
