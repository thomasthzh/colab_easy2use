"""GPU telemetry sampler with monotonic CU accounting, multi-day UTC splitting, and out-of-order rejection."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..config import Settings
from ..db.repositories import Repositories, now_ms
from ..providers.base import ColabProvider, TelemetrySample
from .budget import utc_midnight_ms
from .events import EventBus
from .usage_cache import UsageCache

if TYPE_CHECKING:
    from .sessions import SessionService

logger = logging.getLogger(__name__)

_MS_PER_DAY = 86_400_000
GPU_EMA_TAU_S: float = 30.0
GPU_EMA_ENTER_PCT: float = 5.0
GPU_EMA_ENTER_HOLD_MS: int = 15_000
GPU_EMA_EXIT_PCT: float = 2.0
GPU_EMA_EXIT_HOLD_MS: int = 60_000
GPU_BURST_PCT: float = 25.0
GPU_BURST_HOLD_MS: int = 90_000
TELEMETRY_UNKNOWN_FUSE_MS: int = 600_000


@dataclass
class GpuEmaState:
    """Time-adaptive GPU utilization EMA (alpha_t = 1 - exp(-dt / 30s)) with hysteresis & burst hold."""

    ema: float | None = None
    last_ts_ms: int | None = None
    is_busy: bool = False
    above_enter_since_ms: int | None = None
    below_exit_since_ms: int | None = None
    burst_hold_until_ms: int = 0

    def update(self, util_pct: float, ts_ms: int, *, enter_pct: float = GPU_EMA_ENTER_PCT) -> tuple[float, bool]:
        val = max(0.0, min(100.0, float(util_pct)))
        if self.ema is None or self.last_ts_ms is None:
            self.ema = val
        else:
            dt_s = max(0.0, (ts_ms - self.last_ts_ms) / 1000.0)
            alpha = 1.0 - math.exp(-dt_s / GPU_EMA_TAU_S) if dt_s > 0 else 0.0
            self.ema = (alpha * val) + ((1.0 - alpha) * self.ema)
        self.last_ts_ms = ts_ms

        if val >= GPU_BURST_PCT:
            self.burst_hold_until_ms = max(self.burst_hold_until_ms, ts_ms + GPU_BURST_HOLD_MS)
            self.is_busy = True
            self.below_exit_since_ms = None
            return round(self.ema, 3), True

        if ts_ms < self.burst_hold_until_ms:
            self.is_busy = True
            self.below_exit_since_ms = None
            return round(self.ema, 3), True

        exit_pct = min(GPU_EMA_EXIT_PCT, enter_pct)
        if not self.is_busy:
            if self.ema >= enter_pct:
                if self.above_enter_since_ms is None:
                    self.above_enter_since_ms = ts_ms
                if (ts_ms - self.above_enter_since_ms) >= GPU_EMA_ENTER_HOLD_MS:
                    self.is_busy = True
                    self.below_exit_since_ms = None
            else:
                self.above_enter_since_ms = None
        else:
            if self.ema <= exit_pct and val <= exit_pct:
                if self.below_exit_since_ms is None:
                    self.below_exit_since_ms = ts_ms
                if (ts_ms - self.below_exit_since_ms) >= GPU_EMA_EXIT_HOLD_MS:
                    self.is_busy = False
                    self.above_enter_since_ms = None
            else:
                self.below_exit_since_ms = None

        return round(self.ema, 3), self.is_busy


async def record_split_accrual(
    repos: Repositories,
    *,
    session_id: str,
    prev_ts: int,
    now_ts: int,
    delta_cu: float,
    rate_per_hour: float,
    balance: float | None = None,
    source: str = "accrual",
    conn: Any = None,
) -> None:
    """Split [prev_ts, now_ts) across EVERY UTC-midnight boundary using half-open intervals.

    - An interval ending exactly at UTC midnight [23:00, 00:00) is stamped at `midnight - 1` so it
      never bleeds into the next UTC day's daily cap!
    - Multi-day intervals are partitioned cleanly into one snapshot per covered UTC day.
    - When `balance` is omitted, carries forward authoritative balance anchored by `sampled_at <= chunk_ts`.
    """
    if delta_cu <= 0 or now_ts <= prev_ts:
        return

    total_span = float(now_ts - prev_ts)
    chunks: list[tuple[int, int, int, float]] = []
    cursor = prev_ts
    allocated_cu = 0.0

    while cursor < now_ts:
        day_start = utc_midnight_ms(cursor)
        next_midnight = day_start + _MS_PER_DAY
        chunk_end = min(next_midnight, now_ts)
        # Half-open [cursor, chunk_end): if chunk_end lies exactly on a UTC midnight,
        # stamp at chunk_end - 1 so all consumption belongs to day_start's UTC day.
        stamp_ts = (chunk_end - 1) if chunk_end == next_midnight else chunk_end
        if chunk_end >= now_ts:
            chunk_cu = round(max(0.0, float(delta_cu) - allocated_cu), 6)
        else:
            chunk_cu = round(float(delta_cu) * ((chunk_end - cursor) / total_span), 6)
            allocated_cu = round(allocated_cu + chunk_cu, 6)
        if chunk_cu > 0:
            chunks.append((cursor, chunk_end, stamp_ts, chunk_cu))
        cursor = chunk_end

    if not chunks:
        return

    if balance is not None:
        final_balance = round(max(0.0, float(balance)), 4)
        remaining_after = round(sum(c[3] for c in chunks), 6)
        for c_start, c_end, stamp_ts, chunk_cu in chunks:
            remaining_after = round(max(0.0, remaining_after - chunk_cu), 6)
            chunk_bal = round(final_balance + remaining_after, 4)
            await repos.cu_snapshots.record(
                session_id=session_id,
                sampled_at=stamp_ts,
                balance=chunk_bal,
                rate_per_hour=rate_per_hour,
                delta=-chunk_cu,
                source=source,
                sample_key=f"{source}:{session_id}:{c_start}:{c_end}",
                conn=conn,
            )
    else:
        for c_start, c_end, stamp_ts, chunk_cu in chunks:
            resolved_bal = await repos.cu_snapshots.estimated_current_balance(
                delta_cu=chunk_cu,
                as_of_ts=stamp_ts,
                interval_start=c_start,
                interval_end=c_end,
                conn=conn,
            )
            await repos.cu_snapshots.record(
                session_id=session_id,
                sampled_at=stamp_ts,
                balance=resolved_bal,
                rate_per_hour=rate_per_hour,
                delta=-chunk_cu,
                source=source,
                sample_key=f"{source}:{session_id}:{c_start}:{c_end}",
                conn=conn,
            )


class TelemetryService:
    """Samples GPU telemetry for RUNNING sessions and accrues elapsed CU for all billable runtimes."""

    def __init__(
        self,
        settings: Settings,
        repos: Repositories,
        provider: ColabProvider,
        events: EventBus,
        *,
        max_samples: int = 120,
    ) -> None:
        self.settings = settings
        self.repos = repos
        self.provider = provider
        self.events = events
        self.max_samples = max_samples
        self._sessions: SessionService | None = None
        self._usage_cache: UsageCache | None = None

        self._history: dict[str, deque[dict[str, Any]]] = {}
        self._global_history: deque[dict[str, Any]] = deque(maxlen=max_samples)
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._last_snapshot_by_session: dict[str, int] = {}
        self._last_usage_fetched_at_ms: int = 0
        self._ema_by_session: dict[str, GpuEmaState] = {}
        self._unknown_since_by_session: dict[str, int] = {}

    def bind_sessions(self, sessions: SessionService) -> None:
        self._sessions = sessions

    def bind_usage_cache(self, usage_cache: UsageCache) -> None:
        self._usage_cache = usage_cache

    def get_gpu_ema(self, session_id: str) -> float | None:
        state = self._ema_by_session.get(session_id)
        return state.ema if state is not None else None

    def is_gpu_ema_busy(self, session_id: str) -> bool:
        state = self._ema_by_session.get(session_id)
        return bool(state.is_busy) if state is not None else False

    def get_unknown_since(self, session_id: str) -> int | None:
        return self._unknown_since_by_session.get(session_id)

    def get_history(
        self, session_id: str | None = None, *, limit: int = 60
    ) -> list[dict[str, Any]]:
        buf = self._history.get(session_id) if session_id else self._global_history
        if not buf:
            return []
        items = list(buf)
        sliced = items[-limit:] if limit > 0 else items
        # Return independent copies so no caller (incl. non-admin overview) can mutate shared history (P2-01!)
        return [dict(point) for point in sliced]

    def get_latest(self, session_id: str | None = None) -> dict[str, Any] | None:
        items = self.get_history(session_id, limit=1)
        return items[-1] if items else None

    def clear_session(self, session_id: str) -> None:
        self._history.pop(session_id, None)
        self._last_snapshot_by_session.pop(session_id, None)
        self._ema_by_session.pop(session_id, None)
        self._unknown_since_by_session.pop(session_id, None)
        if not self._history:
            self._global_history.clear()

    async def probe_session(
        self, session_id: str, *, now: int | None = None
    ) -> TelemetrySample | None:
        """Probe a single RUNNING session with monotonic probe_generation & full sensor invalidation.

        Enforces:
        - `additional_polls == 0` after any terminal/stopping state transition.
        - High-precision 6-decimal internal CU accumulation (eliminating cumulative per-probe drift).
        - Out-of-order rejection via `probe_generation` + `last_probe_at` + `idle_reset_at`.
        - Full sensor invalidation (`gpu_util`, `vram_used_mb`, `temp_c`, `power_w`, `last_probe_at`) on gaps.
        - Idle timer restarts cleanly from the first valid post-gap recovery sample.
        """
        session = await self.repos.sessions.get(session_id)
        if session is None or session["status"] != "RUNNING":
            return None

        provider_id = session.get("provider_id")
        if not provider_id:
            return None

        start_gen = int(session.get("probe_generation") or 0)
        ts = now if now is not None else now_ms()
        sample = await self.provider.probe_telemetry(provider_id, name=session["name"])

        stale_ms = int(self.settings.telemetry_stale_s * 1000)
        is_stale_or_missing = (
            sample is None
            or sample.stale
            or sample.gpu_util is None
            or (ts - sample.ts) > stale_ms
        )

        async def _commit_probe() -> TelemetrySample | None:
            async with self.repos.db.transaction(immediate=True) as conn:
                fresh = await self.repos.sessions.get(session_id, conn=conn)
                if fresh is None or fresh["status"] != "RUNNING":
                    return None

                current_gen = int(fresh.get("probe_generation") or 0)
                prev_acct = int(
                    fresh.get("last_accounted_at")
                    or fresh.get("started_at")
                    or fresh.get("created_at")
                    or ts
                )
                effective_ts = max(prev_acct, ts)
                elapsed_s = max(0.0, (effective_ts - prev_acct) / 1000.0)
                rate_per_hour = float(fresh.get("rate_per_hour") or 0.0)
                delta_cu = round((elapsed_s / 3600.0) * rate_per_hour, 6)
                prev_cu_exact = float(fresh.get("cu_used_exact") or fresh.get("cu_used") or 0.0)
                new_cu_used = round(prev_cu_exact + delta_cu, 6)

                if is_stale_or_missing:
                    self._unknown_since_by_session.setdefault(session_id, effective_ts)
                    # HARD INVARIANT: Invalidate EVERY sensor field on missing/stale sample and
                    # advance probe_generation + idle_reset_at so stale metrics can NEVER trigger stop!
                    updated = await self.repos.sessions.update(
                        session_id,
                        {
                            "gpu_util": None,
                            "vram_used_mb": None,
                            "temp_c": None,
                            "power_w": None,
                            "last_probe_at": None,
                            "idle_since": None,
                            "idle_reset_at": effective_ts,
                            "probe_generation": current_gen + 1,
                            "last_accounted_at": effective_ts,
                            "cu_used": new_cu_used,
                        },
                        expected_status="RUNNING",
                        conn=conn,
                    )
                    if updated is None:
                        return None
                    if delta_cu > 0:
                        await record_split_accrual(
                            self.repos,
                            session_id=session_id,
                            prev_ts=prev_acct,
                            now_ts=effective_ts,
                            delta_cu=delta_cu,
                            rate_per_hour=rate_per_hour,
                            balance=None,
                            source="accrual",
                            conn=conn,
                        )
                    gap_point = {
                        "ts": effective_ts,
                        "gpu_util": None,
                        "vram_used_gb": None,
                        "vram_total_gb": None,
                        "vram_used_mb": None,
                        "vram_total_mb": None,
                        "temp_c": None,
                        "power_w": None,
                    }
                    self._history.setdefault(session_id, deque(maxlen=self.max_samples)).append(gap_point)
                    self._global_history.append(gap_point)
                    return sample

                assert sample is not None

                # HARD INVARIANT (P0-08): Reject out-of-order probes!
                # Reject if: (a) a newer probe/invalidation already committed (probe_generation changed),
                # (b) sample timestamp is older than last committed probe, or
                # (c) sample timestamp predates or equals an observation-gap invalidation (`idle_reset_at`).
                prev_probe_at = fresh.get("last_probe_at")
                prev_reset_at = fresh.get("idle_reset_at")
                out_of_order = (
                    current_gen != start_gen
                    or (prev_probe_at is not None and sample.ts < int(prev_probe_at))
                    or (prev_reset_at is not None and sample.ts <= int(prev_reset_at))
                )
                if out_of_order:
                    if delta_cu > 0 or effective_ts > prev_acct:
                        await self.repos.sessions.update(
                            session_id,
                            {
                                "last_accounted_at": effective_ts,
                                "cu_used": new_cu_used,
                            },
                            expected_status="RUNNING",
                            conn=conn,
                        )
                        if delta_cu > 0:
                            await record_split_accrual(
                                self.repos,
                                session_id=session_id,
                                prev_ts=prev_acct,
                                now_ts=effective_ts,
                                delta_cu=delta_cu,
                                rate_per_hour=rate_per_hour,
                                balance=None,
                                source="accrual",
                                conn=conn,
                            )
                    return None

                runtime_settings = await self.repos.settings.get_all(conn=conn)
                busy_threshold = float(
                    runtime_settings.get("gpu_busy_pct", self.settings.default_gpu_busy_pct)
                )

                update_fields: dict[str, Any] = {
                    "last_probe_at": sample.ts,
                    "probe_generation": current_gen + 1,
                    "last_accounted_at": effective_ts,
                    "gpu_util": sample.gpu_util,
                    "vram_used_mb": sample.vram_used_mb,
                    "vram_total_mb": sample.vram_total_mb or fresh.get("vram_total_mb"),
                    "temp_c": sample.temp_c,
                    "power_w": sample.power_w,
                    "cu_used": new_cu_used,
                }

                # Post-gap recovery (P0-08):
                # 1) Recovering from an explicit invalidation (`prev_probe_at is None and prev_reset_at is not None`), OR
                # 2) Recovering from a SILENT observation gap (`prev_probe_at is not None and (sample.ts - prev_probe_at) > stale_ms`)!
                # Restart idle timing cleanly from this FIRST valid post-gap recovery sample!
                silent_gap = (
                    prev_probe_at is not None and (sample.ts - int(prev_probe_at)) > stale_ms
                )
                explicit_gap_recovery = prev_probe_at is None and prev_reset_at is not None
                if explicit_gap_recovery or silent_gap:
                    update_fields["idle_reset_at"] = max(int(prev_reset_at or 0), sample.ts)
                    update_fields["idle_since"] = sample.ts

                self._unknown_since_by_session.pop(session_id, None)
                ema_state = self._ema_by_session.setdefault(session_id, GpuEmaState())
                ema_val, ema_busy = (
                    ema_state.update(sample.gpu_util, sample.ts, enter_pct=busy_threshold)
                    if sample.gpu_util is not None
                    else (None, False)
                )

                if (sample.gpu_util is not None and sample.gpu_util >= busy_threshold) or ema_busy:
                    update_fields["last_gpu_busy_at"] = sample.ts
                    update_fields["idle_since"] = None

                updated = await self.repos.sessions.update(
                    session_id,
                    update_fields,
                    expected_status="RUNNING",
                    conn=conn,
                )
                if updated is None:
                    return None

                if delta_cu > 0:
                    await record_split_accrual(
                        self.repos,
                        session_id=session_id,
                        prev_ts=prev_acct,
                        now_ts=effective_ts,
                        delta_cu=delta_cu,
                        rate_per_hour=rate_per_hour,
                        balance=None,
                        source="accrual",
                        conn=conn,
                    )

            api_point = sample.to_api_dict()
            if ema_val is not None:
                api_point["gpu_util_ema"] = ema_val
            self._history.setdefault(session_id, deque(maxlen=self.max_samples)).append(api_point)
            self._global_history.append(api_point)

            # Singleflight UsageCache snapshot every 60s — persist ONLY when UsageCache actually refreshed!
            last_snap = self._last_snapshot_by_session.get(session_id, 0)
            if ts - last_snap >= 60_000:
                self._last_snapshot_by_session[session_id] = ts
                with contextlib.suppress(Exception):
                    rate = float(session.get("rate_per_hour") or 0.0)
                    should_record = True
                    if self._usage_cache is not None:
                        prev_fetched_ms = int(self._usage_cache.stats().get("fetched_at_ms") or 0)
                        usage = await self._usage_cache.get(
                            active_rate_per_hour=rate,
                            active_sessions=1,
                            now_ms=ts,
                        )
                        cur_fetched_ms = int(self._usage_cache.stats().get("fetched_at_ms") or 0)
                        if cur_fetched_ms <= 0 or (
                            cur_fetched_ms == prev_fetched_ms
                            and cur_fetched_ms == self._last_usage_fetched_at_ms
                        ):
                            should_record = False
                        else:
                            self._last_usage_fetched_at_ms = cur_fetched_ms
                    else:
                        usage = await self.provider.get_usage()
                    if should_record:
                        await self.repos.cu_snapshots.record(
                            session_id=session_id,
                            sampled_at=ts,
                            balance=usage.balance,
                            rate_per_hour=rate,
                            delta=0.0,
                            source="usage_poll",
                            sample_key=f"tel:{session_id}:{ts // 60_000}",
                        )
            return sample

        if self._sessions is not None:
            async with self._sessions.session_lock(session_id):
                return await _commit_probe()
        return await _commit_probe()

    async def accrue_pending_cleanup_sessions(self, *, now: int | None = None) -> int:
        """Continuously accrue elapsed CU for managed STOPPING/CLEANUP_PENDING sessions until confirmed gone."""
        pending = await self.repos.sessions.list_cleanup_pending(
            provider_scope=self.settings.provider_scope
        )
        if not pending:
            return 0
        ts = now if now is not None else now_ms()
        accrued = 0
        for sess in pending:
            sid = sess["id"]
            if not (sess.get("started_at") or sess.get("created_at")):
                continue

            async def _accrue_one() -> bool:
                async with self.repos.db.transaction(immediate=True) as conn:
                    fresh = await self.repos.sessions.get(sid, conn=conn)
                    if fresh is None or fresh["status"] not in {"STOPPING", "CLEANUP_PENDING"}:
                        return False
                    prev_acct = int(
                        fresh.get("last_accounted_at")
                        or fresh.get("started_at")
                        or fresh.get("created_at")
                        or ts
                    )
                    effective_ts = max(prev_acct, ts)
                    elapsed_s = max(0.0, (effective_ts - prev_acct) / 1000.0)
                    rate_per_hour = float(fresh.get("rate_per_hour") or 0.0)
                    delta_cu = round((elapsed_s / 3600.0) * rate_per_hour, 6)
                    if delta_cu <= 0:
                        return False
                    prev_cu_exact = float(fresh.get("cu_used_exact") or fresh.get("cu_used") or 0.0)
                    new_cu = round(prev_cu_exact + delta_cu, 6)
                    await self.repos.sessions.update(
                        sid,
                        {
                            "last_accounted_at": effective_ts,
                            "cu_used": new_cu,
                        },
                        expected_status=("STOPPING", "CLEANUP_PENDING"),
                        conn=conn,
                    )
                    await record_split_accrual(
                        self.repos,
                        session_id=sid,
                        prev_ts=prev_acct,
                        now_ts=effective_ts,
                        delta_cu=delta_cu,
                        rate_per_hour=rate_per_hour,
                        balance=None,
                        source="accrual",
                        conn=conn,
                    )
                    return True

            try:
                if self._sessions is not None:
                    async with self._sessions.session_lock(sid):
                        if await _accrue_one():
                            accrued += 1
                else:
                    if await _accrue_one():
                        accrued += 1
            except Exception as exc:
                logger.warning("Pending cleanup accrual failed for %s: %s", sid, exc)
        return accrued

    async def probe_all_running(self, *, now: int | None = None) -> list[TelemetrySample]:
        """Probe all managed RUNNING sessions once and accrue elapsed CU on CLEANUP_PENDING rows."""
        running = await self.repos.sessions.list_running(
            provider_scope=self.settings.provider_scope,
            include_external=False,
        )
        active_ids = {str(s["id"]) for s in running}
        stale_keys = (
            set(self._history.keys())
            | set(self._last_snapshot_by_session.keys())
            | set(self._ema_by_session.keys())
            | set(self._unknown_since_by_session.keys())
        ) - active_ids
        for dead_sid in stale_keys:
            self.clear_session(dead_sid)
        samples: list[TelemetrySample] = []
        for sess in running:
            try:
                sample = await self.probe_session(sess["id"], now=now)
                if sample is not None:
                    samples.append(sample)
            except Exception as exc:
                logger.warning("Telemetry probe failed for %s: %s", sess["id"], exc)

        # Keep accruing CU on failed-stop runtimes until provider confirms termination!
        await self.accrue_pending_cleanup_sessions(now=now)
        return samples

    async def start_loop(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="colab-telemetry-loop")

    async def stop_loop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None

    async def _run_loop(self) -> None:
        interval = max(0.5, float(self.settings.telemetry_interval_s))
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
                break
            except asyncio.TimeoutError:
                pass
            try:
                await self.probe_all_running()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Telemetry loop error: %s", exc)
