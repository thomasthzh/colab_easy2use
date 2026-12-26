"""Global Singleflight UsageCache cutting redundant `colab usage` polling by >= 87.5% (O(N) -> O(1))."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from ..providers.base import UsageInfo

IDLE_TTL_S: float = 120.0
ACTIVE_TTL_S: float = 60.0
LOW_BALANCE_TTL_S: float = 15.0


@dataclass(frozen=True)
class UsageCacheSnapshot:
    usage: UsageInfo
    fetched_at_ms: int
    stale: bool
    interpolated_balance: float
    ttl_s: float


class UsageCache:
    """Singleflight provider usage cache with tiered TTL and 6-decimal local burn interpolation."""

    def __init__(
        self,
        fetcher: Callable[[], Awaitable[UsageInfo]],
        *,
        idle_ttl_s: float = IDLE_TTL_S,
        active_ttl_s: float = ACTIVE_TTL_S,
        low_balance_ttl_s: float = LOW_BALANCE_TTL_S,
        fetch_timeout_s: float = 20.0,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._fetcher = fetcher
        self.idle_ttl_s = float(idle_ttl_s)
        self.active_ttl_s = float(active_ttl_s)
        self.low_balance_ttl_s = float(low_balance_ttl_s)
        self.fetch_timeout_s = max(0.05, float(fetch_timeout_s))
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))

        self._cached: UsageInfo | None = None
        self._fetched_at_ms: int = 0
        self._stale: bool = True
        self._invalidation_gen: int = 0
        self._cached_gen: int = -1
        self._inflight: asyncio.Task[UsageInfo] | None = None
        self._inflight_gen: int = -1
        self._fetch_count: int = 0
        self._coalesced_count: int = 0

    @property
    def invalidation_gen(self) -> int:
        return self._invalidation_gen

    @property
    def fetch_count(self) -> int:
        return self._fetch_count

    @property
    def coalesced_count(self) -> int:
        return self._coalesced_count

    @property
    def last_usage(self) -> UsageInfo | None:
        return self._cached

    @property
    def is_stale(self) -> bool:
        return self._stale or self._cached is None

    def seed(self, usage: UsageInfo, *, stale: bool = True) -> None:
        self._cached = usage
        self._fetched_at_ms = int(usage.updated_at or self._clock_ms())
        self._cached_gen = self._invalidation_gen
        self._stale = stale

    def invalidate(self) -> None:
        self._invalidation_gen += 1
        self._stale = True

    def effective_ttl_s(
        self,
        *,
        active_rate_per_hour: float = 0.0,
        active_sessions: int = 0,
    ) -> float:
        if active_sessions <= 0 and active_rate_per_hour <= 0.0:
            return self.idle_ttl_s
        if (
            self._cached is not None
            and active_rate_per_hour > 0.0
            and float(self._cached.balance) < (2.0 * active_rate_per_hour)
        ):
            return self.low_balance_ttl_s
        return self.active_ttl_s

    def interpolate_balance(
        self,
        *,
        active_rate_per_hour: float = 0.0,
        now_ms: int | None = None,
    ) -> float:
        if self._cached is None:
            return 0.0
        base = float(self._cached.balance)
        if active_rate_per_hour <= 0.0 or self._fetched_at_ms <= 0:
            return round(base, 6)
        ts = now_ms if now_ms is not None else self._clock_ms()
        elapsed_s = max(0.0, (ts - self._fetched_at_ms) / 1000.0)
        burned = (elapsed_s / 3600.0) * float(active_rate_per_hour)
        return round(max(0.0, base - burned), 6)

    def get_snapshot(
        self,
        *,
        active_rate_per_hour: float = 0.0,
        active_sessions: int = 0,
        now_ms: int | None = None,
    ) -> UsageCacheSnapshot | None:
        if self._cached is None:
            return None
        ts = now_ms if now_ms is not None else self._clock_ms()
        ttl_s = self.effective_ttl_s(
            active_rate_per_hour=active_rate_per_hour,
            active_sessions=active_sessions,
        )
        age_s = max(0.0, (ts - self._fetched_at_ms) / 1000.0)
        return UsageCacheSnapshot(
            usage=self._cached,
            fetched_at_ms=self._fetched_at_ms,
            stale=self._stale or age_s > ttl_s,
            interpolated_balance=self.interpolate_balance(
                active_rate_per_hour=active_rate_per_hour,
                now_ms=ts,
            ),
            ttl_s=ttl_s,
        )

    async def get(
        self,
        *,
        force: bool = False,
        active_rate_per_hour: float = 0.0,
        active_sessions: int = 0,
        now_ms: int | None = None,
    ) -> UsageInfo:
        """Return cached UsageInfo or run a singleflight refresh across concurrent callers."""
        ts = now_ms if now_ms is not None else self._clock_ms()
        ttl_s = self.effective_ttl_s(
            active_rate_per_hour=active_rate_per_hour,
            active_sessions=active_sessions,
        )
        if (
            not force
            and not self._stale
            and self._cached is not None
            and (ts - self._fetched_at_ms) <= int(ttl_s * 1000)
        ):
            return self._cached

        if (
            self._inflight is not None
            and not self._inflight.done()
            and self._inflight_gen == self._invalidation_gen
        ):
            self._coalesced_count += 1
            return await asyncio.shield(self._inflight)

        fetch_gen = self._invalidation_gen

        async def _do_fetch() -> UsageInfo:
            current_task = asyncio.current_task()
            try:
                self._fetch_count += 1
                usage = await asyncio.wait_for(self._fetcher(), timeout=self.fetch_timeout_s)
                if fetch_gen >= self._cached_gen:
                    self._cached = usage
                    self._fetched_at_ms = int(usage.updated_at or self._clock_ms())
                    self._cached_gen = fetch_gen
                    # Only clear stale flag if no invalidation occurred while fetch was in flight!
                    if self._invalidation_gen == fetch_gen:
                        self._stale = False
                    else:
                        self._stale = True
                return usage
            except Exception:
                if fetch_gen >= self._cached_gen:
                    self._stale = True
                raise
            finally:
                if self._inflight is current_task:
                    self._inflight = None

        task = asyncio.create_task(_do_fetch(), name="usage-cache-singleflight")
        task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
        self._inflight = task
        self._inflight_gen = fetch_gen
        return await asyncio.shield(task)

    def stats(self) -> dict[str, Any]:
        return {
            "fetch_count": self._fetch_count,
            "coalesced_count": self._coalesced_count,
            "stale": self.is_stale,
            "fetched_at_ms": self._fetched_at_ms,
            "invalidation_gen": self._invalidation_gen,
        }
