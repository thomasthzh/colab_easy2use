"""Allocation fallback policy (Mode A/B), Decimal quoting, 90s risk buffer, backoff, circuit breaker & ref-counted locks."""

from __future__ import annotations

import asyncio
import contextlib
import random
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from typing import Any, Literal

from ..auth.base import MICRO_CU_SCALE, cu_to_micro_cu, micro_cu_to_cu
from ..config import DEFAULT_FALLBACK_CHAIN, DEFAULT_STOP_BUFFER_SECONDS, GPU_BY_ID

FallbackPolicyMode = Literal[
    "strict_non_increasing",
    "explicit_higher_cap",
    "mode_a_no_upgrade",
    "mode_b_explicit_max_rate",
]

MODE_A_ALIASES: frozenset[str] = frozenset({"strict_non_increasing", "mode_a_no_upgrade"})
MODE_B_ALIASES: frozenset[str] = frozenset({"explicit_higher_cap", "mode_b_explicit_max_rate"})

STOP_BUFFER_DISCLOSURE_EN: str = (
    "90s stop buffer is a financial risk buffer reserved for asynchronous upstream release, "
    "not a guarantee that the provider will complete release within 90 seconds."
)

# Backoff and circuit-breaker defaults (Blueprint §4.5)
MAX_ALLOCATE_ATTEMPTS: int = 5
INTERACTIVE_ALLOCATE_WINDOW_S: float = 90.0
DEFAULT_BACKOFF_BASE_S: float = 1.0
DEFAULT_BACKOFF_CAP_S: float = 16.0
CIRCUIT_BREAKER_THRESHOLD: int = 3
CIRCUIT_BREAKER_WINDOW_S: float = 30.0
CIRCUIT_BREAKER_COOLDOWN_S: float = 30.0


def decimal_floor_div(numerator: float | int | Decimal, denominator: float | int | Decimal) -> int:
    """Exact Decimal ROUND_FLOOR integer division (e.g. 1.2 / 0.4 == 3, never 2)."""
    num = numerator if isinstance(numerator, Decimal) else Decimal(str(numerator))
    den = denominator if isinstance(denominator, Decimal) else Decimal(str(denominator))
    if den <= 0:
        raise ValueError("Denominator must be positive")
    return int((num / den).to_integral_value(rounding=ROUND_FLOOR))


def compute_stop_buffer_uc(
    rate_per_hour: float | Decimal,
    *,
    buffer_seconds: int = DEFAULT_STOP_BUFFER_SECONDS,
) -> int:
    """Compute persisted release risk buffer G_i = ceil(rate_uc * buffer_seconds / 3600)."""
    if buffer_seconds <= 0:
        return 0
    rate_dec = rate_per_hour if isinstance(rate_per_hour, Decimal) else Decimal(str(rate_per_hour))
    if rate_dec <= 0:
        return 0
    rate_uc = rate_dec * Decimal(MICRO_CU_SCALE)
    buf_uc = (rate_uc * Decimal(buffer_seconds)) / Decimal(3600)
    return int(buf_uc.to_integral_value(rounding=ROUND_CEILING))


def compute_rolling_one_hour_uc(rate_per_hour: float | Decimal) -> int:
    """Rolling 1-hour reservation floor for unlimited (cu_cap IS NULL) sessions."""
    rate_dec = rate_per_hour if isinstance(rate_per_hour, Decimal) else Decimal(str(rate_per_hour))
    if rate_dec <= 0:
        return 0
    return int((rate_dec * Decimal(MICRO_CU_SCALE)).to_integral_value(rounding=ROUND_CEILING))


def normalize_fallback_mode(
    fallback_mode: str | None = None,
    *,
    allow_higher_cost_fallback: bool = False,
) -> Literal["strict_non_increasing", "explicit_higher_cap"]:
    if fallback_mode in MODE_B_ALIASES or (fallback_mode is None and allow_higher_cost_fallback):
        return "explicit_higher_cap"
    return "strict_non_increasing"


def workload_compatible(
    accelerator: str,
    *,
    min_vram_gb: int = 0,
    require_bf16: bool = False,
    require_fp8: bool = False,
    allowed_accelerators: Iterable[str] | None = None,
) -> tuple[bool, str | None]:
    """Unified hardware compatibility check across quote, alloc, worker claim, and fallback (BE-05)."""
    acc = accelerator.strip().upper()
    spec = GPU_BY_ID.get(acc)
    if spec is None:
        return False, f"Unsupported accelerator: {accelerator!r}"
    if allowed_accelerators is not None:
        allowed_set = {str(item).strip().upper() for item in allowed_accelerators if str(item).strip()}
        if acc not in allowed_set:
            return False, f"Accelerator {acc} is outside allowed tiers"
    if min_vram_gb > 0 and spec.vram_gb < min_vram_gb:
        return False, f"{acc} ({spec.vram_gb} GiB) below min_vram_gb={min_vram_gb}"
    if require_bf16 and not spec.supports_bf16:
        return False, f"{acc} lacks native BF16 hardware support"
    if require_fp8 and acc not in {"L4", "G4", "H100"}:
        return False, f"{acc} lacks native FP8 hardware support"
    return True, None


def build_fallback_candidates(
    *,
    requested_accelerator: str,
    auto_fallback: bool = True,
    fallback_chain: Sequence[str] | None = None,
    allow_higher_cost_fallback: bool = False,
    fallback_mode: str | None = None,
    max_rate_per_hour: float | None = None,
    allowed_accelerators: Iterable[str] | None = None,
    min_vram_gb: int = 0,
    require_bf16: bool = False,
) -> list[str]:
    """Build strictly validated fallback candidate chain for Mode A or Mode B (P0-04 / BE-06).

    3-state fallback_chain semantics:
    - `None` -> use server default policy (`DEFAULT_FALLBACK_CHAIN`).
    - `[]` -> explicitly reject ALL fallback GPUs (never `fallback_chain or default`).
    - non-empty list -> use validated candidate list.
    """
    primary = requested_accelerator.strip().upper()
    if primary not in GPU_BY_ID:
        raise ValueError(f"Unsupported accelerator: {requested_accelerator!r}")
    primary_spec = GPU_BY_ID[primary]
    primary_rate = Decimal(str(primary_spec.rate_per_hour))

    ok_primary, _ = workload_compatible(
        primary,
        min_vram_gb=min_vram_gb,
        require_bf16=require_bf16,
        allowed_accelerators=allowed_accelerators,
    )
    if not ok_primary:
        return []

    mode = normalize_fallback_mode(
        fallback_mode, allow_higher_cost_fallback=allow_higher_cost_fallback
    )
    if mode == "explicit_higher_cap":
        if max_rate_per_hour is None:
            raise ValueError(
                "Mode B (explicit_higher_cap) requires an explicit max_rate_per_hour"
            )
        max_rate_dec = Decimal(str(max_rate_per_hour))
        if max_rate_dec < primary_rate:
            raise ValueError(
                f"max_rate_per_hour ({max_rate_per_hour}) must be >= primary rate ({primary_spec.rate_per_hour})"
            )
    else:
        max_rate_dec = primary_rate

    candidates: list[str] = [primary]
    if not auto_fallback:
        return candidates

    # 3-state semantics: None -> server default; [] -> explicit empty (no fallback)
    effective_chain: Sequence[str] = (
        DEFAULT_FALLBACK_CHAIN if fallback_chain is None else fallback_chain
    )
    if not effective_chain:
        return candidates

    prev_rate = primary_rate
    for raw_item in effective_chain:
        cand = str(raw_item).strip().upper()
        if not cand or cand in candidates:
            continue
        ok_cand, _ = workload_compatible(
            cand,
            min_vram_gb=min_vram_gb,
            require_bf16=require_bf16,
            allowed_accelerators=allowed_accelerators,
        )
        if not ok_cand:
            continue
        spec = GPU_BY_ID[cand]

        cand_rate = Decimal(str(spec.rate_per_hour))
        if mode == "strict_non_increasing":
            # Mode A invariant: r_{i+1} <= r_i <= r_confirmed
            if cand_rate > prev_rate or cand_rate > primary_rate:
                continue
            candidates.append(cand)
            prev_rate = cand_rate
        else:
            # Mode B invariant: r_k <= r_max_confirmed
            if cand_rate > max_rate_dec:
                continue
            candidates.append(cand)

    return candidates


def compute_duration_budget_uc(
    rate_per_hour: float | Decimal,
    duration_minutes: int,
) -> int:
    """Compute exact integer microCU budget for `duration_minutes` using ROUND_HALF_UP (AL-P0-06)."""
    if duration_minutes <= 0:
        raise ValueError("duration_minutes must be positive")
    rate_dec = rate_per_hour if isinstance(rate_per_hour, Decimal) else Decimal(str(rate_per_hour))
    run_cu = (rate_dec * Decimal(int(duration_minutes))) / Decimal(60)
    return int((run_cu * Decimal(MICRO_CU_SCALE)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def compute_max_case_total_reservation_uc(
    *,
    candidate_chain: Sequence[str],
    duration_minutes: int | None = None,
    requested_cu_cap: float | None = None,
    stop_buffer_seconds: int = DEFAULT_STOP_BUFFER_SECONDS,
) -> int:
    """Compute worst-case total reservation (run_budget_uc + stop_buffer_uc) across Mode A/B candidates."""
    worst_uc = 0
    for raw_acc in candidate_chain:
        spec = GPU_BY_ID.get(str(raw_acc).strip().upper())
        if spec is None:
            continue
        rate_dec = Decimal(str(spec.rate_per_hour))
        if requested_cu_cap is not None:
            run_uc = cu_to_micro_cu(requested_cu_cap)
        elif duration_minutes is not None:
            run_uc = compute_duration_budget_uc(rate_dec, duration_minutes)
        else:
            run_uc = compute_rolling_one_hour_uc(rate_dec)
        buf_uc = compute_stop_buffer_uc(rate_dec, buffer_seconds=stop_buffer_seconds)
        worst_uc = max(worst_uc, run_uc + buf_uc)
    return worst_uc


@dataclass(frozen=True)
class LaunchQuoteResult:
    """Server-authoritative launch quote with persisted 90s risk buffer disclosure."""

    accelerator: str
    rate_per_hour: float
    duration_minutes: int | None
    run_budget_uc: int
    stop_buffer_uc: int
    total_reserved_uc: int
    fallback_mode: Literal["strict_non_increasing", "explicit_higher_cap"]
    allow_higher_cost_fallback: bool
    confirmed_rate_per_hour: float
    max_rate_per_hour: float
    candidate_chain: tuple[str, ...]
    stop_buffer_seconds: int = DEFAULT_STOP_BUFFER_SECONDS
    stop_buffer_is_guarantee: bool = False
    stop_buffer_disclosure: str = STOP_BUFFER_DISCLOSURE_EN
    max_case_total_reserved_uc: int | None = None

    @property
    def max_case_total_reservation_cu(self) -> float:
        max_case_uc = (
            self.max_case_total_reserved_uc
            if self.max_case_total_reserved_uc is not None
            else self.total_reserved_uc
        )
        return round(micro_cu_to_cu(max_case_uc), 6)

    def to_dict(self) -> dict[str, Any]:
        max_case_uc = (
            self.max_case_total_reserved_uc
            if self.max_case_total_reserved_uc is not None
            else self.total_reserved_uc
        )
        return {
            "accelerator": self.accelerator,
            "rate_per_hour": self.rate_per_hour,
            "duration_minutes": self.duration_minutes,
            "run_budget_cu": round(micro_cu_to_cu(self.run_budget_uc), 6),
            "stop_buffer_cu": round(micro_cu_to_cu(self.stop_buffer_uc), 6),
            "total_reserved_cu": round(micro_cu_to_cu(self.total_reserved_uc), 6),
            "run_budget_uc": self.run_budget_uc,
            "stop_buffer_uc": self.stop_buffer_uc,
            "total_reserved_uc": self.total_reserved_uc,
            "max_case_total_reservation_cu": round(micro_cu_to_cu(max_case_uc), 6),
            "max_case_total_reserved_uc": max_case_uc,
            "fallback_mode": self.fallback_mode,
            "allow_higher_cost_fallback": self.allow_higher_cost_fallback,
            "confirmed_rate_per_hour": self.confirmed_rate_per_hour,
            "max_rate_per_hour": self.max_rate_per_hour,
            "candidate_chain": list(self.candidate_chain),
            "stop_buffer_seconds": self.stop_buffer_seconds,
            "stop_buffer_is_guarantee": False,
            "stop_buffer_disclosure": self.stop_buffer_disclosure,
        }


def compute_launch_quote(
    *,
    accelerator: str,
    duration_minutes: int | None = None,
    requested_cu_cap: float | None = None,
    auto_fallback: bool = True,
    fallback_chain: Sequence[str] | None = None,
    allow_higher_cost_fallback: bool = False,
    fallback_mode: str | None = None,
    max_rate_per_hour: float | None = None,
    allowed_accelerators: Iterable[str] | None = None,
    min_vram_gb: int = 0,
    require_bf16: bool = False,
    stop_buffer_seconds: int = DEFAULT_STOP_BUFFER_SECONDS,
) -> LaunchQuoteResult:
    """Compute exact integer microCU LaunchQuote for Mode A or Mode B."""
    acc = accelerator.strip().upper()
    if acc not in GPU_BY_ID:
        raise ValueError(f"Unsupported accelerator: {accelerator!r}")
    spec = GPU_BY_ID[acc]
    rate_dec = Decimal(str(spec.rate_per_hour))

    if requested_cu_cap is not None:
        run_budget_uc = cu_to_micro_cu(requested_cu_cap)
    elif duration_minutes is not None:
        run_budget_uc = compute_duration_budget_uc(rate_dec, duration_minutes)
    else:
        run_budget_uc = compute_rolling_one_hour_uc(rate_dec)

    stop_buffer_uc = compute_stop_buffer_uc(rate_dec, buffer_seconds=stop_buffer_seconds)
    mode = normalize_fallback_mode(
        fallback_mode, allow_higher_cost_fallback=allow_higher_cost_fallback
    )
    eff_max_rate = (
        float(max_rate_per_hour)
        if mode == "explicit_higher_cap" and max_rate_per_hour is not None
        else spec.rate_per_hour
    )
    candidates = build_fallback_candidates(
        requested_accelerator=acc,
        auto_fallback=auto_fallback,
        fallback_chain=fallback_chain,
        allow_higher_cost_fallback=(mode == "explicit_higher_cap"),
        fallback_mode=mode,
        max_rate_per_hour=eff_max_rate if mode == "explicit_higher_cap" else None,
        allowed_accelerators=allowed_accelerators,
        min_vram_gb=min_vram_gb,
        require_bf16=require_bf16,
    )
    base_total_uc = run_budget_uc + stop_buffer_uc
    max_case_uc = max(
        base_total_uc,
        compute_max_case_total_reservation_uc(
            candidate_chain=candidates or (acc,),
            duration_minutes=duration_minutes,
            requested_cu_cap=requested_cu_cap,
            stop_buffer_seconds=stop_buffer_seconds,
        ),
    )

    return LaunchQuoteResult(
        accelerator=acc,
        rate_per_hour=spec.rate_per_hour,
        duration_minutes=duration_minutes,
        run_budget_uc=run_budget_uc,
        stop_buffer_uc=stop_buffer_uc,
        total_reserved_uc=base_total_uc,
        fallback_mode=mode,
        allow_higher_cost_fallback=(mode == "explicit_higher_cap"),
        confirmed_rate_per_hour=spec.rate_per_hour,
        max_rate_per_hour=eff_max_rate,
        candidate_chain=tuple(candidates),
        stop_buffer_seconds=stop_buffer_seconds,
        max_case_total_reserved_uc=max_case_uc,
    )


def compute_equal_jitter_backoff(
    attempt: int,
    *,
    base_s: float = DEFAULT_BACKOFF_BASE_S,
    cap_s: float = DEFAULT_BACKOFF_CAP_S,
    retry_after_s: float | None = None,
    rng: Callable[[], float] = random.random,
) -> float:
    """Equal Jitter + 429 Retry-After floor:
    B_n = min(C, b * 2^(n-1)), J_n = B_n/2 + U(0, B_n/2), D_n = max(R, J_n) + U(0, 1).
    """
    n = max(1, int(attempt))
    b_n = min(float(cap_s), float(base_s) * (2.0 ** (n - 1)))
    j_n = (b_n / 2.0) + (rng() * (b_n / 2.0))
    floor_r = max(0.0, float(retry_after_s)) if retry_after_s is not None else 0.0
    return max(floor_r, j_n) + rng()


class CapacityCircuitBreaker:
    """3-state circuit breaker (CLOSED -> OPEN after 3x 503 within 30s -> HALF_OPEN after 30s)."""

    def __init__(
        self,
        *,
        threshold: int = CIRCUIT_BREAKER_THRESHOLD,
        window_s: float = CIRCUIT_BREAKER_WINDOW_S,
        cooldown_s: float = CIRCUIT_BREAKER_COOLDOWN_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.threshold = max(1, int(threshold))
        self.window_s = float(window_s)
        self.cooldown_s = float(cooldown_s)
        self._clock = clock
        self._failures: deque[float] = deque()
        self._opened_at: float | None = None
        self._state: Literal["CLOSED", "OPEN", "HALF_OPEN"] = "CLOSED"
        self._half_open_probe_in_flight: bool = False

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._failures and self._failures[0] < cutoff:
            self._failures.popleft()

    @property
    def state(self) -> Literal["CLOSED", "OPEN", "HALF_OPEN"]:
        now = self._clock()
        if self._state == "OPEN" and self._opened_at is not None:
            if (now - self._opened_at) >= self.cooldown_s:
                self._state = "HALF_OPEN"
                self._half_open_probe_in_flight = False
        return self._state

    def allow_request(self) -> bool:
        st = self.state
        if st == "CLOSED":
            return True
        if st == "HALF_OPEN":
            if not self._half_open_probe_in_flight:
                self._half_open_probe_in_flight = True
                return True
            return False
        return False

    def record_503(self) -> Literal["CLOSED", "OPEN", "HALF_OPEN"]:
        now = self._clock()
        self._prune(now)
        self._failures.append(now)
        self._half_open_probe_in_flight = False
        if self._state == "HALF_OPEN" or len(self._failures) >= self.threshold:
            self._state = "OPEN"
            self._opened_at = now
        return self._state

    def record_success(self) -> None:
        self._failures.clear()
        self._opened_at = None
        self._half_open_probe_in_flight = False
        self._state = "CLOSED"


class KeyedLockRegistry:
    """Reference-counted asyncio.Lock registry eliminating permanent per-key lock dict leaks (C5)."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[asyncio.Lock, int]] = {}

    @property
    def active_key_count(self) -> int:
        return len(self._entries)

    @contextlib.asynccontextmanager
    async def lock(self, key: str) -> AsyncIterator[None]:
        entry = self._entries.get(key)
        if entry is None:
            lk = asyncio.Lock()
            self._entries[key] = (lk, 1)
        else:
            lk, refs = entry
            self._entries[key] = (lk, refs + 1)

        try:
            async with lk:
                yield
        finally:
            cur = self._entries.get(key)
            if cur is not None:
                cur_lk, cur_refs = cur
                if cur_refs <= 1:
                    self._entries.pop(key, None)
                else:
                    self._entries[key] = (cur_lk, cur_refs - 1)

    def get_or_create_lock(self, key: str) -> asyncio.Lock:
        """Backward-compatible helper for callers expecting an asyncio.Lock object."""
        entry = self._entries.get(key)
        if entry is None:
            self.prune_unused()
            lk = asyncio.Lock()
            self._entries[key] = (lk, 0)
            return lk
        return entry[0]

    def prune_unused(self) -> int:
        """Remove unreferenced unlocked entries."""
        removed = 0
        for key in list(self._entries):
            lk, refs = self._entries[key]
            if refs <= 0 and not lk.locked():
                del self._entries[key]
                removed += 1
        return removed
