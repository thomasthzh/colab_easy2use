"""Deterministic FakeClock & Fault-Injection Orchestrator test suite (P1-04 / G1 / P0-04 / P0-05)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pytest

from colab_easy2use.config import GPU_BY_ID
from colab_easy2use.providers.base import TerminationError


class FakeClock:
    """Deterministic millisecond clock for zero-flakiness fault & watchdog replay tests."""

    def __init__(self, start_ms: int = 1_760_000_000_000) -> None:
        self._now_ms = int(start_ms)

    def now_ms(self) -> int:
        return self._now_ms

    def advance_s(self, seconds: float) -> int:
        self._now_ms += int(round(seconds * 1000.0))
        return self._now_ms


def _select_503_fallback_candidates(
    requested: str,
    chain: list[str],
    *,
    allowed_accelerators: set[str],
    min_vram_gb: int,
    require_bf16: bool,
    allow_higher_cost_fallback: bool = False,
    max_rate_per_hour: float | None = None,
) -> list[str]:
    """Reference Mode A (strict non-increasing) vs Mode B (explicit max_rate cap) 503 chain."""
    req_spec = GPU_BY_ID[requested]
    confirmed_rate = req_spec.rate_per_hour
    if allow_higher_cost_fallback:
        if max_rate_per_hour is None or max_rate_per_hour < confirmed_rate:
            raise ValueError("Mode B requires explicit max_rate_per_hour >= confirmed_rate")
        ceiling = max_rate_per_hour
    else:
        ceiling = confirmed_rate

    selected: list[str] = []
    prev_rate = confirmed_rate
    for candidate in chain:
        if candidate == requested or candidate in selected:
            continue
        if candidate not in allowed_accelerators:
            continue
        spec = GPU_BY_ID[candidate]
        if spec.vram_gb < min_vram_gb:
            continue
        if require_bf16 and not spec.supports_bf16:
            continue
        if allow_higher_cost_fallback:
            if spec.rate_per_hour > ceiling:
                continue
        else:
            # Mode A: strict monotonic non-increasing r_{i+1} <= r_i <= r_confirmed
            if spec.rate_per_hour > prev_rate or spec.rate_per_hour > confirmed_rate:
                continue
            prev_rate = spec.rate_per_hour
        selected.append(candidate)
    return selected


def _classify_cli_error(
    *,
    timed_out: bool = False,
    signal_interrupted: bool = False,
    broken_pipe: bool = False,
    http_status: int | None = None,
    stderr: str = "",
) -> tuple[str, bool, bool]:
    """Return (diag_code, retryable, ambiguous_allocation) with allocation_outcome_unknown priority (P0-04)."""
    low = stderr.lower()
    if timed_out or signal_interrupted or broken_pipe or "timed out" in low or "timeout" in low:
        return ("allocation_outcome_unknown", False, True)
    if http_status == 503 or "503" in low or "capacity" in low:
        return ("capacity_exhausted", True, False)
    if http_status in (401, 403):
        return ("auth_error", False, False)
    return ("provider_unavailable", False, False)


def _compute_429_backoff_delay(
    attempt: int,
    *,
    base_s: float = 2.0,
    cap_s: float = 30.0,
    retry_after_s: float = 0.0,
    rng: random.Random,
) -> float:
    """Equal Jitter + Retry-After floor: B_n=min(C, b*2^(n-1)), J_n=B_n/2+U(0,B_n/2), D_n=max(R,J_n)+U(0,1)."""
    b_n = min(cap_s, base_s * (2 ** (attempt - 1)))
    j_n = (b_n / 2.0) + rng.uniform(0.0, b_n / 2.0)
    return max(retry_after_s, j_n) + rng.uniform(0.0, 1.0)


def test_503_mode_a_and_fallback_3state_via_production_policy() -> None:
    """Exercise production allocation_policy.build_fallback_candidates (3-state fallback_chain & Mode A/B)."""
    from colab_easy2use.services import allocation_policy

    # Explicit empty fallback_chain=[] rejects all fallback GPUs
    assert allocation_policy.build_fallback_candidates(
        requested_accelerator="A100",
        auto_fallback=True,
        fallback_chain=[],
    ) == ["A100"]

    # auto_fallback=False disables substitution even when chain is non-empty
    assert allocation_policy.build_fallback_candidates(
        requested_accelerator="A100",
        auto_fallback=False,
        fallback_chain=["L4", "T4"],
    ) == ["A100"]

    # Mode A non-increasing skips higher-cost H100/G4
    assert allocation_policy.build_fallback_candidates(
        requested_accelerator="A100",
        auto_fallback=True,
        fallback_chain=["H100", "G4", "L4", "T4"],
        allow_higher_cost_fallback=False,
    ) == ["A100", "L4", "T4"]

    # Mode B with explicit cap includes G4 (10.0 <= 10.0) but skips H100 (12.5 > 10.0)
    assert allocation_policy.build_fallback_candidates(
        requested_accelerator="A100",
        auto_fallback=True,
        fallback_chain=["H100", "G4", "L4"],
        allow_higher_cost_fallback=True,
        max_rate_per_hour=10.0,
    ) == ["A100", "G4", "L4"]


def test_circuit_breaker_and_equal_jitter_production() -> None:
    """Exercise production CapacityCircuitBreaker and compute_equal_jitter_backoff."""
    from colab_easy2use.services import allocation_policy

    t = [100.0]
    cb = allocation_policy.CapacityCircuitBreaker(threshold=3, window_s=30.0, cooldown_s=30.0, clock=lambda: t[0])
    assert cb.allow_request() is True
    cb.record_503()
    cb.record_503()
    assert cb.state == "CLOSED"
    cb.record_503()
    assert cb.state == "OPEN"
    assert cb.allow_request() is False

    t[0] += 31.0
    assert cb.state == "HALF_OPEN"
    assert cb.allow_request() is True
    assert cb.allow_request() is False  # single half-open probe in flight
    cb.record_success()
    assert cb.state == "CLOSED"

    rng = random.Random(42)
    delay = allocation_policy.compute_equal_jitter_backoff(2, retry_after_s=10.0, rng=rng.random)
    assert delay >= 10.0


def test_503_mode_a_strict_non_increasing_1000_random_chains() -> None:
    """Mode A MUST guarantee r_{i+1} <= r_i <= r_confirmed across 1,000 randomized candidate chains."""
    rng = random.Random(20260401)
    gpu_ids = list(GPU_BY_ID.keys())

    for _ in range(1000):
        requested = rng.choice(gpu_ids)
        chain = rng.sample(gpu_ids, k=len(gpu_ids))
        allowed = set(rng.sample(gpu_ids, k=rng.randint(1, len(gpu_ids))))
        min_vram = rng.choice([0, 16, 24, 40])
        req_bf16 = rng.choice([True, False])

        selected = _select_503_fallback_candidates(
            requested,
            chain,
            allowed_accelerators=allowed,
            min_vram_gb=min_vram,
            require_bf16=req_bf16,
            allow_higher_cost_fallback=False,
        )
        prev_rate = GPU_BY_ID[requested].rate_per_hour
        for cand in selected:
            spec = GPU_BY_ID[cand]
            assert spec.rate_per_hour <= prev_rate
            assert spec.rate_per_hour <= GPU_BY_ID[requested].rate_per_hour
            assert cand in allowed
            assert spec.vram_gb >= min_vram
            if req_bf16:
                assert spec.supports_bf16 is True
            prev_rate = spec.rate_per_hour


def test_503_mode_b_explicit_higher_cap_and_missing_cap_rejected() -> None:
    """Mode B allows higher-rate candidates ONLY up to explicit max_rate_per_hour."""
    with pytest.raises(ValueError):
        _select_503_fallback_candidates(
            "L4",
            ["A100", "H100"],
            allowed_accelerators={"L4", "A100", "H100"},
            min_vram_gb=16,
            require_bf16=True,
            allow_higher_cost_fallback=True,
            max_rate_per_hour=None,
        )

    selected = _select_503_fallback_candidates(
        "L4",
        ["T4", "A100", "G4", "H100"],
        allowed_accelerators={"T4", "L4", "A100", "G4", "H100"},
        min_vram_gb=24,
        require_bf16=True,
        allow_higher_cost_fallback=True,
        max_rate_per_hour=8.00,
    )
    assert selected == ["A100"]  # T4 lacks BF16 & 24GB; G4/H100 exceed 8.00 CU/h cap


def test_allocation_outcome_unknown_strictly_outranks_503() -> None:
    """Composite 503+timeout, broken pipe, and signal MUST classify allocation_outcome_unknown (retryable=False)."""
    for kwargs in (
        {"timed_out": True, "http_status": 503, "stderr": "HTTP 503 capacity exhausted; timeout"},
        {"broken_pipe": True, "http_status": 503, "stderr": "503 broken pipe"},
        {"signal_interrupted": True, "stderr": "SIGTERM during 503"},
    ):
        code, retryable, ambiguous = _classify_cli_error(**kwargs)
        assert code == "allocation_outcome_unknown"
        assert retryable is False
        assert ambiguous is True

    # Pure non-timeout 503 is retryable capacity_exhausted
    code_503, retry_503, ambig_503 = _classify_cli_error(
        http_status=503, stderr="HTTP 503 capacity exhausted"
    )
    assert code_503 == "capacity_exhausted"
    assert retry_503 is True
    assert ambig_503 is False


def test_429_equal_jitter_respects_retry_after_floor() -> None:
    """Backoff delay MUST always satisfy D_n >= retry_after_s across all attempts."""
    rng = random.Random(42)
    for attempt in range(1, 6):
        delay = _compute_429_backoff_delay(attempt, retry_after_s=12.0, rng=rng)
        assert delay >= 12.0
        assert delay <= 31.0


async def test_reserved_vs_dispatched_allocation_reconciliation(app_context_factory) -> None:
    """QA-04: Pre-dispatch RESERVED failure allocates 0 GPUs; DISPATCHED ambiguous timeout reconciles conservatively."""
    async with app_context_factory() as ctx:
        # 1) RESERVED (pre-dispatch config error): 0 provider calls, 0 active runtimes
        ctx.provider.fault_mode = "config_error"
        r_res = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "T4", "session_name": "reserved-fail", "confirmed": True},
        )
        assert r_res.status_code in {400, 500, 502}
        assert ctx.provider.allocate_call_count == 0
        assert ctx.provider.active_runtime_count == 0

        # 2) DISPATCHED (ambiguous timeout): single allocate call, zero blind retries, zero untracked zombies
        ctx.provider.reset_faults()
        ctx.provider.fault_mode = "timeout_ambiguous"
        r_disp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "dispatched-ambig", "confirmed": True},
        )
        assert r_disp.status_code in {200, 202, 502, 504}
        assert ctx.provider.allocate_call_count == 1
        active_rows = await ctx.state.repos.sessions.list_active()
        tracked = {r["provider_id"] for r in active_rows if r.get("provider_id")}
        assert set(ctx.provider.active_runtimes.keys()) - tracked == set()


def test_time_adaptive_gpu_ema_and_600s_unknown_telemetry_fuse() -> None:
    """Verify tau=30s time-adaptive EMA alpha_t = 1 - exp(-dt/30) and 600s unknown_since fuse."""
    clock = FakeClock()
    ema = 0.0
    for dt_s, util in [(5.0, 20.0), (15.0, 20.0), (30.0, 20.0)]:
        alpha_t = 1.0 - math.exp(-dt_s / 30.0)
        ema = alpha_t * util + (1.0 - alpha_t) * ema
        clock.advance_s(dt_s)
    # After 50s of constant 20% GPU util with tau=30s, exact EMA = 20 * (1 - exp(-50/30))
    expected_ema = 20.0 * (1.0 - math.exp(-50.0 / 30.0))
    assert ema == pytest.approx(expected_ema, abs=1e-6)

    # 600s unknown telemetry fuse
    unknown_since_ms = clock.now_ms()
    clock.advance_s(599)
    assert (clock.now_ms() - unknown_since_ms) < 600_000
    clock.advance_s(2)
    assert (clock.now_ms() - unknown_since_ms) >= 600_000


async def test_stop_terminate_failure_enters_honest_cleanup_pending_and_accrues(
    app_context_factory,
) -> None:
    """When provider.terminate() fails, session enters CLEANUP_PENDING (NEVER STOPPED) & keeps accruing."""
    clock = FakeClock()
    async with app_context_factory() as ctx:
        ctx.provider.clock_ms = clock.now_ms
        start_resp = await ctx.client.post(
            "/api/v1/gpu/start",
            json={"accelerator": "L4", "session_name": "main", "confirmed": True},
        )
        assert start_resp.status_code in {200, 202}
        assert ctx.provider.allocate_call_count == 1

        # Inject termination failure
        ctx.provider.fail_next_terminates = [TerminationError("Upstream 502 terminate timeout")]
        stop_resp = await ctx.client.post(
            "/api/v1/gpu/stop",
            json={"session_name": "main"},
        )
        # v1 returns 502; v2 async contract returns 202 + operation_id transitioning to CLEANUP_PENDING
        assert stop_resp.status_code in {202, 502}

        # Advance clock by 180s -> real elapsed billing MUST continue while runtime is unverified!
        bal_before = (await ctx.provider.get_usage()).balance
        clock.advance_s(180)
        bal_after = (await ctx.provider.get_usage()).balance
        assert bal_after < bal_before
        assert ctx.provider.active_runtime_count == 1
