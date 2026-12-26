"""Atomic CU budget guard, fallback repricing & idempotency binding using SQLite BEGIN IMMEDIATE."""

from __future__ import annotations

import datetime
import hashlib
import json
import math
from decimal import Decimal
from typing import Any

from ..auth.base import MICRO_CU_SCALE, QuotaProfile, cu_to_micro_cu, micro_cu_to_cu
from ..config import DEFAULT_FALLBACK_CHAIN, DEFAULT_STOP_BUFFER_SECONDS, GPU_BY_ID
from ..db.database import Database
from ..db.repositories import Repositories, now_ms
from ..providers.base import ConfigError, ProviderError
from .allocation_policy import (
    compute_duration_budget_uc,
    compute_rolling_one_hour_uc,
    compute_stop_buffer_uc,
)


def utc_midnight_ms(ts_ms: int | None = None) -> int:
    """UTC midnight timestamp in milliseconds for daily CU cap accounting."""
    if ts_ms is None:
        dt = datetime.datetime.now(datetime.timezone.utc)
    else:
        dt = datetime.datetime.fromtimestamp(ts_ms / 1000.0, tz=datetime.timezone.utc)
    midnight = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    return int(midnight.timestamp() * 1000)


def utc_week_start_ms(ts_ms: int | None = None) -> int:
    """UTC Monday 00:00:00 timestamp in milliseconds for weekly quota windowing."""
    if ts_ms is None:
        dt = datetime.datetime.now(datetime.timezone.utc)
    else:
        dt = datetime.datetime.fromtimestamp(ts_ms / 1000.0, tz=datetime.timezone.utc)
    monday = (dt - datetime.timedelta(days=dt.weekday())).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return int(monday.timestamp() * 1000)


def utc_month_start_ms(ts_ms: int | None = None) -> int:
    """UTC 1st-of-month 00:00:00 timestamp in milliseconds for monthly quota windowing."""
    if ts_ms is None:
        dt = datetime.datetime.now(datetime.timezone.utc)
    else:
        dt = datetime.datetime.fromtimestamp(ts_ms / 1000.0, tz=datetime.timezone.utc)
    first = dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    return int(first.timestamp() * 1000)


def make_start_fingerprint(
    *,
    owner: str,
    session_name: str,
    accelerator: str,
    high_mem: bool,
    cu_cap: float | None,
    min_vram_gb: int = 0,
    require_bf16: bool = False,
    auto_fallback: bool | None = None,
    fallback_chain: list[str] | None = None,
    shared_worker: bool = False,
    allow_scheduler: bool = False,
    allow_higher_cost_fallback: bool | None = None,
    max_rate_per_hour: float | None = None,
    duration_minutes: int | None = None,
) -> str:
    """Deterministic request fingerprint binding an Idempotency-Key to owner + resolved launch parameters."""
    norm_chain = (
        [str(item).strip().upper() for item in fallback_chain]
        if fallback_chain is not None
        else None
    )
    fp_obj: dict[str, Any] = {
        "owner": owner,
        "session_name": session_name,
        "accelerator": accelerator.upper(),
        "high_mem": bool(high_mem),
        "cu_cap_uc": cu_to_micro_cu(cu_cap) if cu_cap is not None else None,
        "min_vram_gb": int(min_vram_gb or 0),
        "require_bf16": bool(require_bf16),
        "auto_fallback": bool(auto_fallback) if auto_fallback is not None else None,
        "fallback_chain": norm_chain,
        "shared_worker": bool(shared_worker),
        "allow_scheduler": bool(allow_scheduler),
    }
    if allow_higher_cost_fallback is not None:
        fp_obj["allow_higher_cost_fallback"] = bool(allow_higher_cost_fallback)
    if max_rate_per_hour is not None:
        fp_obj["max_rate_per_hour"] = round(float(max_rate_per_hour), 4)
    if duration_minutes is not None:
        fp_obj["duration_minutes"] = int(duration_minutes)
    canonical = json.dumps(fp_obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


class BudgetExceededError(Exception):
    """Raised before provider.allocate() whenever daily, session, capability, or balance guard fails."""

    code: str = "budget_exceeded"
    status_code: int = 409

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.__class__.code
        self.details: dict[str, Any] = details or {}


class BudgetService:
    """Enforces daily_cu_cap, session_cu_cap, capability constraints & balance reservations atomically."""

    def __init__(
        self,
        db: Database,
        repos: Repositories,
        *,
        provider_scope: str = "mock",
        default_max_concurrent_sessions: int | None = None,
        owner_floor_cu: float | None = None,
    ) -> None:
        self.db = db
        self.repos = repos
        self.provider_scope = provider_scope
        self.default_max_concurrent_sessions = default_max_concurrent_sessions
        self.owner_floor_cu: float | None = (
            float(owner_floor_cu) if owner_floor_cu is not None else None
        )
        self.last_settings: dict[str, Any] = {}

    async def get_daily_used(self, *, now: int | None = None) -> float:
        return await self.repos.sessions.sum_daily_cu_used(
            utc_midnight_ms(now), provider_scope=self.provider_scope
        )

    async def get_budget_headroom(
        self, balance: float, *, now: int | None = None
    ) -> dict[str, Any]:
        """Compute current available_to_commit headroom across balance, daily cap, and active reservations in exact microCU."""
        settings = await self.repos.settings.get_all()
        daily_cap = settings.get("daily_cu_cap")
        session_cap = settings.get("session_cu_cap")
        session_cap_uc = cu_to_micro_cu(float(session_cap)) if session_cap is not None else None
        daily_cap_uc = cu_to_micro_cu(float(daily_cap)) if daily_cap is not None else None

        daily_used = await self.repos.sessions.sum_daily_cu_used(
            utc_midnight_ms(now), provider_scope=self.provider_scope
        )
        daily_used_uc = cu_to_micro_cu(daily_used)
        active_reserved_uc, _ = await self.repos.sessions.sum_active_reserved_uc(
            provider_scope=self.provider_scope,
            default_session_cap_uc=session_cap_uc,
        )
        balance_uc = cu_to_micro_cu(float(balance)) if math.isfinite(float(balance)) else 0
        available_balance_uc = max(0, balance_uc - active_reserved_uc)
        daily_remaining_uc: int | None = None
        if daily_cap_uc is not None:
            daily_remaining_uc = max(0, daily_cap_uc - daily_used_uc - active_reserved_uc)

        bounds_uc = [available_balance_uc]
        if daily_remaining_uc is not None:
            bounds_uc.append(daily_remaining_uc)
        available_to_commit_uc = min(bounds_uc)
        min_gpu_rate = min(spec.rate_per_hour for spec in GPU_BY_ID.values())
        return {
            "available_to_commit": round(micro_cu_to_cu(available_to_commit_uc), 4),
            "available_balance": round(micro_cu_to_cu(available_balance_uc), 4),
            "daily_used": round(micro_cu_to_cu(daily_used_uc), 4),
            "active_reserved": round(micro_cu_to_cu(active_reserved_uc), 4),
            "daily_remaining": (
                round(micro_cu_to_cu(daily_remaining_uc), 4)
                if daily_remaining_uc is not None
                else None
            ),
            "min_launch_cu": round(min_gpu_rate, 4),
        }

    async def check_accelerator_affordability(
        self,
        *,
        accelerator: str,
        balance: float,
        balance_observed_at: int | None = None,
        requested_cu_cap: float | None = None,
        duration_minutes: int | None = None,
        exclude_session_id: str | None = None,
        min_vram_gb: int = 0,
        require_bf16: bool = False,
        stop_buffer_seconds: int = DEFAULT_STOP_BUFFER_SECONDS,
        is_admin: bool = True,
        owner_floor_cu: float | None = None,
        conn: Any = None,
    ) -> dict[str, Any]:
        """Validate accelerator capabilities + materialized balance/session/daily/owner-floor commitments in exact microCU."""
        acc = accelerator.upper()
        if acc not in GPU_BY_ID:
            raise ConfigError(f"Unsupported accelerator: {accelerator}")
        raw_balance = float(balance)
        if not math.isfinite(raw_balance) or raw_balance <= 0.0:
            if not is_admin:
                raise BudgetExceededError(
                    "Shared compute capacity temporarily unavailable.",
                    code="shared_capacity_unavailable",
                    details={"blocking_code": "shared_capacity_unavailable", "accelerator": acc},
                )
            raise BudgetExceededError(
                f"Insufficient or invalid CU balance ({raw_balance}) to launch {acc}.",
                details={"balance": raw_balance if math.isfinite(raw_balance) else None, "accelerator": acc},
            )
        spec = GPU_BY_ID[acc]
        if min_vram_gb > 0 and spec.vram_gb < min_vram_gb:
            raise BudgetExceededError(
                f"Accelerator {acc} ({spec.vram_gb} GB VRAM) does not meet required minimum {min_vram_gb} GB VRAM.",
                details={
                    "accelerator": acc,
                    "vram_gb": spec.vram_gb,
                    "min_vram_gb": min_vram_gb,
                },
            )
        if require_bf16 and not spec.supports_bf16:
            raise BudgetExceededError(
                f"Accelerator {acc} does not support native BF16 required by this workload.",
                details={
                    "accelerator": acc,
                    "require_bf16": True,
                    "supports_bf16": False,
                },
            )

        rate = spec.rate_per_hour
        min_launch_uc = compute_rolling_one_hour_uc(rate)
        min_five_min_uc = cu_to_micro_cu((Decimal(str(rate)) * Decimal(5)) / Decimal(60))

        # Reprice duration_minutes against the CURRENT candidate accelerator when no explicit cu_cap is set (AL-P0-06).
        eff_requested_cu_cap = requested_cu_cap
        if eff_requested_cu_cap is None and duration_minutes is not None:
            eff_requested_cu_cap = round(
                micro_cu_to_cu(compute_duration_budget_uc(rate, int(duration_minutes))), 6
            )

        settings = await self.repos.settings.get_all(conn=conn)
        self.last_settings = settings
        daily_cap = settings.get("daily_cu_cap")
        session_cap = settings.get("session_cu_cap")
        session_cap_f = float(session_cap) if session_cap is not None else None
        daily_cap_f = float(daily_cap) if daily_cap is not None else None
        session_cap_uc = cu_to_micro_cu(session_cap_f) if session_cap_f is not None else None
        daily_cap_uc = cu_to_micro_cu(daily_cap_f) if daily_cap_f is not None else None

        # Reconcile any intervening expenditure recorded after provider's balance observation timestamp (P0-04!)
        raw_balance_uc = cu_to_micro_cu(raw_balance)
        intervening_spend = 0.0
        if balance_observed_at is not None:
            intervening_spend = await self.repos.cu_snapshots.sum_spend_after(
                int(balance_observed_at), provider_scope=self.provider_scope, conn=conn
            )
        intervening_spend_uc = cu_to_micro_cu(intervening_spend)
        effective_balance_uc = raw_balance_uc - intervening_spend_uc
        effective_balance = round(micro_cu_to_cu(effective_balance_uc), 6)
        if effective_balance_uc <= 0:
            if not is_admin:
                raise BudgetExceededError(
                    "Shared compute capacity temporarily unavailable.",
                    code="shared_capacity_unavailable",
                    details={"blocking_code": "shared_capacity_unavailable", "accelerator": acc},
                )
            raise BudgetExceededError(
                f"Insufficient live CU balance ({effective_balance:.2f} CU after reconciling {intervening_spend:.4f} CU spend) to launch {acc}.",
                details={
                    "balance": round(raw_balance, 4),
                    "intervening_spend": round(intervening_spend, 4),
                    "effective_balance": round(effective_balance, 4),
                    "accelerator": acc,
                },
            )

        daily_used = await self.repos.sessions.sum_daily_cu_used(
            utc_midnight_ms(), provider_scope=self.provider_scope, conn=conn
        )
        daily_used_uc = cu_to_micro_cu(daily_used)
        active_reserved_uc, _ = await self.repos.sessions.sum_active_reserved_uc(
            exclude_session_id=exclude_session_id,
            provider_scope=self.provider_scope,
            default_session_cap_uc=session_cap_uc,
            conn=conn,
        )
        stop_buffer_uc = compute_stop_buffer_uc(rate, buffer_seconds=stop_buffer_seconds)
        active_reserved = round(micro_cu_to_cu(active_reserved_uc), 6)
        stop_buffer_cu = round(micro_cu_to_cu(stop_buffer_uc), 6)

        committed_daily_uc = daily_used_uc + active_reserved_uc
        available_balance_uc = effective_balance_uc - active_reserved_uc
        eff_floor = owner_floor_cu if owner_floor_cu is not None else self.owner_floor_cu
        owner_floor_uc = (
            cu_to_micro_cu(eff_floor)
            if (not is_admin and eff_floor is not None and float(eff_floor) > 0.0)
            else 0
        )
        spendable_balance_uc = available_balance_uc - owner_floor_uc
        remaining_daily_uc = (
            daily_cap_uc - committed_daily_uc if daily_cap_uc is not None else None
        )

        available_balance = round(micro_cu_to_cu(available_balance_uc), 6)
        remaining_daily = (
            round(micro_cu_to_cu(remaining_daily_uc), 6)
            if remaining_daily_uc is not None
            else None
        )

        def _raise_balance_shortfall(req_total_val_uc: int, req_cap_val: float | None = None) -> None:
            if not is_admin:
                # Wire Contract #3: NEVER leak shared account balance or owner_floor_cu numbers to non-admins!
                raise BudgetExceededError(
                    "Shared compute capacity temporarily unavailable.",
                    code="shared_capacity_unavailable",
                    details={"blocking_code": "shared_capacity_unavailable", "accelerator": acc},
                )
            req_tot = round(micro_cu_to_cu(req_total_val_uc), 6)
            msg = (
                f"Insufficient available CU balance ({max(0.0, available_balance):.2f} CU free of "
                f"{effective_balance:.2f} CU effective, {active_reserved:.2f} CU reserved) "
                + (
                    f"for requested {req_cap_val:.2f} CU grant + {stop_buffer_cu:.4f} CU release buffer on {acc}."
                    if req_cap_val is not None
                    else f"to launch {acc} (requires {req_tot:.4f} CU incl. 90s release buffer)."
                )
            )
            raise BudgetExceededError(
                msg,
                details={
                    "balance": round(raw_balance, 4),
                    "effective_balance": round(effective_balance, 4),
                    "intervening_spend": round(intervening_spend, 4),
                    "active_reserved": round(active_reserved, 4),
                    "available_balance": round(available_balance, 4),
                    "required_cu": req_tot,
                    "stop_buffer_cu": stop_buffer_cu,
                    "accelerator": acc,
                },
            )

        stored_cu_cap: float | None = None

        if eff_requested_cu_cap is not None:
            # 1a. Explicit session CU cap (or duration-derived cap): MUST be backed by available balance, owner_floor_cu & daily cap!
            req_cap_uc = cu_to_micro_cu(eff_requested_cu_cap)
            req_total_uc = req_cap_uc + stop_buffer_uc
            req_cap = round(micro_cu_to_cu(req_cap_uc), 6)
            req_total = round(micro_cu_to_cu(req_total_uc), 6)
            if req_cap_uc <= 0:
                raise BudgetExceededError(
                    "Requested session CU cap must be greater than 0.",
                    details={"requested_cu_cap": req_cap},
                )
            if req_cap_uc < min_five_min_uc:
                raise BudgetExceededError(
                    f"Requested session cap ({req_cap:.4f} CU) is too small for {acc} ({rate:.2f} CU/hr; minimum 5m).",
                    details={
                        "accelerator": acc,
                        "rate_per_hour": rate,
                        "requested_cu_cap": req_cap,
                    },
                )
            if session_cap_uc is not None and req_cap_uc > session_cap_uc:
                raise BudgetExceededError(
                    f"Requested CU cap ({req_cap:.2f}) exceeds configured session cap ({session_cap_f:.2f}).",
                    details={
                        "requested_cu_cap": req_cap,
                        "session_cap": session_cap_f,
                    },
                )
            if spendable_balance_uc < req_total_uc:
                _raise_balance_shortfall(req_total_uc, req_cap)
            if remaining_daily_uc is not None and remaining_daily_uc < req_total_uc:
                raise BudgetExceededError(
                    f"Requested session cap ({req_cap:.2f} CU + {stop_buffer_cu:.4f} CU buffer) exceeds remaining daily budget "
                    f"({max(0.0, remaining_daily or 0.0):.2f} CU; used {daily_used:.2f} + reserved {active_reserved:.2f} / cap {daily_cap_f:.2f}).",
                    details={
                        "requested_cu_cap": req_cap,
                        "required_cu": round(req_total, 6),
                        "stop_buffer_cu": stop_buffer_cu,
                        "remaining_daily": round(remaining_daily or 0.0, 4),
                        "daily_cap": daily_cap_f,
                        "daily_used": daily_used,
                        "active_reserved": round(active_reserved, 4),
                    },
                )
            stored_cu_cap = req_cap
        elif session_cap_uc is not None:
            # 1b. Implicit global session cap: materialize final clamped grant in exact microCU
            min_total_need_uc = min_launch_uc + stop_buffer_uc
            if session_cap_uc <= 0 or session_cap_uc < min_launch_uc:
                raise BudgetExceededError(
                    f"Configured session CU cap ({session_cap_f:.2f} CU) is below 1h burn rate for {acc} ({rate:.2f} CU/hr).",
                    details={
                        "session_cap": session_cap_f,
                        "rate_per_hour": rate,
                        "accelerator": acc,
                    },
                )
            if spendable_balance_uc < min_total_need_uc:
                _raise_balance_shortfall(min_total_need_uc)
            effective_grant_uc = min(session_cap_uc, max(0, spendable_balance_uc - stop_buffer_uc))
            grant_total_uc = effective_grant_uc + stop_buffer_uc
            grant_total = round(micro_cu_to_cu(grant_total_uc), 6)
            if remaining_daily_uc is not None and remaining_daily_uc < grant_total_uc:
                raise BudgetExceededError(
                    f"Daily CU cap exceeded: remaining {max(0.0, remaining_daily or 0.0):.2f} CU "
                    f"(used {daily_used:.2f} + active reserved {active_reserved:.2f} / cap {daily_cap_f:.2f}) "
                    f"cannot cover {grant_total:.4f} CU session grant + buffer for {acc}.",
                    details={
                        "daily_cap": daily_cap_f,
                        "daily_used": daily_used,
                        "active_reserved": round(active_reserved, 4),
                        "remaining_daily": round(remaining_daily or 0.0, 4),
                        "required_cu": round(grant_total, 6),
                        "stop_buffer_cu": stop_buffer_cu,
                        "accelerator": acc,
                    },
                )
            stored_cu_cap = round(micro_cu_to_cu(effective_grant_uc), 6)
        else:
            # 1c. Truly unlimited session (session_cu_cap is None): requires 1h burn floor + stop buffer
            min_total_need_uc = min_launch_uc + stop_buffer_uc
            min_total_need = round(micro_cu_to_cu(min_total_need_uc), 6)
            if spendable_balance_uc < min_total_need_uc:
                _raise_balance_shortfall(min_total_need_uc)
            if remaining_daily_uc is not None and remaining_daily_uc < min_total_need_uc:
                raise BudgetExceededError(
                    f"Daily CU cap exceeded: remaining {max(0.0, remaining_daily or 0.0):.2f} CU "
                    f"(used {daily_used:.2f} + active reserved {active_reserved:.2f} / cap {daily_cap_f:.2f}) "
                    f"cannot launch {acc} (requires {min_total_need:.4f} CU incl. 90s release buffer).",
                    details={
                        "daily_cap": daily_cap_f,
                        "daily_used": daily_used,
                        "active_reserved": round(active_reserved, 4),
                        "remaining_daily": round(remaining_daily or 0.0, 4),
                        "required_cu": round(min_total_need, 6),
                        "stop_buffer_cu": stop_buffer_cu,
                        "accelerator": acc,
                    },
                )
            stored_cu_cap = None

        return {
            "accelerator": acc,
            "rate_per_hour": rate,
            "effective_cu_cap": stored_cu_cap,
            "daily_used": daily_used,
            "active_reserved": round(active_reserved, 4),
            "daily_cap": daily_cap_f,
            "session_cap": session_cap_f,
        }

    def _idem_storage_key(self, request_key: str, owner: str = "local") -> str:
        return f"_idem_start:{self.provider_scope}:{owner}:{request_key}"

    async def get_member_quota_summary(
        self,
        *,
        owner: str,
        is_admin: bool = False,
        balance: float | None = None,
        principal_quota: QuotaProfile | None = None,
        now: int | None = None,
        conn: Any = None,
    ) -> dict[str, Any]:
        """Compute personal windowed quota summary using exact integer microCU headroom H(u)."""
        ts = now if now is not None else now_ms()
        day_start = utc_midnight_ms(ts)
        week_start = utc_week_start_ms(ts)
        month_start = utc_month_start_ms(ts)

        quota_row = await self.repos.user_quotas.get(owner, conn=conn)
        if quota_row is not None:
            profile = self.repos.user_quotas.dict_to_profile(quota_row)
            revision = int(quota_row.get("revision") or 1)
        elif principal_quota is not None:
            profile = principal_quota
            revision = 1
        elif is_admin:
            profile = QuotaProfile(
                compute_enabled=True,
                plan_name="admin",
                daily_cu_cap_uc=None,
                period_cu_cap_uc=None,
                session_cu_cap_uc=None,
                allowed_accelerators=tuple(GPU_BY_ID.keys()),
                max_concurrent_sessions=int(self.default_max_concurrent_sessions or 1),
                access_epoch=1,
                source_revision=1,
            )
            revision = 1
        else:
            profile = QuotaProfile(compute_enabled=False, plan_name="learner")
            revision = 1

        daily_used_uc = await self.repos.sessions.sum_ledger_consumed_uc(
            since_ms=day_start, owner=owner, provider_scope=self.provider_scope, conn=conn
        )
        weekly_used_uc = await self.repos.sessions.sum_ledger_consumed_uc(
            since_ms=week_start, owner=owner, provider_scope=self.provider_scope, conn=conn
        )
        monthly_used_uc = await self.repos.sessions.sum_ledger_consumed_uc(
            since_ms=month_start, owner=owner, provider_scope=self.provider_scope, conn=conn
        )
        total_used_uc = await self.repos.sessions.sum_ledger_consumed_uc(
            since_ms=None, owner=owner, provider_scope=self.provider_scope, conn=conn
        )
        reserved_uc, stop_buf_uc = await self.repos.sessions.sum_active_reserved_uc(
            owner=owner,
            provider_scope=self.provider_scope,
            default_session_cap_uc=profile.session_cu_cap_uc,
            conn=conn,
        )

        # H(u) = min_{w in W(u)} max(0, C_w - U_w - R_w)
        # For admin account_balance bound, deduct fleet-wide active reservations (owner=None)!
        window_headrooms: list[tuple[str, int]] = []
        if profile.daily_cu_cap_uc is not None:
            window_headrooms.append(
                ("daily", max(0, int(profile.daily_cu_cap_uc) - daily_used_uc - reserved_uc))
            )
        if profile.period_cu_cap_uc is not None:
            window_headrooms.append(
                ("period", max(0, int(profile.period_cu_cap_uc) - total_used_uc - reserved_uc))
            )
        if is_admin and balance is not None and math.isfinite(float(balance)):
            fleet_reserved_uc, _ = await self.repos.sessions.sum_active_reserved_uc(
                owner=None,
                provider_scope=self.provider_scope,
                conn=conn,
            )
            bal_uc = max(0, cu_to_micro_cu(balance) - fleet_reserved_uc)
            window_headrooms.append(("account_balance", bal_uc))

        expired = profile.expires_at_ms is not None and ts >= int(profile.expires_at_ms)
        if not profile.compute_enabled or expired:
            avail_uc = 0
            binding_window: str | None = "period" if expired else "daily"
        elif window_headrooms:
            binding_window, avail_uc = min(window_headrooms, key=lambda pair: pair[1])
        else:
            binding_window = None
            avail_uc = 0

        def _opt_cu(val_uc: int | None) -> float | None:
            return round(micro_cu_to_cu(val_uc), 6) if val_uc is not None else None

        daily_rem_uc = (
            max(0, int(profile.daily_cu_cap_uc) - daily_used_uc - reserved_uc)
            if profile.daily_cu_cap_uc is not None
            else None
        )
        period_rem_uc = (
            max(0, int(profile.period_cu_cap_uc) - total_used_uc - reserved_uc)
            if profile.period_cu_cap_uc is not None
            else None
        )
        windows = {
            "daily": {
                "window": "daily",
                "cap_cu": _opt_cu(profile.daily_cu_cap_uc),
                "used_cu": round(micro_cu_to_cu(daily_used_uc), 6),
                "reserved_cu": round(micro_cu_to_cu(reserved_uc), 6),
                "remaining_cu": _opt_cu(daily_rem_uc),
                "cap_uc": profile.daily_cu_cap_uc,
                "used_uc": daily_used_uc,
                "reserved_uc": reserved_uc,
                "remaining_uc": daily_rem_uc,
                "window_start_ms": day_start,
            },
            "weekly": {
                "window": "weekly",
                "cap_cu": None,
                "used_cu": round(micro_cu_to_cu(weekly_used_uc), 6),
                "reserved_cu": round(micro_cu_to_cu(reserved_uc), 6),
                "remaining_cu": None,
                "cap_uc": None,
                "used_uc": weekly_used_uc,
                "reserved_uc": reserved_uc,
                "remaining_uc": None,
                "window_start_ms": week_start,
            },
            "monthly": {
                "window": "monthly",
                "cap_cu": None,
                "used_cu": round(micro_cu_to_cu(monthly_used_uc), 6),
                "reserved_cu": round(micro_cu_to_cu(reserved_uc), 6),
                "remaining_cu": None,
                "cap_uc": None,
                "used_uc": monthly_used_uc,
                "reserved_uc": reserved_uc,
                "remaining_uc": None,
                "window_start_ms": month_start,
            },
            "total": {
                "window": "total",
                "cap_cu": _opt_cu(profile.period_cu_cap_uc),
                "used_cu": round(micro_cu_to_cu(total_used_uc), 6),
                "reserved_cu": round(micro_cu_to_cu(reserved_uc), 6),
                "remaining_cu": _opt_cu(period_rem_uc),
                "cap_uc": profile.period_cu_cap_uc,
                "used_uc": total_used_uc,
                "reserved_uc": reserved_uc,
                "remaining_uc": period_rem_uc,
            },
        }

        return {
            "plan_name": profile.plan_name,
            "compute_enabled": bool(profile.compute_enabled and not expired),
            "daily_cap_cu": _opt_cu(profile.daily_cu_cap_uc),
            "daily_used_cu": round(micro_cu_to_cu(daily_used_uc), 6),
            "weekly_cap_cu": None,
            "weekly_used_cu": round(micro_cu_to_cu(weekly_used_uc), 6),
            "monthly_cap_cu": None,
            "monthly_used_cu": round(micro_cu_to_cu(monthly_used_uc), 6),
            "total_cap_cu": _opt_cu(profile.period_cu_cap_uc),
            "total_used_cu": round(micro_cu_to_cu(total_used_uc), 6),
            "period_cap_cu": _opt_cu(profile.period_cu_cap_uc),
            "period_used_cu": round(micro_cu_to_cu(total_used_uc), 6),
            "session_cap_cu": _opt_cu(profile.session_cu_cap_uc),
            "reserved_cu": round(micro_cu_to_cu(reserved_uc), 6),
            "stop_buffer_reserved_cu": round(micro_cu_to_cu(stop_buf_uc), 6),
            "available_to_commit_cu": round(micro_cu_to_cu(avail_uc), 6),
            "binding_window": binding_window,
            "windows": windows,
            "allowed_accelerators": list(profile.normalized_accelerators()),
            "max_concurrent_sessions": int(profile.max_concurrent_sessions),
            "max_idle_minutes": profile.max_idle_minutes,
            "max_runtime_minutes": profile.max_runtime_minutes,
            "expires_at_ms": profile.expires_at_ms,
            "access_epoch": int(profile.access_epoch),
            "source_revision": int(profile.source_revision),
            "revision": revision,
        }

    async def check_owner_quota_in_txn(
        self,
        *,
        owner: str,
        accelerator: str,
        requested_cu_cap: float | None,
        duration_minutes: int | None = None,
        stop_buffer_seconds: int = DEFAULT_STOP_BUFFER_SECONDS,
        exclude_session_id: str | None = None,
        max_global_concurrent: int | None = None,
        is_admin: bool = True,
        principal_quota: QuotaProfile | None = None,
        conn: Any,
    ) -> dict[str, Any]:
        """Enforce `user_quotas` projection (fail-closed for non-admins) and global concurrency cap inside BEGIN IMMEDIATE."""
        acc = accelerator.upper()
        spec = GPU_BY_ID[acc]
        stop_buffer_uc = compute_stop_buffer_uc(spec.rate_per_hour, buffer_seconds=stop_buffer_seconds)
        ts = now_ms()

        if max_global_concurrent is not None and max_global_concurrent >= 1:
            active_total = await self.repos.sessions.count_active_managed(
                exclude_session_id=exclude_session_id,
                provider_scope=self.provider_scope,
                conn=conn,
            )
            if active_total >= max_global_concurrent:
                raise BudgetExceededError(
                    f"Active GPU slot limit reached ({active_total}/{max_global_concurrent}). Stop the running session first.",
                    details={
                        "reason": "max_concurrent_sessions",
                        "active_sessions": active_total,
                        "max_concurrent_sessions": max_global_concurrent,
                    },
                )

        quota_row = await self.repos.user_quotas.get(owner, conn=conn)
        if quota_row is None:
            if principal_quota is not None:
                profile = principal_quota
                quota_rev: int | None = None
            elif not is_admin:
                raise BudgetExceededError(
                    "Cloud GPU compute is not enabled for this account (no quota grant present).",
                    details={"reason": "compute_disabled", "owner": owner},
                )
            else:
                return {
                    "stop_buffer_uc": stop_buffer_uc,
                    "access_epoch": 1,
                    "quota_revision": None,
                    "quota_snapshot_json": None,
                    "effective_cu_cap": requested_cu_cap,
                }
        else:
            profile = self.repos.user_quotas.dict_to_profile(quota_row)
            quota_rev = int(quota_row["revision"])

        if not profile.compute_enabled:
            raise BudgetExceededError(
                "Compute access is currently paused or not enabled for this account.",
                details={"reason": "compute_disabled", "owner": owner},
            )
        if profile.expires_at_ms is not None and ts >= int(profile.expires_at_ms):
            raise BudgetExceededError(
                "Compute quota entitlement has expired.",
                details={"reason": "quota_expired", "expires_at_ms": profile.expires_at_ms},
            )
        allowed_accs = profile.normalized_accelerators()
        if allowed_accs and acc not in allowed_accs:
            raise BudgetExceededError(
                f"Accelerator {acc} is not permitted by your quota plan (allowed: {', '.join(allowed_accs)}).",
                details={"reason": "accelerator_not_allowed", "accelerator": acc, "allowed_accelerators": list(allowed_accs)},
            )

        owner_active = await self.repos.sessions.count_active_managed(
            owner=owner,
            exclude_session_id=exclude_session_id,
            provider_scope=self.provider_scope,
            conn=conn,
        )
        if owner_active >= int(profile.max_concurrent_sessions):
            raise BudgetExceededError(
                f"Personal concurrent session limit reached ({owner_active}/{profile.max_concurrent_sessions}).",
                details={
                    "reason": "owner_max_concurrent_sessions",
                    "active_sessions": owner_active,
                    "max_concurrent_sessions": int(profile.max_concurrent_sessions),
                },
            )

        eff_cap_cu = requested_cu_cap
        if eff_cap_cu is None and duration_minutes is not None:
            eff_cap_cu = round(
                micro_cu_to_cu(compute_duration_budget_uc(spec.rate_per_hour, int(duration_minutes))),
                6,
            )

        if profile.session_cu_cap_uc is not None:
            prof_sess_cu = micro_cu_to_cu(profile.session_cu_cap_uc)
            if eff_cap_cu is None:
                eff_cap_cu = prof_sess_cu
            elif cu_to_micro_cu(eff_cap_cu) > profile.session_cu_cap_uc:
                raise BudgetExceededError(
                    f"Requested session cap ({eff_cap_cu:.2f} CU) exceeds personal session limit ({prof_sess_cu:.2f} CU).",
                    details={"reason": "session_quota_exceeded", "session_cap_cu": prof_sess_cu},
                )

        # AL-P0-04: Account for global session_cu_cap BEFORE validating personal daily/period windows so
        # global session_cu_cap can NEVER silently expand a member's reservation past personal caps!
        cur_settings_for_quota = await self.repos.settings.get_all(conn=conn)
        raw_global_sess_cap = cur_settings_for_quota.get("session_cu_cap")
        global_sess_cap_uc = (
            cu_to_micro_cu(float(raw_global_sess_cap))
            if raw_global_sess_cap is not None
            else None
        )
        one_hour_uc = compute_rolling_one_hour_uc(spec.rate_per_hour)
        if eff_cap_cu is None and global_sess_cap_uc is not None:
            eff_cap_uc: int | None = global_sess_cap_uc
        elif eff_cap_cu is not None and global_sess_cap_uc is not None:
            eff_cap_uc = min(cu_to_micro_cu(eff_cap_cu), global_sess_cap_uc)
        elif eff_cap_cu is not None:
            eff_cap_uc = cu_to_micro_cu(eff_cap_cu)
        else:
            eff_cap_uc = None

        is_implicit_global_cap = (
            requested_cu_cap is None
            and duration_minutes is None
            and profile.session_cu_cap_uc is None
            and global_sess_cap_uc is not None
        )

        # BE-04 / AL-P0-04: Validate & clamp against personal daily/period windows using exact microCU
        if profile.daily_cu_cap_uc is not None or profile.period_cu_cap_uc is not None:
            owner_reserved_uc, _ = await self.repos.sessions.sum_active_reserved_uc(
                owner=owner,
                exclude_session_id=exclude_session_id,
                provider_scope=self.provider_scope,
                default_session_cap_uc=profile.session_cu_cap_uc,
                conn=conn,
            )
            rem_day_uc: int | None = None
            rem_period_uc: int | None = None
            if profile.daily_cu_cap_uc is not None:
                daily_used_uc = await self.repos.sessions.sum_ledger_consumed_uc(
                    since_ms=utc_midnight_ms(ts),
                    owner=owner,
                    provider_scope=self.provider_scope,
                    conn=conn,
                )
                rem_day_uc = int(profile.daily_cu_cap_uc) - daily_used_uc - owner_reserved_uc
            if profile.period_cu_cap_uc is not None:
                total_used_uc = await self.repos.sessions.sum_ledger_consumed_uc(
                    since_ms=None,
                    owner=owner,
                    provider_scope=self.provider_scope,
                    conn=conn,
                )
                rem_period_uc = int(profile.period_cu_cap_uc) - total_used_uc - owner_reserved_uc

            if is_implicit_global_cap and eff_cap_uc is not None:
                # Clamp implicit global session cap to personal headroom (keeping >= 1h floor if affordable)
                tightest = eff_cap_uc
                if rem_day_uc is not None:
                    tightest = min(tightest, max(0, rem_day_uc - stop_buffer_uc))
                if rem_period_uc is not None:
                    tightest = min(tightest, max(0, rem_period_uc - stop_buffer_uc))
                if tightest >= one_hour_uc:
                    eff_cap_uc = tightest

            need_run_uc = eff_cap_uc if eff_cap_uc is not None else one_hour_uc
            need_total_uc = need_run_uc + stop_buffer_uc

            if rem_day_uc is not None and rem_day_uc < need_total_uc:
                raise BudgetExceededError(
                    "Personal daily CU quota exceeded (including 90s release risk buffer).",
                    details={
                        "reason": "daily_quota_exceeded",
                        "required_uc": need_total_uc,
                        "remaining_uc": max(0, rem_day_uc),
                        "stop_buffer_uc": stop_buffer_uc,
                    },
                )
            if rem_period_uc is not None and rem_period_uc < need_total_uc:
                raise BudgetExceededError(
                    "Personal total/period CU quota exceeded (including 90s release risk buffer).",
                    details={
                        "reason": "period_quota_exceeded",
                        "required_uc": need_total_uc,
                        "remaining_uc": max(0, rem_period_uc),
                        "stop_buffer_uc": stop_buffer_uc,
                    },
                )

        resolved_eff_cap_cu = (
            round(micro_cu_to_cu(eff_cap_uc), 6) if eff_cap_uc is not None else None
        )
        return {
            "stop_buffer_uc": stop_buffer_uc,
            "access_epoch": int(profile.access_epoch),
            "quota_revision": quota_rev,
            "quota_snapshot_json": json.dumps(profile.canonical_payload(), sort_keys=True),
            "effective_cu_cap": resolved_eff_cap_cu,
        }

    async def lookup_idempotent_session(
        self,
        *,
        request_key: str,
        owner: str,
        fingerprint: str,
        conn: Any = None,
    ) -> dict[str, Any] | None:
        """Validate scope + owner + full fingerprint for an existing Idempotency-Key; raise 409 on conflict/resolved."""
        record = await self.repos.settings.get_value(
            self._idem_storage_key(request_key, owner), None, conn=conn
        )
        session: dict[str, Any] | None = None
        if isinstance(record, dict) and record.get("session_id"):
            if (
                record.get("provider_scope", self.provider_scope) != self.provider_scope
                or record.get("owner") != owner
                or record.get("fingerprint") != fingerprint
            ):
                raise ProviderError(
                    f"Idempotency-Key '{request_key}' was already used with a different owner or request parameters.",
                    code="idempotency_conflict",
                    status_code=409,
                    retryable=False,
                    details={"request_key": request_key},
                )
            session = await self.repos.sessions.get(
                str(record["session_id"]), provider_scope=self.provider_scope, conn=conn
            )
        else:
            scoped_rk = f"{self.provider_scope}:{owner}:{request_key}"
            session = await self.repos.sessions.get_by_request_key(
                scoped_rk, owner=owner, provider_scope=self.provider_scope, conn=conn
            )
            if session is None:
                session = await self.repos.sessions.get_by_request_key(
                    request_key, owner=owner, provider_scope=self.provider_scope, conn=conn
                )
            if session is not None:
                stored_fp = session.get("request_fingerprint")
                if session.get("owner") != owner or (stored_fp and stored_fp != fingerprint):
                    raise ProviderError(
                        f"Idempotency-Key '{request_key}' was already used with different owner or parameters.",
                        code="idempotency_conflict",
                        status_code=409,
                        retryable=False,
                        details={"request_key": request_key},
                    )

        if session is None:
            return None

        if session["status"] not in {"STARTING", "RUNNING"}:
            raise ProviderError(
                f"Idempotency-Key '{request_key}' already resolved with status '{session['status']}'. "
                "Use a new Idempotency-Key for a fresh launch.",
                code="idempotency_conflict",
                status_code=409,
                retryable=False,
                details={
                    "session_id": session["id"],
                    "status": session["status"],
                    "error": session.get("error"),
                    "stop_reason": session.get("stop_reason"),
                },
            )
        return session

    async def reserve_session_atomically(
        self,
        *,
        name: str,
        accelerator: str,
        high_mem: bool,
        owner: str,
        balance: float,
        balance_observed_at: int | None = None,
        requested_cu_cap: float | None = None,
        duration_minutes: int | None = None,
        min_vram_gb: int = 0,
        require_bf16: bool = False,
        auto_fallback: bool | None = None,
        fallback_chain: list[str] | None = None,
        shared_worker: bool = False,
        allow_scheduler: bool = False,
        request_key: str | None = None,
        stop_buffer_seconds: int = DEFAULT_STOP_BUFFER_SECONDS,
        max_concurrent_sessions: int | None = None,
        allow_higher_cost_fallback: bool | None = None,
        max_rate_per_hour: float | None = None,
        is_admin: bool = True,
        principal_quota: QuotaProfile | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Atomically check idempotency, owner quota, concurrency, owner_floor_cu & budget, and reserve a STARTING row."""
        acc = accelerator.upper()
        if acc not in GPU_BY_ID:
            raise ConfigError(f"Unsupported accelerator: {accelerator}")
        spec = GPU_BY_ID[acc]

        async with self.db.transaction(immediate=True) as conn:
            cur_settings = await self.repos.settings.get_all(conn=conn)
            eff_auto_fallback = (
                bool(cur_settings.get("auto_fallback", True))
                if auto_fallback is None
                else bool(auto_fallback)
            )
            eff_fallback_chain = (
                [str(x).strip().upper() for x in fallback_chain]
                if fallback_chain is not None
                else [
                    str(x).strip().upper()
                    for x in cur_settings.get("fallback_chain", list(DEFAULT_FALLBACK_CHAIN))
                ]
            )
            fingerprint = make_start_fingerprint(
                owner=owner,
                session_name=name,
                accelerator=acc,
                high_mem=high_mem,
                cu_cap=requested_cu_cap,
                min_vram_gb=min_vram_gb,
                require_bf16=require_bf16,
                auto_fallback=eff_auto_fallback,
                fallback_chain=eff_fallback_chain,
                shared_worker=shared_worker,
                allow_scheduler=allow_scheduler,
                allow_higher_cost_fallback=allow_higher_cost_fallback,
                max_rate_per_hour=max_rate_per_hour,
                duration_minutes=duration_minutes,
            )

            # 1. Atomic Idempotency-Key validation (scoped to provider_scope + owner + fingerprint!)
            if request_key:
                existing = await self.lookup_idempotent_session(
                    request_key=request_key,
                    owner=owner,
                    fingerprint=fingerprint,
                    conn=conn,
                )
                if existing is not None:
                    return existing, True

            # 2. Check existing active managed session with the same name strictly scoped to (scope, owner, name) (Neon-05)
            active_same = await self.repos.sessions.get_active_by_name(
                name, owner=owner, provider_scope=self.provider_scope, include_external=False, conn=conn
            )
            if active_same is not None:
                if active_same["status"] in {"STOPPING", "CLEANUP_PENDING"}:
                    raise ProviderError(
                        f"Session '{name}' is currently '{active_same['status']}' and cannot be reused yet.",
                        code="session_conflict",
                        status_code=409,
                        retryable=False,
                        details={"session_id": active_same["id"], "status": active_same["status"]},
                    )

                active_spec = GPU_BY_ID.get(active_same["accelerator"].upper(), spec)
                same_acc = active_same["accelerator"].upper() == acc
                same_high_mem = bool(active_same["high_mem"]) == bool(high_mem)
                same_shared = bool(active_same.get("shared_worker", False)) == bool(shared_worker)
                same_allow_sched = bool(active_same.get("allow_scheduler", False)) == bool(
                    allow_scheduler
                )
                existing_cap = active_same.get("cu_cap")
                cap_tighter = requested_cu_cap is not None and (
                    existing_cap is None or float(requested_cu_cap) < float(existing_cap)
                )
                vram_insufficient = min_vram_gb > 0 and active_spec.vram_gb < min_vram_gb
                bf16_insufficient = require_bf16 and not active_spec.supports_bf16
                if (
                    not same_acc
                    or not same_high_mem
                    or not same_shared
                    or not same_allow_sched
                    or cap_tighter
                    or vram_insufficient
                    or bf16_insufficient
                ):
                    raise ProviderError(
                        f"Active session '{name}' already running on {active_same['accelerator']} "
                        f"with incompatible parameters (requested {acc}). Stop it or use a distinct session_name.",
                        code="session_conflict",
                        status_code=409,
                        retryable=False,
                        details={
                            "session_id": active_same["id"],
                            "active_accelerator": active_same["accelerator"],
                            "requested_accelerator": acc,
                        },
                    )

                if request_key:
                    await self.repos.settings.set_internal(
                        self._idem_storage_key(request_key, owner),
                        {
                            "session_id": active_same["id"],
                            "provider_scope": self.provider_scope,
                            "owner": owner,
                            "fingerprint": fingerprint,
                        },
                        conn=conn,
                    )
                return active_same, True

            # 3. Enforce personal quota projection + concurrency cap + stop_buffer_uc atomically
            eff_max_concurrent = (
                max_concurrent_sessions
                if max_concurrent_sessions is not None
                else self.default_max_concurrent_sessions
            )
            quota_check = await self.check_owner_quota_in_txn(
                owner=owner,
                accelerator=acc,
                requested_cu_cap=requested_cu_cap,
                duration_minutes=duration_minutes,
                stop_buffer_seconds=stop_buffer_seconds,
                max_global_concurrent=eff_max_concurrent,
                is_admin=is_admin,
                principal_quota=principal_quota,
                conn=conn,
            )

            # 4. Validate global balance/session/daily/owner_floor_cu commitments atomically (incl. stop_buffer_uc)
            check = await self.check_accelerator_affordability(
                accelerator=acc,
                balance=balance,
                balance_observed_at=balance_observed_at,
                requested_cu_cap=quota_check["effective_cu_cap"],
                duration_minutes=duration_minutes if quota_check["effective_cu_cap"] is None else None,
                min_vram_gb=min_vram_gb,
                require_bf16=require_bf16,
                stop_buffer_seconds=stop_buffer_seconds,
                is_admin=is_admin,
                conn=conn,
            )

            # 5. Insert STARTING reservation row (`allocation_phase='RESERVED'`) + per-owner idempotency record
            ts = now_ms()
            session = await self.repos.sessions.create(
                {
                    "owner": owner,
                    "billing_owner": owner,
                    "provider_scope": self.provider_scope,
                    "name": name,
                    "accelerator": acc,
                    "high_mem": high_mem,
                    "min_vram_gb": int(min_vram_gb or 0),
                    "require_bf16": bool(require_bf16),
                    "shared_worker": bool(shared_worker),
                    "allow_scheduler": bool(allow_scheduler),
                    "status": "STARTING",
                    "allocation_phase": "RESERVED",
                    "created_at": ts,
                    "last_activity_at": ts,
                    "last_accounted_at": ts,
                    "vram_total_mb": float(spec.vram_gb * 1024),
                    "cu_used": 0.0,
                    "cu_cap": check["effective_cu_cap"],
                    "stop_buffer_uc": int(quota_check["stop_buffer_uc"]),
                    "rate_per_hour": spec.rate_per_hour,
                    "request_key": f"{self.provider_scope}:{owner}:{request_key}" if request_key else None,
                    "request_fingerprint": fingerprint,
                    "access_epoch": int(quota_check["access_epoch"]),
                    "quota_revision": quota_check["quota_revision"],
                    "quota_snapshot_json": quota_check["quota_snapshot_json"],
                },
                conn=conn,
            )
            if request_key:
                await self.repos.settings.set_internal(
                    self._idem_storage_key(request_key, owner),
                    {
                        "session_id": session["id"],
                        "provider_scope": self.provider_scope,
                        "owner": owner,
                        "fingerprint": fingerprint,
                    },
                    conn=conn,
                )
            return session, False

    async def atomic_reprice_session(
        self,
        *,
        session_id: str,
        new_accelerator: str,
        balance: float,
        balance_observed_at: int | None = None,
        requested_cu_cap: float | None = None,
        duration_minutes: int | None = None,
        min_vram_gb: int = 0,
        require_bf16: bool = False,
        stop_buffer_seconds: int = DEFAULT_STOP_BUFFER_SECONDS,
        max_concurrent_sessions: int | None = None,
        is_admin: bool = True,
        principal_quota: QuotaProfile | None = None,
    ) -> dict[str, Any]:
        """Atomically verify live balance, owner quota, owner_floor_cu, concurrency cap & stop_buffer_uc, and reprice."""
        acc = new_accelerator.upper()
        if acc not in GPU_BY_ID:
            raise ConfigError(f"Unsupported fallback accelerator: {new_accelerator}")
        spec = GPU_BY_ID[acc]
        eff_max_concurrent = (
            max_concurrent_sessions
            if max_concurrent_sessions is not None
            else self.default_max_concurrent_sessions
        )

        async with self.db.transaction(immediate=True) as conn:
            current = await self.repos.sessions.get(
                session_id, provider_scope=self.provider_scope, conn=conn
            )
            if current is None or current["status"] != "STARTING":
                raise ProviderError(
                    f"Session '{session_id}' is no longer STARTING (status={current['status'] if current else 'missing'}).",
                    code="session_stopped_during_start",
                    status_code=409,
                    retryable=False,
                )

            quota_check = await self.check_owner_quota_in_txn(
                owner=str(current.get("owner") or "local"),
                accelerator=acc,
                requested_cu_cap=requested_cu_cap,
                duration_minutes=duration_minutes,
                stop_buffer_seconds=stop_buffer_seconds,
                exclude_session_id=session_id,
                max_global_concurrent=eff_max_concurrent,
                is_admin=is_admin,
                principal_quota=principal_quota,
                conn=conn,
            )
            check = await self.check_accelerator_affordability(
                accelerator=acc,
                balance=balance,
                balance_observed_at=balance_observed_at,
                requested_cu_cap=quota_check["effective_cu_cap"],
                duration_minutes=duration_minutes if quota_check["effective_cu_cap"] is None else None,
                exclude_session_id=session_id,
                min_vram_gb=min_vram_gb,
                require_bf16=require_bf16,
                stop_buffer_seconds=stop_buffer_seconds,
                is_admin=is_admin,
                conn=conn,
            )

            updated = await self.repos.sessions.update(
                session_id,
                {
                    "accelerator": acc,
                    "rate_per_hour": spec.rate_per_hour,
                    "vram_total_mb": float(spec.vram_gb * 1024),
                    "cu_cap": check["effective_cu_cap"],
                    "stop_buffer_uc": int(quota_check["stop_buffer_uc"]),
                },
                expected_status="STARTING",
                conn=conn,
            )
            if updated is None:
                raise ProviderError(
                    f"Session '{session_id}' transitioned out of STARTING during fallback reprice.",
                    code="session_stopped_during_start",
                    status_code=409,
                    retryable=False,
                )
            return updated
