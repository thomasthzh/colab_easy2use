"""Personal and admin Compute Unit runway forecasting using exact Decimal math and zero global-balance leakage."""

from __future__ import annotations

from decimal import Decimal, ROUND_FLOOR
from typing import Any

from ..auth.base import MICRO_CU_SCALE, micro_cu_to_cu
from ..config import DEFAULT_STOP_BUFFER_SECONDS, GPU_CATALOG
from .allocation_policy import compute_stop_buffer_uc, decimal_floor_div


def compute_runway_for_budget_uc(
    available_uc: int,
    *,
    allowed_accelerators: tuple[str, ...] | list[str] | None = None,
    stop_buffer_seconds: int = DEFAULT_STOP_BUFFER_SECONDS,
) -> list[dict[str, Any]]:
    """Compute exact runnable hours (continuous) and 15m discrete multi-start counts per GPU tier."""
    avail = max(0, int(available_uc))
    allowed_set = (
        {str(a).strip().upper() for a in allowed_accelerators if str(a).strip()}
        if allowed_accelerators is not None
        else None
    )
    rows: list[dict[str, Any]] = []
    for spec in GPU_CATALOG:
        if allowed_set is not None and spec.id not in allowed_set:
            continue
        rate_dec = Decimal(str(spec.rate_per_hour))
        buf_uc = compute_stop_buffer_uc(rate_dec, buffer_seconds=stop_buffer_seconds)
        net_uc = max(0, avail - buf_uc)
        net_cu = Decimal(net_uc) / Decimal(MICRO_CU_SCALE)
        hours = float((net_cu / rate_dec).quantize(Decimal("0.01"), rounding=ROUND_FLOOR)) if rate_dec > 0 else 0.0
        cost_15m_uc = int(((rate_dec * Decimal(MICRO_CU_SCALE)) / Decimal(4)).to_integral_value(rounding=ROUND_FLOOR))
        discrete_15m_total_uc = cost_15m_uc + buf_uc
        sessions_15m = (avail // discrete_15m_total_uc) if discrete_15m_total_uc > 0 else 0
        rows.append(
            {
                "accelerator": spec.id,
                "name": spec.name,
                "rate_per_hour": spec.rate_per_hour,
                "stop_buffer_cu": round(micro_cu_to_cu(buf_uc), 6),
                "runnable_hours": max(0.0, hours),
                "sessions_15m": max(0, sessions_15m),
            }
        )
    return rows


class ForecastService:
    """Builds role-aware CU burn forecasts without leaking global account balances to non-admins."""

    def __init__(self, repos: Any, budget: Any, *, provider_scope: str = "mock") -> None:
        self.repos = repos
        self.budget = budget
        self.provider_scope = provider_scope

    async def personal_forecast(
        self,
        owner: str,
        *,
        is_admin: bool = False,
        balance: float | None = None,
        expose_account_balance: bool = False,
    ) -> dict[str, Any]:
        """Compute personal headroom forecast strictly from the owner's own quota projection."""
        summary = await self.budget.get_member_quota_summary(
            owner=owner,
            is_admin=is_admin,
            balance=balance if (is_admin or expose_account_balance) else None,
        )
        avail_cu = float(summary.get("available_to_commit_cu") or 0.0)
        avail_uc = int(round(avail_cu * MICRO_CU_SCALE))
        allowed = summary.get("allowed_accelerators")
        runways = compute_runway_for_budget_uc(
            avail_uc,
            allowed_accelerators=allowed if not is_admin else None,
        )
        return {
            "owner": owner,
            "scope": "global_and_personal" if (is_admin or expose_account_balance) else "personal_only",
            "available_to_commit_cu": round(avail_cu, 4),
            "binding_window": summary.get("binding_window"),
            "runways": runways,
        }
