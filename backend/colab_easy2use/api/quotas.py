from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from ..auth.base import Principal
from ..auth.middleware import make_error_response
from ..db.repositories import now_ms

router = APIRouter(prefix="/api/v1/quotas", tags=["quotas"])


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "") or ""


def _principal(request: Request) -> Principal | None:
    p = getattr(request.state, "principal", None)
    return p if isinstance(p, Principal) else None


async def build_personal_quota_summary(
    state: Any,
    owner: str,
    *,
    principal: Principal | None = None,
) -> dict[str, Any]:
    """Compute personal windowed quota summary H(u) via canonical BudgetService.get_member_quota_summary().

    Non-admins NEVER receive global account balance (`balance=None`).
    Admins pass cached account balance so unlimited admin headroom H(u) reflects
    `max(0, balance - fleet_reserved)` instead of `0.00 CU`.
    """
    is_admin = (
        principal is None and state.config.auth_mode == "none" and owner == "local"
    ) or (principal is not None and principal.is_admin())

    admin_balance: float | None = None
    if is_admin:
        usage_cache = getattr(state, "usage_cache", None)
        usage_info = (
            usage_cache.last_usage
            if usage_cache is not None
            else getattr(state, "_usage_cache", None)
        )
        if usage_info is not None:
            admin_balance = float(usage_info.balance)

    return await state.budget.get_member_quota_summary(
        owner=owner,
        is_admin=is_admin,
        balance=admin_balance,
        principal_quota=principal.quota_profile if principal is not None else None,
    )


@router.get("/me")
async def get_my_quota(request: Request) -> Any:
    """Return strictly personal windowed quota DTO for the caller (ZERO global balance/usage)."""
    state = request.app.state.app_state
    principal = _principal(request)
    if principal is None and state.config.auth_mode != "none":
        return make_error_response(
            status_code=401,
            code="unauthenticated",
            message="Authentication required",
            request_id=_request_id(request),
        )
    owner = principal.id if principal is not None else "local"
    summary = await build_personal_quota_summary(state, owner, principal=principal)
    active = await state.repos.sessions.list_active(
        provider_scope=state.config.provider_scope,
        owner=owner,
        include_external=False,
    )
    uncertain_cu = sum(
        float(s.get("cu_cap") or s.get("rate_per_hour") or 0.0)
        for s in active
        if s.get("status") == "CLEANUP_PENDING" or s.get("allocation_phase") == "DISPATCHED"
    )
    return {
        "owner": owner,
        "quota": summary,
        "active_sessions_count": len(active),
        "active_reserved_cu": summary["reserved_cu"],
        "uncertain_exposure_cu": round(uncertain_cu, 6),
        "updated_at_ms": now_ms(),
        # Also mirror top-level MemberQuotaSummary fields so frontend normalizeQuota works directly!
        **summary,
    }
