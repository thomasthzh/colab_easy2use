from __future__ import annotations

import asyncio
import inspect
import math
from decimal import Decimal, ROUND_CEILING
from typing import Any

from fastapi import APIRouter, Query, Request, status

from ..auth.base import MICRO_CU_SCALE, Principal, QuotaProfile, cu_to_micro_cu, micro_cu_to_cu
from ..auth.middleware import make_error_response
from ..db.repositories import PreconditionRequiredError, RevisionConflictError, now_ms
from ..observability.redact import redact_sensitive
from ..services.budget import utc_midnight_ms, utc_month_start_ms, utc_week_start_ms
from .operations import serialize_stop_operation
from .quotas import build_personal_quota_summary
from .schemas import (
    AdminQuotaPatchRequest,
    AdminTerminateOwnerSessionsRequest,
)

router = APIRouter(prefix="/api/v1/admin", tags=["admin"])


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "") or ""


def _principal(request: Request) -> Principal | None:
    p = getattr(request.state, "principal", None)
    return p if isinstance(p, Principal) else None


def _require_admin(request: Request) -> tuple[Principal | None, Any | None]:
    state = request.app.state.app_state
    principal = _principal(request)
    if principal is None:
        if state.config.auth_mode == "none":
            return None, None
        return None, make_error_response(
            status_code=401,
            code="unauthenticated",
            message="Authentication required for admin endpoints",
            request_id=_request_id(request),
        )
    policy = getattr(state, "policy_engine", None)
    if policy is not None:
        if not policy.authorize(principal, "admin_fleet"):
            return None, make_error_response(
                status_code=403,
                code="forbidden",
                message="Administrator role required for admin endpoints",
                request_id=_request_id(request),
            )
        return principal, None
    if not principal.is_admin():
        return None, make_error_response(
            status_code=403,
            code="forbidden",
            message="Administrator role required for admin endpoints",
            request_id=_request_id(request),
        )
    return principal, None


def _parse_if_match_revision(request: Request) -> int | None:
    raw = request.headers.get("if-match") or request.headers.get("If-Match")
    if not raw:
        return None
    cleaned = raw.strip()
    if cleaned.startswith("W/"):
        cleaned = cleaned[2:].strip()
    cleaned = cleaned.strip('"').strip("'")
    if cleaned.startswith("rev-"):
        cleaned = cleaned[4:]
    try:
        val = int(cleaned)
        return val if val >= 0 else None
    except ValueError:
        return None


def _resolve_occ_revision(request: Request, body_revision: int | None) -> int | None:
    if body_revision is not None:
        return int(body_revision)
    return _parse_if_match_revision(request)


async def _resolve_display_names(state: Any, owners: list[str]) -> dict[str, str | None]:
    """Optional single batched display-name lookup on auth_backend (graceful fallback to None)."""
    unique = list(dict.fromkeys(str(o) for o in owners if o))
    if not unique:
        return {}
    backend = getattr(state, "auth_backend", None)
    resolver = getattr(backend, "resolve_display_names", None)
    if not callable(resolver):
        return {}
    try:
        res = resolver(unique)
        if inspect.isawaitable(res):
            res = await res
        if isinstance(res, dict):
            return {str(k): (str(v) if v is not None else None) for k, v in res.items()}
    except Exception:
        return {}
    return {}


def _compute_reserved_uc_from_sessions(
    sess_list: list[dict[str, Any]],
    *,
    default_session_cap_uc: int | None = None,
) -> tuple[int, int]:
    """Compute exact integer microCU reservation & stop_buffer_uc matching SessionRepository.sum_active_reserved_uc."""
    total_reserved_uc = 0
    total_buffer_uc = 0
    for row in sess_list:
        if row.get("external_unmanaged"):
            continue
        if str(row.get("allocation_phase") or "IDENTIFIED") == "VERIFIED_ABSENT":
            continue
        buf_uc = max(0, int(row.get("stop_buffer_uc") or 0))
        used_uc = max(0, cu_to_micro_cu(float(row.get("cu_used") or 0.0)))
        rate_dec = Decimal(str(row.get("rate_per_hour") or 0.0))
        one_hour_uc = int(
            (rate_dec * Decimal(MICRO_CU_SCALE)).to_integral_value(rounding=ROUND_CEILING)
        )
        if row.get("cu_cap") is not None:
            cap_uc = max(0, cu_to_micro_cu(float(row["cu_cap"])))
            rem_uc = max(0, cap_uc + buf_uc - used_uc)
        else:
            rem_uc = max(0, one_hour_uc) + buf_uc
        if str(row.get("status") or "") == "CLEANUP_PENDING":
            rem_uc = max(buf_uc, rem_uc)
        total_reserved_uc += rem_uc
        total_buffer_uc += buf_uc
    return total_reserved_uc, total_buffer_uc


@router.get("/overview")
async def get_admin_overview(request: Request) -> Any:
    """Admin-only shared-capacity summary exposing owner_floor_cu & emergency lock state."""
    fleet = await get_admin_fleet(request, limit=1, offset=0)
    if not isinstance(fleet, dict):
        return fleet
    sp = fleet.get("shared_protection") or {}
    return {
        "owner_floor_cu": fleet.get("owner_floor_cu"),
        "effective_balance_cu": fleet.get("account_balance_cu"),
        "shared_headroom_cu": sp.get("shared_spendable_headroom_cu"),
        "shared_protection": sp,
        "emergency_stop_locked": bool(sp.get("emergency_stop_locked", False)),
        "drain_verified": bool(sp.get("drain_verified", True)),
        "lock_revision": int(sp.get("lock_revision", 0)),
        "deployment_role": fleet.get("deployment_role"),
        "accept_paid_starts": bool(fleet.get("accept_paid_starts", False)),
        "generated_at_ms": fleet.get("generated_at_ms"),
    }


@router.get("/fleet")
async def get_admin_fleet(
    request: Request,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> Any:
    """Admin fleet view across all active/cleanup-pending GPU sessions."""
    _principal_val, err = _require_admin(request)
    if err is not None:
        return err

    state = request.app.state.app_state
    scope = state.config.provider_scope
    active = await state.repos.sessions.list_active(
        provider_scope=scope,
        include_external=True,
    )
    items: list[dict[str, Any]] = []
    total_burn = 0.0
    cleanup_pending = 0
    uncertain_cu = 0.0

    ts_now = now_ms()
    recent_cutoff = ts_now - 5 * 60 * 1000
    recent_rows = await state.repos.sessions.list_recent(limit=50, provider_scope=scope)

    all_owners_in_fleet = [str(s.get("owner") or "local") for s in active] + [
        str(s.get("owner") or "local") for s in recent_rows
    ]
    display_names = await _resolve_display_names(state, all_owners_in_fleet)

    for sess in active:
        st = str(sess.get("status") or "RUNNING")
        if st == "CLEANUP_PENDING":
            cleanup_pending += 1
        if st in ("STARTING", "RUNNING", "STOPPING", "CLEANUP_PENDING"):
            total_burn += float(sess.get("rate_per_hour") or 0.0)
        if st == "CLEANUP_PENDING" or sess.get("allocation_phase") == "DISPATCHED":
            uncertain_cu += float(sess.get("cu_cap") or sess.get("rate_per_hour") or 0.0)

        sess_owner = str(sess.get("owner") or "local")
        items.append(
            {
                "session_id": str(sess["id"]),
                "provider_id": sess.get("provider_id"),
                "owner": sess_owner,
                "owner_display_name": display_names.get(sess_owner),
                "name": str(sess.get("name") or "main"),
                "accelerator": str(sess.get("accelerator") or "L4").upper(),
                "status": st,
                "allocation_phase": str(sess.get("allocation_phase") or "IDENTIFIED"),
                "external_unmanaged": bool(sess.get("external_unmanaged", False)),
                "rate_per_hour": float(sess.get("rate_per_hour") or 0.0),
                "cu_used": float(sess.get("cu_used") or 0.0),
                "cu_cap": sess.get("cu_cap"),
                "stop_buffer_cu": round(micro_cu_to_cu(int(sess.get("stop_buffer_uc") or 0)), 6),
                "gpu_util": sess.get("gpu_util"),
                "vram_used_mb": sess.get("vram_used_mb"),
                "vram_total_mb": sess.get("vram_total_mb"),
                "idle_seconds": None,
                "veto_reason": None,
                "active_recipes": list(sess.get("active_recipes") or []),
                "access_epoch": int(sess.get("access_epoch") or 1),
                "created_at": sess.get("created_at"),
                "started_at": sess.get("started_at"),
                "started_at_ms": sess.get("started_at"),
                "stop_requested_at_ms": sess.get("stop_requested_at_ms"),
                "release_verified_at_ms": sess.get("release_verified_at_ms"),
            }
        )

    reserved_uc, _ = await state.repos.sessions.sum_active_reserved_uc(provider_scope=scope)
    usage_cache = getattr(state, "usage_cache", None)
    usage_info = (
        usage_cache.last_usage
        if usage_cache is not None and usage_cache.last_usage is not None
        else getattr(state, "_usage_cache", None)
    )
    balance_cu = float(usage_info.balance) if usage_info is not None else None
    balance_sampled_at_ms = int(getattr(usage_info, "updated_at", 0) or 0) if usage_info is not None else 0
    role = getattr(state.config, "deployment_role", "active")
    stop_all = bool(getattr(state.sessions, "_stop_all_in_progress", False))
    owner_floor_cfg = getattr(state.config, "owner_floor_cu", None)
    owner_floor_val = round(float(owner_floor_cfg), 4) if owner_floor_cfg is not None else None
    lock_state = (
        await state.sessions.get_emergency_lock_state()
        if callable(getattr(state.sessions, "get_emergency_lock_state", None))
        else {"emergency_stop_locked": False, "drain_verified": True, "lock_revision": 0}
    )
    emergency_locked = bool(lock_state.get("emergency_stop_locked", False))
    watchdog = getattr(state, "watchdog", None)
    if watchdog is not None and hasattr(watchdog, "get_protection_status"):
        accept_paid = bool(
            watchdog.get_protection_status(
                deployment_role=role,
                stop_all_in_progress=stop_all,
                emergency_stop_locked=emergency_locked,
            ).get("accept_paid_starts", False)
        )
    else:
        accept_paid = (not stop_all) and (not emergency_locked) and (role == "active")

    recent_stopped: list[dict[str, Any]] = []
    for sess in recent_rows:
        st = str(sess.get("status") or "")
        stopped_at = int(sess.get("stopped_at") or sess.get("release_verified_at_ms") or 0)
        if st in ("STOPPED", "ERROR") and stopped_at >= recent_cutoff:
            sess_owner = str(sess.get("owner") or "local")
            recent_stopped.append(
                {
                    "session_id": str(sess["id"]),
                    "provider_id": sess.get("provider_id"),
                    "owner": sess_owner,
                    "owner_display_name": display_names.get(sess_owner),
                    "name": str(sess.get("name") or "main"),
                    "accelerator": str(sess.get("accelerator") or "L4").upper(),
                    "status": st,
                    "allocation_phase": str(sess.get("allocation_phase") or "VERIFIED_ABSENT"),
                    "external_unmanaged": bool(sess.get("external_unmanaged", False)),
                    "rate_per_hour": float(sess.get("rate_per_hour") or 0.0),
                    "cu_used": float(sess.get("cu_used") or 0.0),
                    "cu_cap": sess.get("cu_cap"),
                    "stop_buffer_cu": round(micro_cu_to_cu(int(sess.get("stop_buffer_uc") or 0)), 6),
                    "stop_reason": sess.get("stop_reason"),
                    "created_at": sess.get("created_at"),
                    "started_at": sess.get("started_at"),
                    "stopped_at": sess.get("stopped_at"),
                    "stop_requested_at_ms": sess.get("stop_requested_at_ms"),
                    "release_verified_at_ms": sess.get("release_verified_at_ms"),
                }
            )

    total_active = len(items)
    paged_items = items[offset : offset + limit]

    # CRIT-P1-02: Compute effective balance & shared headroom using exact integer microCU
    # intervening-spend deduction since the balance sample timestamp (matching services/budget.py).
    effective_balance_cu: float | None = None
    shared_headroom_cu: float | None = None
    if balance_cu is not None:
        from colab_easy2use.services.budget import cu_to_micro_cu

        intervening_uc = 0
        if balance_sampled_at_ms > 0 and hasattr(state.repos.sessions, "sum_ledger_consumed_uc"):
            try:
                intervening_uc = int(
                    await state.repos.sessions.sum_ledger_consumed_uc(
                        since_ms=balance_sampled_at_ms,
                        provider_scope=scope,
                        include_external=True,
                    )
                )
            except TypeError:
                intervening_uc = int(
                    await state.repos.sessions.sum_ledger_consumed_uc(
                        since_ms=balance_sampled_at_ms,
                        provider_scope=scope,
                    )
                )
        raw_bal_uc = cu_to_micro_cu(balance_cu)
        eff_bal_uc = max(0, raw_bal_uc - max(0, intervening_uc))
        effective_balance_cu = round(micro_cu_to_cu(eff_bal_uc), 4)
        floor_uc = cu_to_micro_cu(owner_floor_val) if owner_floor_val is not None else 0
        headroom_uc = max(0, eff_bal_uc - max(0, int(reserved_uc)) - max(0, floor_uc))
        shared_headroom_cu = round(micro_cu_to_cu(headroom_uc), 4)

    return {
        "items": paged_items,
        "active_sessions": paged_items,
        "total": total_active,
        "limit": limit,
        "offset": offset,
        "active_count": total_active,
        "total_active_count": total_active,
        "recent_stopped": recent_stopped,
        "recent_stopped_count": len(recent_stopped),
        "cleanup_pending_count": cleanup_pending,
        "total_burn_rate_per_hour": round(total_burn, 4),
        "total_reserved_cu": round(micro_cu_to_cu(reserved_uc), 6),
        "uncertain_exposure_cu": round(uncertain_cu, 6),
        "account_balance_cu": effective_balance_cu if effective_balance_cu is not None else balance_cu,
        "raw_account_balance_cu": balance_cu,
        "owner_floor_cu": owner_floor_val,
        "shared_protection": {
            "owner_floor_cu": owner_floor_val,
            "owner_floor_enabled": owner_floor_val is not None and owner_floor_val > 0.0,
            "shared_spendable_headroom_cu": shared_headroom_cu,
            "emergency_stop_locked": emergency_locked,
            "drain_verified": bool(lock_state.get("drain_verified", True)),
            "lock_revision": int(lock_state.get("lock_revision", 0)),
        },
        "max_concurrent_sessions": int(getattr(state.config, "max_concurrent_sessions", 1)),
        "deployment_role": role,
        "accept_paid_starts": accept_paid,
        "generated_at_ms": ts_now,
    }


@router.get("/quotas")
async def list_admin_quotas(
    request: Request,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> Any:
    """List all persisted member quota policies with batched O(1)-query windowed usage summaries."""
    _principal_val, err = _require_admin(request)
    if err is not None:
        return err

    state = request.app.state.app_state
    scope = state.config.provider_scope
    all_rows = await state.repos.user_quotas.list_all(limit=10000)
    total = len(all_rows)
    paged_rows = all_rows[offset : offset + limit]

    ts = now_ms()
    day_start = utc_midnight_ms(ts)
    week_start = utc_week_start_ms(ts)
    month_start = utc_month_start_ms(ts)

    # Batch-compute windowed usage maps & active sessions in O(1) SQL queries (zero N+1)
    total_uc_map = {
        r["owner"]: int(r["consumed_uc"])
        for r in await state.repos.sessions.list_owner_ledger_summary(
            provider_scope=scope, since_ms=None, include_external=False
        )
    }
    day_uc_map = {
        r["owner"]: int(r["consumed_uc"])
        for r in await state.repos.sessions.list_owner_ledger_summary(
            provider_scope=scope, since_ms=day_start, include_external=False
        )
    }
    week_uc_map = {
        r["owner"]: int(r["consumed_uc"])
        for r in await state.repos.sessions.list_owner_ledger_summary(
            provider_scope=scope, since_ms=week_start, include_external=False
        )
    }
    month_uc_map = {
        r["owner"]: int(r["consumed_uc"])
        for r in await state.repos.sessions.list_owner_ledger_summary(
            provider_scope=scope, since_ms=month_start, include_external=False
        )
    }
    all_active = await state.repos.sessions.list_active(
        provider_scope=scope, include_external=False
    )
    active_by_owner: dict[str, list[dict[str, Any]]] = {}
    for s in all_active:
        b_owner = str(s.get("billing_owner") or s.get("owner") or "local")
        active_by_owner.setdefault(b_owner, []).append(s)

    fleet_reserved_uc, _ = _compute_reserved_uc_from_sessions(all_active)
    usage_cache = getattr(state, "usage_cache", None)
    usage_info = (
        usage_cache.last_usage
        if usage_cache is not None
        else getattr(state, "_usage_cache", None)
    )
    admin_balance = float(usage_info.balance) if usage_info is not None else None

    paged_owners = [str(rec["owner"]) for rec in paged_rows]
    display_names = await _resolve_display_names(state, paged_owners)

    def _opt_cu(val_uc: int | None) -> float | None:
        return round(micro_cu_to_cu(val_uc), 6) if val_uc is not None else None

    items: list[dict[str, Any]] = []
    for rec in paged_rows:
        owner = str(rec["owner"])
        profile = state.repos.user_quotas.dict_to_profile(rec)
        revision = int(rec.get("revision") or 0)
        daily_used_uc = day_uc_map.get(owner, 0)
        weekly_used_uc = week_uc_map.get(owner, 0)
        monthly_used_uc = month_uc_map.get(owner, 0)
        total_used_uc = total_uc_map.get(owner, 0)
        reserved_uc, stop_buf_uc = _compute_reserved_uc_from_sessions(
            active_by_owner.get(owner, []),
            default_session_cap_uc=profile.session_cu_cap_uc,
        )

        window_headrooms: list[tuple[str, int]] = []
        if profile.daily_cu_cap_uc is not None:
            window_headrooms.append(
                ("daily", max(0, int(profile.daily_cu_cap_uc) - daily_used_uc - reserved_uc))
            )
        if profile.period_cu_cap_uc is not None:
            window_headrooms.append(
                ("period", max(0, int(profile.period_cu_cap_uc) - total_used_uc - reserved_uc))
            )
        owner_is_admin = state.config.auth_mode == "none" and owner == "local"
        if owner_is_admin and admin_balance is not None and math.isfinite(admin_balance):
            bal_uc = max(0, cu_to_micro_cu(admin_balance) - fleet_reserved_uc)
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
        items.append(
            {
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
                "source_revision": int(rec.get("source_revision") or 1),
                "revision": revision,
                "owner": owner,
                "display_name": display_names.get(owner),
                "policy_source": str(rec.get("policy_source") or "core"),
                "updated_by": str(rec.get("updated_by") or "system"),
                "updated_at_ms": int(rec.get("updated_at_ms") or 0),
            }
        )
    return {
        "items": items,
        "members": items,
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.patch("/quotas/{owner}")
@router.put("/quotas/{owner}")
async def patch_admin_quota(
    owner: str,
    payload: AdminQuotaPatchRequest,
    request: Request,
) -> Any:
    """OCC-guarded dynamic member quota update (missing expected_revision -> 428, stale -> 409)."""
    principal, err = _require_admin(request)
    if err is not None:
        return err

    state = request.app.state.app_state
    req_id = _request_id(request)
    actor = principal.id if principal is not None else "local"
    expected_rev = _resolve_occ_revision(request, payload.resolved_expected_revision())
    if expected_rev is None:
        return make_error_response(
            status_code=428,
            code="precondition_required",
            message="Quota update requires expected_revision (body or If-Match header)",
            request_id=req_id,
            details={"resource": "user_quota", "owner": owner},
        )

    existing = await state.repos.user_quotas.get(owner)
    base_profile = (
        state.repos.user_quotas.dict_to_profile(existing)
        if existing is not None
        else QuotaProfile(compute_enabled=False, plan_name="learner")
    )

    fields_set = payload.model_fields_set
    new_compute_enabled = (
        bool(payload.compute_enabled)
        if "compute_enabled" in fields_set and payload.compute_enabled is not None
        else base_profile.compute_enabled
    )
    # Anti-implicit-unfreeze guard: re-enabling a frozen/plugin-managed policy requires unfreeze=True
    if not base_profile.compute_enabled and new_compute_enabled and existing is not None:
        if not payload.unfreeze and (
            int(existing.get("access_epoch") or 1) > 1
            or str(existing.get("policy_source") or "core") == "plugin"
        ):
            return make_error_response(
                status_code=409,
                code="implicit_unfreeze_rejected",
                message="Re-enabling a frozen member quota requires explicit unfreeze=true",
                request_id=req_id,
                details={"owner": owner, "access_epoch": existing.get("access_epoch")},
            )

    def _cap_uc(field: str, current_uc: int | None) -> int | None:
        if field not in fields_set:
            return current_uc
        val = getattr(payload, field)
        return None if val is None else cu_to_micro_cu(val)

    period_uc = base_profile.period_cu_cap_uc
    if "period_cu_cap" in fields_set:
        period_uc = None if payload.period_cu_cap is None else cu_to_micro_cu(payload.period_cu_cap)
    elif "total_cu_cap" in fields_set:
        period_uc = None if payload.total_cu_cap is None else cu_to_micro_cu(payload.total_cu_cap)

    next_profile = QuotaProfile(
        compute_enabled=new_compute_enabled,
        plan_name=payload.plan_name if ("plan_name" in fields_set and payload.plan_name) else base_profile.plan_name,
        daily_cu_cap_uc=_cap_uc("daily_cu_cap", base_profile.daily_cu_cap_uc),
        period_cu_cap_uc=period_uc,
        session_cu_cap_uc=_cap_uc("session_cu_cap", base_profile.session_cu_cap_uc),
        allowed_accelerators=(
            tuple(payload.allowed_accelerators)
            if "allowed_accelerators" in fields_set and payload.allowed_accelerators is not None
            else base_profile.allowed_accelerators
        ),
        max_concurrent_sessions=(
            int(payload.max_concurrent_sessions)
            if "max_concurrent_sessions" in fields_set and payload.max_concurrent_sessions is not None
            else base_profile.max_concurrent_sessions
        ),
        max_idle_minutes=(
            payload.max_idle_minutes
            if "max_idle_minutes" in fields_set
            else base_profile.max_idle_minutes
        ),
        max_runtime_minutes=(
            payload.max_runtime_minutes
            if "max_runtime_minutes" in fields_set
            else base_profile.max_runtime_minutes
        ),
        expires_at_ms=(
            payload.expires_at_ms
            if "expires_at_ms" in fields_set
            else base_profile.expires_at_ms
        ),
        access_epoch=(
            base_profile.access_epoch + 1
            if (
                (base_profile.compute_enabled and not new_compute_enabled)
                or bool(payload.unfreeze)
            )
            else base_profile.access_epoch
        ),
        source_revision=base_profile.source_revision + 1,
    )

    try:
        saved = await state.repos.user_quotas.upsert_with_occ(
            owner,
            next_profile,
            expected_revision=expected_rev,
            require_revision=True,
            unfreeze=bool(payload.unfreeze),
            actor=actor,
            policy_source="core",
            reason=payload.reason,
        )
    except PreconditionRequiredError as exc:
        return make_error_response(
            status_code=428,
            code="precondition_required",
            message=str(exc),
            request_id=req_id,
            details={"resource": "user_quota", "owner": owner},
        )
    except RevisionConflictError as exc:
        return make_error_response(
            status_code=409,
            code="revision_conflict",
            message=str(exc),
            request_id=req_id,
            details={
                "expected": exc.expected,
                "actual": exc.actual,
                "current": exc.current,
            },
        )

    operation_id: str | None = None
    if not new_compute_enabled and payload.terminate_on_disable:
        term = await state.sessions.terminate_sessions_for_owner(
            owner,
            reason=payload.reason or "quota_disabled",
            actor=actor,
            cancel_queued_jobs=True,
        )
        operation_id = term.get("operation_id")

    summary = await build_personal_quota_summary(state, owner)
    await state.events.publish(
        level="info",
        event_type="quota.updated",
        entity_id=owner,
        owner=owner,
        message=f"Admin updated quota for '{owner}' (compute_enabled={new_compute_enabled})",
        payload={"owner": owner, "revision": saved.get("revision"), "actor": actor},
    )
    return {
        "ok": True,
        "owner": owner,
        "quota": summary,
        "operation_id": operation_id,
        **summary,
    }


@router.get("/ledger")
async def get_admin_ledger(
    request: Request,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> Any:
    """Cross-member consumption ledger summary backed by read-only VIEW `member_usage_ledger`."""
    _principal_val, err = _require_admin(request)
    if err is not None:
        return err

    state = request.app.state.app_state
    scope = state.config.provider_scope
    ts = now_ms()
    day_start = utc_midnight_ms(ts)
    week_start = utc_week_start_ms(ts)
    month_start = utc_month_start_ms(ts)

    total_rows = await state.repos.sessions.list_owner_ledger_summary(
        provider_scope=scope, since_ms=None, include_external=False
    )
    day_map = {
        r["owner"]: r["consumed_cu"]
        for r in await state.repos.sessions.list_owner_ledger_summary(
            provider_scope=scope, since_ms=day_start, include_external=False
        )
    }
    week_map = {
        r["owner"]: r["consumed_cu"]
        for r in await state.repos.sessions.list_owner_ledger_summary(
            provider_scope=scope, since_ms=week_start, include_external=False
        )
    }
    month_map = {
        r["owner"]: r["consumed_cu"]
        for r in await state.repos.sessions.list_owner_ledger_summary(
            provider_scope=scope, since_ms=month_start, include_external=False
        )
    }
    ext_rows = await state.repos.sessions.list_owner_ledger_summary(
        provider_scope=scope, since_ms=None, include_external=True
    )
    total_with_ext_uc = sum(int(r["consumed_uc"]) for r in ext_rows)
    total_managed_uc = sum(int(r["consumed_uc"]) for r in total_rows)
    external_uc = max(0, total_with_ext_uc - total_managed_uc)

    quotas_by_owner = {
        str(q["owner"]): q for q in await state.repos.user_quotas.list_all(limit=10000)
    }
    all_owners = sorted(set(quotas_by_owner.keys()) | {r["owner"] for r in total_rows})
    total_owners = len(all_owners)
    paged_owners = all_owners[offset : offset + limit]
    total_by_owner = {r["owner"]: r for r in total_rows}

    # Single query for all active managed sessions grouped by owner (eliminates 2*N queries)
    all_active = await state.repos.sessions.list_active(
        provider_scope=scope, include_external=False
    )
    active_by_owner: dict[str, list[dict[str, Any]]] = {}
    active_by_billing_owner: dict[str, list[dict[str, Any]]] = {}
    for s in all_active:
        own_k = str(s.get("owner") or "local")
        bill_k = str(s.get("billing_owner") or own_k)
        active_by_owner.setdefault(own_k, []).append(s)
        active_by_billing_owner.setdefault(bill_k, []).append(s)

    display_names = await _resolve_display_names(state, paged_owners)

    members: list[dict[str, Any]] = []
    for owner in paged_owners:
        q = quotas_by_owner.get(owner)
        row = total_by_owner.get(owner, {})
        active_own = active_by_owner.get(owner, [])
        reserved_uc, _ = _compute_reserved_uc_from_sessions(
            active_by_billing_owner.get(owner, []),
            default_session_cap_uc=(
                int(q["session_cu_cap_uc"])
                if q and q.get("session_cu_cap_uc") is not None
                else None
            ),
        )
        members.append(
            {
                "owner": owner,
                "display_name": display_names.get(owner),
                "plan_name": str(q["plan_name"]) if q else "learner",
                "compute_enabled": bool(q["compute_enabled"]) if q else (owner == "local"),
                "daily_used_cu": round(float(day_map.get(owner, 0.0)), 6),
                "weekly_used_cu": round(float(week_map.get(owner, 0.0)), 6),
                "monthly_used_cu": round(float(month_map.get(owner, 0.0)), 6),
                "period_used_cu": round(float(row.get("consumed_cu", 0.0)), 6),
                "total_used_cu": round(float(row.get("consumed_cu", 0.0)), 6),
                "reserved_cu": round(micro_cu_to_cu(reserved_uc), 6),
                "active_sessions_count": len(active_own),
                "sessions_count": int(row.get("session_count", 0)),
                "daily_cap_cu": (
                    round(micro_cu_to_cu(int(q["daily_cu_cap_uc"])), 6)
                    if q and q.get("daily_cu_cap_uc") is not None
                    else None
                ),
                "period_cap_cu": (
                    round(micro_cu_to_cu(int(q["period_cu_cap_uc"])), 6)
                    if q and q.get("period_cu_cap_uc") is not None
                    else None
                ),
                "session_cap_cu": (
                    round(micro_cu_to_cu(int(q["session_cu_cap_uc"])), 6)
                    if q and q.get("session_cu_cap_uc") is not None
                    else None
                ),
                "allowed_accelerators": list(q.get("allowed_accelerators") or []) if q else [],
                "access_epoch": int(q["access_epoch"]) if q else 1,
                "source_revision": int(q["source_revision"]) if q else 1,
                "revision": int(q["revision"]) if q else 1,
                "expires_at_ms": q.get("expires_at_ms") if q else None,
            }
        )

    return {
        "provider_scope": scope,
        "total_consumed_cu": round(micro_cu_to_cu(total_managed_uc), 6),
        "total_consumed_uc": total_managed_uc,
        "non_admin_daily_cu": round(sum(float(v) for k, v in day_map.items() if k != "local"), 6),
        "non_admin_weekly_cu": round(sum(float(v) for k, v in week_map.items() if k != "local"), 6),
        "non_admin_monthly_cu": round(sum(float(v) for k, v in month_map.items() if k != "local"), 6),
        "non_admin_total_cu": round(
            sum(float(r["consumed_cu"]) for r in total_rows if r["owner"] != "local"), 6
        ),
        "external_unmanaged_cu": round(micro_cu_to_cu(external_uc), 6),
        "items": members,
        "members": members,
        "total": total_owners,
        "limit": limit,
        "offset": offset,
        "generated_at_ms": ts,
    }


async def _execute_terminate_owner(
    owner: str,
    payload: AdminTerminateOwnerSessionsRequest,
    request: Request,
    *,
    wait: bool = False,
) -> Any:
    principal, err = _require_admin(request)
    if err is not None:
        return err

    state = request.app.state.app_state
    req_id = _request_id(request)
    actor = principal.id if principal is not None else "local"

    expected_rev = _resolve_occ_revision(request, payload.resolved_expected_revision())
    existing_quota = await state.repos.user_quotas.get(owner)
    if expected_rev is not None and existing_quota is not None:
        actual_rev = int(existing_quota.get("revision") or 0)
        if expected_rev != actual_rev:
            return make_error_response(
                status_code=409,
                code="revision_conflict",
                message=f"Quota revision mismatch for '{owner}' (expected {expected_rev}, actual {actual_rev})",
                request_id=req_id,
                details={"expected": expected_rev, "actual": actual_rev, "current": existing_quota},
            )

    new_access_epoch = int(existing_quota["access_epoch"]) if existing_quota else 1
    new_source_revision = int(existing_quota["source_revision"]) if existing_quota else 1

    # Capture & block queued/waiting jobs BEFORE freeze_owner_policy so exact blocked_job_ids are returned!
    blocked_job_ids: list[str] = []
    if payload.cancel_queued_jobs:
        blocked_job_ids = await state.repos.batch_jobs.block_owner_queued_jobs_with_ids(
            owner,
            reason=payload.reason,
            provider_scope=state.config.provider_scope,
        )

    # Core-First Freeze: atomically freeze compute_enabled=0 + bump access_epoch + block queued jobs
    if payload.freeze_compute:
        frozen = await state.repos.user_quotas.freeze_owner_policy(
            owner,
            actor=actor,
            reason=payload.reason,
            terminate_compute=False,
            provider_scope=state.config.provider_scope,
        )
        new_access_epoch = int(frozen.get("access_epoch") or new_access_epoch)
        new_source_revision = int(frozen.get("source_revision") or new_source_revision)

    effective_close_connections = (
        bool(payload.close_connections)
        if "close_connections" in payload.model_fields_set
        else (not bool(payload.pause_compute_only))
    )

    # Immediately close owner's live WS/SSE connections (<= 1s) when close_connections is enabled
    if effective_close_connections and getattr(state, "connections", None) is not None:
        await state.connections.close_for_owner(owner, code=4403, reason=payload.reason)

    active = await state.repos.sessions.list_active(
        provider_scope=state.config.provider_scope,
        owner=owner,
        include_external=False,
    )
    targeted_ids = [str(s["id"]) for s in active]

    # Synchronously transition targeted sessions -> STOPPING, running jobs -> CANCELLING,
    # and any late-arriving queued/waiting jobs -> BLOCKED_QUOTA BEFORE returning HTTP 202 (BE-P0-11).
    decided_ts = now_ms()
    async with state.db.transaction(immediate=True) as conn:
        for sess in active:
            sid = str(sess["id"])
            if sess.get("provider_id") and sess.get("status") in ("STARTING", "RUNNING"):
                await state.repos.sessions.update(
                    sid,
                    {
                        "status": "STOPPING",
                        "stop_reason": payload.reason,
                        "stop_decided_at_ms": sess.get("stop_decided_at_ms") or decided_ts,
                    },
                    conn=conn,
                )
            await state.repos.batch_jobs.mark_session_jobs_cancelling(
                sid,
                reason=payload.reason,
                provider_scope=state.config.provider_scope,
                conn=conn,
            )
        if payload.cancel_queued_jobs:
            extra_blocked = await state.repos.batch_jobs.block_owner_queued_jobs_with_ids(
                owner,
                reason=payload.reason,
                provider_scope=state.config.provider_scope,
                conn=conn,
            )
            if extra_blocked:
                blocked_job_ids = list(dict.fromkeys([*blocked_job_ids, *extra_blocked]))

    if wait:
        res = await state.sessions.terminate_sessions_for_owner(
            owner,
            reason=payload.reason,
            actor=actor,
            cancel_queued_jobs=payload.cancel_queued_jobs,
            close_connections=effective_close_connections,
            pre_blocked_job_ids=blocked_job_ids,
        )
        all_blocked = list(dict.fromkeys([*blocked_job_ids, *(res.get("blocked_job_ids") or [])]))
        return {
            "ok": bool(res.get("ok")),
            "owner": owner,
            "operation_id": res["operation_id"],
            "op_type": "revoke_owner",
            "status": res["status"],
            "compute_frozen": payload.freeze_compute,
            "access_revoked": True,
            "new_access_epoch": new_access_epoch,
            "new_source_revision": new_source_revision,
            "targeted_session_ids": targeted_ids,
            "blocked_job_ids": all_blocked,
            "all_confirmed_stopped": bool(res.get("all_confirmed_stopped", False)),
            "billing_may_continue": bool(res.get("billing_may_continue", True)),
            "cleanup_pending": bool(res.get("cleanup_pending", False)),
            "request_id": req_id,
        }

    # Canonical async 202 response <= 250ms: single PENDING operation updated in-place by background task (no duplicate rows)
    op = await state.repos.operations.create(
        owner=owner,
        op_type="revoke_owner",
        status="PENDING" if targeted_ids else "VERIFIED_STOPPED",
        access_revoked=True,
        all_confirmed_stopped=(len(targeted_ids) == 0),
        billing_may_continue=(len(targeted_ids) > 0),
        result={
            "actor": actor,
            "reason": payload.reason,
            "targeted_session_ids": targeted_ids,
            "blocked_job_ids": blocked_job_ids,
        },
        provider_scope=state.config.provider_scope,
    )
    op_id = op["operation_id"]

    # Record per-session operation_targets rows inside BEGIN IMMEDIATE (BE-09 / BE-11)
    if targeted_ids:
        async with state.db.transaction(immediate=True) as conn:
            ts_target = now_ms()
            for sid in targeted_ids:
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO operation_targets (operation_id, session_id, status, updated_at_ms)
                    VALUES (?, ?, 'PENDING', ?)
                    """,
                    (op_id, sid, ts_target),
                )

        async def _bg_terminate() -> None:
            try:
                await state.sessions.terminate_sessions_for_owner(
                    owner,
                    reason=payload.reason,
                    actor=actor,
                    cancel_queued_jobs=payload.cancel_queued_jobs,
                    close_connections=effective_close_connections,
                    operation_id=op_id,
                    pre_blocked_job_ids=blocked_job_ids,
                )
            except Exception as exc:
                safe_err = redact_sensitive(str(exc))[:240]
                await state.repos.operations.update(
                    op_id,
                    {
                        "status": "FAILED",
                        "access_revoked": True,
                        "all_confirmed_stopped": False,
                        "billing_may_continue": True,
                        "error_code": type(exc).__name__,
                        "result": {"error": safe_err},
                    },
                    provider_scope=state.config.provider_scope,
                )

        task = asyncio.create_task(_bg_terminate(), name=f"admin-revoke-{owner}-{op_id}")
        bg_set = getattr(state.sessions, "_async_ops_tasks", None)
        if isinstance(bg_set, set):
            bg_set.add(task)
            task.add_done_callback(bg_set.discard)

    dto = serialize_stop_operation(
        op,
        op_type_override="revoke_owner",
        cleanup_pending_count=(0 if not targeted_ids else None),
        request_id=req_id,
    )
    return {
        **dto,
        "owner": owner,
        "compute_frozen": payload.freeze_compute,
        "access_revoked": True,
        "new_access_epoch": new_access_epoch,
        "new_source_revision": new_source_revision,
        "targeted_session_ids": targeted_ids,
        "blocked_job_ids": blocked_job_ids,
    }


@router.post("/owners/{owner}/terminate", status_code=status.HTTP_202_ACCEPTED)
async def terminate_owner_sessions(
    owner: str,
    payload: AdminTerminateOwnerSessionsRequest,
    request: Request,
    wait: bool = Query(default=False),
) -> Any:
    return await _execute_terminate_owner(owner, payload, request, wait=wait)


@router.post("/sessions/terminate-owner", status_code=status.HTTP_202_ACCEPTED)
async def terminate_owner_sessions_by_query(
    payload: AdminTerminateOwnerSessionsRequest,
    request: Request,
    owner: str = Query(..., min_length=1, max_length=128),
    wait: bool = Query(default=False),
) -> Any:
    return await _execute_terminate_owner(owner, payload, request, wait=wait)
