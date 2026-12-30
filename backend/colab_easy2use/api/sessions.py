from __future__ import annotations

import asyncio
import inspect
import time
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from fastapi import APIRouter, Query, Request, status
from fastapi.responses import JSONResponse

from ..auth.base import MICRO_CU_SCALE, AuthForbiddenError, Principal, cu_to_micro_cu, micro_cu_to_cu
from ..auth.middleware import make_error_response
from ..config import GPU_BY_ID
from ..observability.redact import redact_sensitive
from ..providers.base import ConfigError, NotFoundError, ProviderError
from ..services.allocation_policy import compute_launch_quote
from .operations import serialize_stop_operation
from .quotas import build_personal_quota_summary
from .schemas import (
    EmergencyLockClearRequest,
    ExecPresetRequest,
    GpuStartRequest,
    GpuStopAllRequest,
    GpuStopRequest,
    LaunchQuote,
    LaunchQuoteRequest,
    ReconcileAbsentRequest,
    TunnelRestartRequest,
)

router = APIRouter(prefix="/api/v1", tags=["sessions"])

_ASYNC_FAST_SETTLE_S: float = 0.12  # Strictly <= 250ms SLA for canonical HTTP 202 stop


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "") or ""


def _principal(request: Request) -> Principal | None:
    p = getattr(request.state, "principal", None)
    return p if isinstance(p, Principal) else None


def _is_admin(principal: Principal | None, state: Any | None = None) -> bool:
    if principal is None:
        return getattr(getattr(state, "config", None), "auth_mode", None) == "none"
    return principal.is_admin()


def _can_access(principal: Principal | None, owner: str | None, state: Any | None = None) -> bool:
    if _is_admin(principal, state):
        return True
    if principal is None:
        return False
    return (owner or "") == principal.id


def _owner(request: Request) -> str:
    principal = _principal(request)
    return principal.id if principal is not None else "local"


def _expected_owner_arg(principal: Principal | None, state: Any | None = None) -> str | None:
    if _is_admin(principal, state):
        return None
    if principal is None:
        return ""
    return principal.id


async def _resolve_authorized_session(
    state: Any,
    principal: Principal | None,
    *,
    session_id: str | None = None,
    session_name: str | None = None,
    explicit_name: bool = False,
    require_running: bool = False,
) -> tuple[dict[str, Any] | None, bool]:
    """Resolve one target session strictly without falling back across explicit targets."""
    if session_id:
        sess = await state.repos.sessions.get(session_id)
        if sess is None:
            return None, False
        if not _can_access(principal, sess.get("owner"), state):
            return None, True
        if require_running and sess.get("status") != "RUNNING":
            return None, False
        return sess, False

    owner_arg = _expected_owner_arg(principal, state)
    if session_name:
        sess = await state.repos.sessions.get_active_by_name(session_name, owner=owner_arg)
        if sess is None and owner_arg is not None:
            # Check if another user owns an active session of that name so non-admin gets 403/404 cleanly
            any_sess = await state.repos.sessions.get_active_by_name(session_name)
            if any_sess is not None and not _can_access(principal, any_sess.get("owner"), state):
                return None, True
        if sess is not None:
            if not _can_access(principal, sess.get("owner"), state):
                return None, True
            if not require_running or sess.get("status") == "RUNNING":
                return sess, False
            if explicit_name:
                return None, False
        elif explicit_name:
            return None, False

    candidates = (
        await state.repos.sessions.list_running()
        if require_running
        else await state.repos.sessions.list_active()
    )
    if _is_admin(principal, state):
        return (candidates[0] if candidates else None), False

    if principal is None:
        return None, True
    owned = [s for s in candidates if s.get("owner") == principal.id]
    if owned:
        return owned[0], False
    if candidates:
        return None, True
    return None, False


@router.post("/gpu/quote")
async def quote_gpu_launch(payload: LaunchQuoteRequest, request: Request) -> Any:
    """Strictly 0-CU pre-launch consumption receipt & Mode A/B admissibility preview."""
    state = request.app.state.app_state
    principal = _principal(request)
    owner = _owner(request)
    is_admin = _is_admin(principal, state)
    req_id = _request_id(request)
    if principal is None and not is_admin:
        return make_error_response(
            status_code=401,
            code="unauthenticated",
            message="Authentication required",
            request_id=req_id,
        )

    acc = payload.accelerator.strip().upper()
    if acc not in GPU_BY_ID:
        return make_error_response(
            status_code=400,
            code="config_error",
            message=f"Unsupported accelerator '{payload.accelerator}'",
            request_id=req_id,
            details={"allowed": sorted(GPU_BY_ID.keys())},
        )
    spec = GPU_BY_ID[acc]
    settings_map = await state.repos.settings.get_all()
    # 3-state fallback_chain semantics: None -> server default; [] -> explicit empty (no fallback)
    if payload.fallback_chain is not None:
        fallback_chain = payload.fallback_chain
    elif settings_map.get("fallback_chain") is not None:
        fallback_chain = settings_map["fallback_chain"]
    else:
        fallback_chain = list(state.config.default_fallback_chain)
    auto_fb = (
        bool(payload.auto_fallback)
        if payload.auto_fallback is not None
        else bool(settings_map.get("auto_fallback", True))
    )

    quota_profile = None
    allowed_accs: tuple[str, ...] | None = None
    available_to_commit_cu: float | None = None
    expected_access_epoch: int | None = None
    expected_quota_revision: int | None = None

    qrec = await state.repos.user_quotas.get(owner)
    if qrec is not None:
        expected_access_epoch = int(qrec.get("access_epoch") or 1)
        expected_quota_revision = int(qrec.get("revision") or 1)

    available_to_commit_uc: int | None = None
    shared_capacity_blocked = False
    usage_cache = getattr(state, "usage_cache", None)
    usage_info = (
        usage_cache.last_usage
        if usage_cache is not None and usage_cache.last_usage is not None
        else getattr(state, "_usage_cache", None)
    )
    balance_for_headroom: float | None = (
        float(usage_info.balance) if usage_info is not None else None
    )
    if balance_for_headroom is None:
        auth_snap = await state.repos.cu_snapshots.latest_authoritative(
            provider_scope=state.config.provider_scope
        )
        if auth_snap is not None:
            balance_for_headroom = float(auth_snap["balance"])

    if not is_admin:
        quota_profile = await state.repos.user_quotas.get_profile(owner) or (
            principal.quota_profile if principal is not None else None
        )
        if quota_profile is not None and quota_profile.allowed_accelerators:
            allowed_accs = quota_profile.normalized_accelerators()
        personal = await build_personal_quota_summary(state, owner, principal=principal)
        available_to_commit_cu = float(personal.get("available_to_commit_cu") or 0.0)
        available_to_commit_uc = cu_to_micro_cu(available_to_commit_cu)
    else:
        if balance_for_headroom is not None:
            headroom = await state.budget.get_budget_headroom(balance_for_headroom)
            available_to_commit_cu = float(headroom.get("available_to_commit") or 0.0)
            available_to_commit_uc = cu_to_micro_cu(available_to_commit_cu)

    try:
        quote_res = compute_launch_quote(
            accelerator=acc,
            duration_minutes=payload.duration_minutes,
            requested_cu_cap=payload.cu_cap,
            auto_fallback=auto_fb,
            fallback_chain=fallback_chain,
            allow_higher_cost_fallback=payload.allow_higher_cost_fallback,
            max_rate_per_hour=payload.max_rate_per_hour,
            allowed_accelerators=allowed_accs,
            min_vram_gb=int(payload.min_vram_gb or 0),
            require_bf16=payload.require_bf16,
            stop_buffer_seconds=int(getattr(state.config, "stop_buffer_seconds", 90)),
        )
    except ValueError as exc:
        return make_error_response(
            status_code=400,
            code="config_error",
            message=str(exc),
            request_id=req_id,
        )

    # Check shared balance + optional owner_floor_cu for non-admins WITHOUT leaking shared balance numbers (Wire Contract #3)
    if not is_admin and balance_for_headroom is not None:
        headroom_shared = await state.budget.get_budget_headroom(balance_for_headroom)
        shared_avail_uc = cu_to_micro_cu(float(headroom_shared.get("available_balance") or 0.0))
        floor_cfg = getattr(state.config, "owner_floor_cu", None)
        floor_uc = cu_to_micro_cu(float(floor_cfg)) if (floor_cfg is not None and float(floor_cfg) > 0.0) else 0
        if (shared_avail_uc - floor_uc) < quote_res.total_reserved_uc:
            shared_capacity_blocked = True

    quota_ok = True
    blocking_code: str | None = None
    blocking_reason: str | None = None

    lock_state = (
        await state.sessions.get_emergency_lock_state()
        if callable(getattr(state.sessions, "get_emergency_lock_state", None))
        else {"emergency_stop_locked": False}
    )

    active_managed = await state.repos.sessions.list_active(
        provider_scope=state.config.provider_scope,
        include_external=False,
    )
    active_total = len(active_managed)
    max_concurrent = int(getattr(state.config, "max_concurrent_sessions", 1))

    if lock_state.get("emergency_stop_locked"):
        quota_ok = False
        blocking_code = "emergency_stop_locked"
        blocking_reason = (
            "Emergency Stop All lock is active; administrator unlock required after drain verification."
            if is_admin
            else "Shared compute capacity temporarily unavailable."
        )
    elif payload.require_bf16 and not spec.supports_bf16:
        quota_ok = False
        blocking_code = "hardware_unsupported"
        blocking_reason = f"{acc} lacks native BF16 hardware support."
    elif payload.min_vram_gb and spec.vram_gb < payload.min_vram_gb:
        quota_ok = False
        blocking_code = "vram_insufficient"
        blocking_reason = f"{acc} ({spec.vram_gb} GB) is below required {payload.min_vram_gb} GB VRAM."
    elif not is_admin and (quota_profile is None or not quota_profile.compute_enabled):
        quota_ok = False
        blocking_code = "compute_disabled"
        blocking_reason = "Cloud GPU compute is disabled for this account (0-CU Academy mode only)."
    elif active_total >= max_concurrent:
        quota_ok = False
        blocking_code = "max_concurrent_sessions"
        blocking_reason = (
            f"Global concurrency limit reached ({active_total}/{max_concurrent} active GPU sessions)."
        )
    elif allowed_accs is not None and acc not in allowed_accs:
        quota_ok = False
        blocking_code = "accelerator_not_allowed"
        blocking_reason = f"Accelerator {acc} is not permitted by your quota tier."
    elif (
        available_to_commit_uc is not None
        and quote_res.total_reserved_uc > available_to_commit_uc
    ):
        quota_ok = False
        blocking_code = "quota_exceeded"
        blocking_reason = (
            f"Total reservation {micro_cu_to_cu(quote_res.total_reserved_uc):.4f} CU "
            f"(incl. {quote_res.stop_buffer_seconds}s non-guarantee risk buffer) exceeds available quota {(available_to_commit_cu or 0.0):.4f} CU."
        )
    elif shared_capacity_blocked:
        quota_ok = False
        blocking_code = "shared_capacity_unavailable"
        blocking_reason = "Shared compute capacity temporarily unavailable."

    max_case_uc = (
        quote_res.max_case_total_reserved_uc
        if quote_res.max_case_total_reserved_uc is not None
        else quote_res.total_reserved_uc
    )
    now_ts_ms = int(time.time() * 1000)
    quote_exp_ms = now_ts_ms + 120_000
    quote = LaunchQuote(
        mock_mode=bool(state.provider.is_mock),
        accelerator=quote_res.accelerator,
        rate_per_hour=quote_res.rate_per_hour,
        duration_minutes=quote_res.duration_minutes,
        run_budget_cu=round(micro_cu_to_cu(quote_res.run_budget_uc), 6),
        run_budget_uc=quote_res.run_budget_uc,
        is_rolling_unbounded=(payload.cu_cap is None and payload.duration_minutes is None),
        stop_buffer_seconds=quote_res.stop_buffer_seconds,
        stop_buffer_cu=round(micro_cu_to_cu(quote_res.stop_buffer_uc), 6),
        stop_buffer_uc=quote_res.stop_buffer_uc,
        stop_buffer_is_guarantee=False,
        stop_buffer_disclosure=quote_res.stop_buffer_disclosure,
        total_reservation_cu=round(micro_cu_to_cu(quote_res.total_reserved_uc), 6),
        total_reserved_cu=round(micro_cu_to_cu(quote_res.total_reserved_uc), 6),
        total_reserved_uc=quote_res.total_reserved_uc,
        max_case_total_reservation_cu=round(micro_cu_to_cu(max_case_uc), 6),
        max_case_total_reserved_uc=max_case_uc,
        fallback_mode=quote_res.fallback_mode,
        allow_higher_cost_fallback=quote_res.allow_higher_cost_fallback,
        max_rate_per_hour=quote_res.max_rate_per_hour,
        candidate_chain=list(quote_res.candidate_chain),
        quota_ok=quota_ok,
        admissible=quota_ok,
        blocking_code=blocking_code,
        blocking_reason=blocking_reason,
        available_to_commit_cu=available_to_commit_cu,
        vram_fit="unsupported" if (payload.require_bf16 and not spec.supports_bf16) else (
            "insufficient" if (payload.min_vram_gb and spec.vram_gb < payload.min_vram_gb) else "fits"
        ),
        expected_access_epoch=expected_access_epoch,
        expected_quota_revision=expected_quota_revision,
        generated_at_ms=now_ts_ms,
        expires_at_ms=quote_exp_ms,
        quote_expires_at_ms=quote_exp_ms,
    )
    return quote.model_dump()


@router.post("/gpu/start", status_code=status.HTTP_202_ACCEPTED)
async def start_gpu(payload: GpuStartRequest, request: Request) -> Any:
    state = request.app.state.app_state
    req_id = _request_id(request)
    principal = _principal(request)
    is_admin = _is_admin(principal, state)
    owner = _owner(request)

    if principal is None and state.config.auth_mode != "none":
        return make_error_response(
            status_code=401,
            code="unauthenticated",
            message="Authentication required",
            request_id=req_id,
        )

    if state.config.auth_mode != "none" and not is_admin:
        eff_quota = await state.repos.user_quotas.get_profile(owner) or (
            principal.quota_profile if principal is not None else None
        )
        policy_engine = getattr(state, "policy_engine", None)
        if policy_engine is not None:
            try:
                policy_engine.require(principal, "use_compute", quota_profile=eff_quota)
            except AuthForbiddenError:
                return make_error_response(
                    status_code=403,
                    code="compute_disabled",
                    message="Cloud GPU compute is disabled for this account (0-CU Academy mode only).",
                    request_id=req_id,
                )
        elif eff_quota is None or not eff_quota.compute_enabled:
            return make_error_response(
                status_code=403,
                code="compute_disabled",
                message="Cloud GPU compute is disabled for this account (0-CU Academy mode only).",
                request_id=req_id,
            )

    if not payload.confirmed:
        return make_error_response(
            status_code=400,
            code="confirmation_required",
            message="Paid GPU allocation requires explicit confirmation (confirmed=true).",
            request_id=req_id,
        )

    # Preview deployment role strictly forbids real paid starts
    deployment_role = getattr(state.config, "deployment_role", "active")
    if deployment_role == "preview" and not state.provider.is_mock:
        return make_error_response(
            status_code=403,
            code="preview_role_read_only",
            message="Preview deployment role does not permit paid GPU allocations.",
            request_id=req_id,
        )

    # BE-07: Paid-start gate — reject paid starts when protection plane is degraded
    watchdog = getattr(state, "watchdog", None)
    if watchdog is not None and hasattr(watchdog, "get_protection_status"):
        prot = watchdog.get_protection_status(
            deployment_role=deployment_role,
            stop_all_in_progress=bool(getattr(state.sessions, "_stop_all_in_progress", False)),
        )
        if deployment_role == "active" and not prot.get("accept_paid_starts", True):
            return make_error_response(
                status_code=503,
                code="protection_plane_degraded",
                message=f"Paid GPU starts are temporarily paused while protection plane is degraded ({prot.get('reason')}).",
                request_id=req_id,
                details={"reason": prot.get("reason")},
            )

    # Optional policy/epoch precondition check for non-admin launches
    if payload.expected_access_epoch is not None or payload.expected_quota_revision is not None:
        qrec = await state.repos.user_quotas.get(owner)
        if qrec is not None:
            if (
                payload.expected_access_epoch is not None
                and int(qrec.get("access_epoch") or 1) != int(payload.expected_access_epoch)
            ):
                return make_error_response(
                    status_code=409,
                    code="revision_conflict",
                    message="Quota access epoch changed since quote; refresh before launching.",
                    request_id=req_id,
                    details={"expected_access_epoch": payload.expected_access_epoch, "actual_access_epoch": qrec.get("access_epoch")},
                )
            if (
                payload.expected_quota_revision is not None
                and int(qrec.get("revision") or 1) != int(payload.expected_quota_revision)
            ):
                return make_error_response(
                    status_code=409,
                    code="revision_conflict",
                    message="Quota revision changed since quote; refresh before launching.",
                    request_id=req_id,
                    details={"expected": payload.expected_quota_revision, "actual": qrec.get("revision")},
                )

    actual_mock = bool(state.provider.is_mock)
    actual_instance_id = getattr(state, "instance_id", None)

    if not actual_mock and (payload.expected_mock_mode is None or not payload.expected_instance_id):
        return make_error_response(
            status_code=409,
            code="provider_mode_changed",
            message="Real paid GPU launch requires bound expected_mock_mode and expected_instance_id; refresh state and re-confirm.",
            request_id=req_id,
            details={
                "actual_mock_mode": actual_mock,
                "actual_instance_id": actual_instance_id,
            },
        )

    if (
        (payload.expected_mock_mode is not None and bool(payload.expected_mock_mode) != actual_mock)
        or (
            payload.expected_instance_id is not None
            and actual_instance_id
            and payload.expected_instance_id != actual_instance_id
        )
    ):
        return make_error_response(
            status_code=409,
            code="provider_mode_changed",
            message="Provider mode or server instance changed since confirmation; refresh state and re-confirm.",
            request_id=req_id,
            details={
                "expected_mock_mode": payload.expected_mock_mode,
                "actual_mock_mode": actual_mock,
                "expected_instance_id": payload.expected_instance_id,
                "actual_instance_id": actual_instance_id,
            },
        )

    idempotency_key = (
        request.headers.get("idempotency-key")
        or request.headers.get("Idempotency-Key")
        or None
    )
    if idempotency_key is not None:
        idempotency_key = idempotency_key.strip() or None

    # Propagate duration_minutes directly into start_session() so Mode B upgrade fallback reprices per candidate (AL-P0-06).
    kwargs: dict[str, Any] = {
        "accelerator": payload.accelerator,
        "session_name": payload.session_name,
        "high_mem": payload.high_mem,
        "auto_fallback": payload.auto_fallback,
        "fallback_chain": payload.fallback_chain,
        "cu_cap": payload.cu_cap,
        "duration_minutes": payload.duration_minutes,
        "confirmed": payload.confirmed,
        "owner": owner,
        "request_key": idempotency_key,
    }
    sig = inspect.signature(state.sessions.start_session)
    if payload.min_vram_gb is not None and "min_vram_gb" in sig.parameters:
        kwargs["min_vram_gb"] = payload.min_vram_gb
    if "require_bf16" in sig.parameters:
        kwargs["require_bf16"] = payload.require_bf16
    if "allow_scheduler" in sig.parameters:
        kwargs["allow_scheduler"] = payload.allow_scheduler
    if "expected_mock_mode" in sig.parameters:
        kwargs["expected_mock_mode"] = payload.expected_mock_mode
    if "expected_instance_id" in sig.parameters:
        kwargs["expected_instance_id"] = payload.expected_instance_id
    if "allow_higher_cost_fallback" in sig.parameters:
        kwargs["allow_higher_cost_fallback"] = payload.allow_higher_cost_fallback
    if payload.max_rate_per_hour is not None and "max_rate_per_hour" in sig.parameters:
        kwargs["max_rate_per_hour"] = payload.max_rate_per_hour
    if "is_admin" in sig.parameters:
        kwargs["is_admin"] = is_admin
    if "principal_quota" in sig.parameters:
        kwargs["principal_quota"] = principal.quota_profile if principal is not None else None

    result = await state.sessions.start_session(**kwargs)
    if state.provider.is_mock:
        await state.refresh_usage()
    else:
        state.schedule_background_refresh()
    return result


@router.post("/gpu/stop", status_code=status.HTTP_202_ACCEPTED)
async def stop_gpu(
    payload: GpuStopRequest,
    request: Request,
    wait: bool = Query(default=False),
) -> Any:
    """Canonical async 202 stop (<=250ms) with optional `?wait=true` bounded sync compatibility."""
    state = request.app.state.app_state
    principal = _principal(request)
    req_id = _request_id(request)
    explicit_name = "session_name" in payload.model_fields_set and bool(payload.session_name)
    target, forbidden = await _resolve_authorized_session(
        state,
        principal,
        session_id=payload.session_id,
        session_name=payload.session_name,
        explicit_name=explicit_name,
        require_running=False,
    )
    if forbidden:
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to stop this GPU session",
            request_id=req_id,
        )
    if target is None:
        return make_error_response(
            status_code=404,
            code="not_found",
            message="No matching GPU session found to stop.",
            request_id=req_id,
        )

    expected_owner = _expected_owner_arg(principal, state)
    stop_reason = payload.reason or "user_requested"

    if wait:
        # Check expected_generation before creating an operations row to avoid stray PENDING rows on 409.
        if payload.expected_generation is not None:
            raw_gen = (
                target.get("generation")
                if target.get("generation") is not None
                else (target.get("probe_generation") or 0)
            )
            current_gen = int(raw_gen)
            if int(payload.expected_generation) != current_gen:
                return make_error_response(
                    status_code=status.HTTP_409_CONFLICT,
                    code="revision_conflict",
                    message=f"Session generation mismatch (expected {payload.expected_generation}, actual {current_gen}).",
                    details={
                        "session_id": target.get("id"),
                        "expected_generation": int(payload.expected_generation),
                        "actual_generation": current_gen,
                    },
                    request_id=req_id,
                )
        # Bounded synchronous compatibility switch (?wait=true): 200 confirmed / 502 unconfirmed with operation_id
        op = await state.repos.operations.create(
            owner=str(target.get("owner") or _owner(request)),
            op_type="stop",
            status="PENDING",
            target_session_id=target["id"],
            all_confirmed_stopped=False,
            billing_may_continue=True,
            result={"session_id": target["id"], "reason": stop_reason},
            provider_scope=state.config.provider_scope,
        )
        op_id = op["operation_id"]
        stop_kwargs: dict[str, Any] = {
            "session_id": target["id"],
            "session_name": target["name"],
            "reason": stop_reason,
        }
        sig = inspect.signature(state.sessions.stop_session)
        if expected_owner is not None and "expected_owner" in sig.parameters:
            stop_kwargs["expected_owner"] = expected_owner
        if payload.expected_generation is not None and "expected_generation" in sig.parameters:
            stop_kwargs["expected_generation"] = payload.expected_generation

        try:
            result = await state.sessions.stop_session(**stop_kwargs)
        except Exception as exc:
            await state.repos.operations.update(
                op_id,
                {
                    "status": "FAILED",
                    "all_confirmed_stopped": False,
                    "billing_may_continue": True,
                    "error_code": getattr(exc, "code", "stop_failed"),
                    "result": {
                        "session_id": target["id"],
                        "error": redact_sensitive(str(exc))[:240],
                    },
                },
                provider_scope=state.config.provider_scope,
            )
            raise
        if state.provider.is_mock:
            await state.refresh_usage()
        else:
            state.schedule_background_refresh()

        if result.get("cleanup_pending"):
            raw_err = result.get("error")
            safe_err = redact_sensitive(str(raw_err))[:240] if raw_err else None
            updated_op = await state.repos.operations.update(
                op_id,
                {
                    "status": "CLEANUP_PENDING",
                    "all_confirmed_stopped": False,
                    "billing_may_continue": True,
                    "error_code": "termination_failed",
                    "result": {
                        "session_id": target["id"],
                        "cleanup_pending_count": 1,
                        "error": safe_err,
                    },
                },
                provider_scope=state.config.provider_scope,
            )
            dto = serialize_stop_operation(
                updated_op or {"operation_id": op_id, "op_type": "stop", "status": "CLEANUP_PENDING", "target_session_id": target["id"], "all_confirmed_stopped": False, "billing_may_continue": True},
                cleanup_pending_count=1,
                request_id=req_id,
            )
            resp = JSONResponse(
                status_code=status.HTTP_502_BAD_GATEWAY,
                content={
                    **dto,
                    "ok": False,
                    "already_stopped": False,
                    "session": result.get("session"),
                    "error": {
                        "code": "termination_failed",
                        "diag_code": "provider_unavailable",
                        "billing_impact": "billing_may_continue",
                        "remediation": "Provider failed to confirm release; billing may continue. Check active runtimes and retry stop.",
                        "operation_id": op_id,
                        "message": "Provider failed to confirm termination; session marked CLEANUP_PENDING.",
                        "details": {"session_id": target["id"], "operation_id": op_id},
                    },
                },
            )
            if req_id:
                resp.headers["X-Request-ID"] = req_id
            return resp

        updated_op = await state.repos.operations.update(
            op_id,
            {
                "status": "VERIFIED_STOPPED",
                "all_confirmed_stopped": True,
                "billing_may_continue": False,
                "result": {
                    "session_id": target["id"],
                    "already_stopped": bool(result.get("already_stopped")),
                    "cleanup_pending_count": 0,
                },
            },
            provider_scope=state.config.provider_scope,
        )
        dto = serialize_stop_operation(
            updated_op or {"operation_id": op_id, "op_type": "stop", "status": "VERIFIED_STOPPED", "target_session_id": target["id"], "all_confirmed_stopped": True, "billing_may_continue": False},
            cleanup_pending_count=0,
            request_id=req_id,
        )
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                **dto,
                "ok": True,
                "already_stopped": bool(result.get("already_stopped", False)),
                "session": result.get("session"),
            },
        )

    # Canonical async 202 mode: persist STOPPING + PENDING operation and run stop in background
    try:
        req_stop_kwargs: dict[str, Any] = {
            "session_id": target["id"],
            "expected_owner": expected_owner,
            "reason": stop_reason,
        }
        req_sig = inspect.signature(state.sessions.request_stop_async)
        if payload.expected_generation is not None and "expected_generation" in req_sig.parameters:
            req_stop_kwargs["expected_generation"] = payload.expected_generation
        op = await state.sessions.request_stop_async(**req_stop_kwargs)
    except NotFoundError:
        return make_error_response(
            status_code=404,
            code="not_found",
            message="No matching GPU session found to stop.",
            request_id=req_id,
        )

    op_id = op["operation_id"]
    # Give fast in-process mock stops a tiny bounded settle window (<= 120ms, strictly under 250ms SLA)
    bg_tasks = getattr(state.sessions, "_async_ops_tasks", None)
    bg_task = next(
        (t for t in list(bg_tasks or ()) if t.get_name() == f"async-stop-{op_id}"),
        None,
    )
    if bg_task is not None:
        try:
            await asyncio.wait_for(asyncio.shield(bg_task), timeout=_ASYNC_FAST_SETTLE_S)
        except (asyncio.TimeoutError, Exception):
            pass

    refreshed_op = (
        await state.repos.operations.get(op_id, provider_scope=state.config.provider_scope) or op
    )
    refreshed_sess = await state.repos.sessions.get(target["id"])
    if state.provider.is_mock:
        await state.refresh_usage()
    else:
        state.schedule_background_refresh()

    dto = serialize_stop_operation(refreshed_op, request_id=req_id)
    return {
        **dto,
        "session_id": target["id"],
        "target_session_id": target["id"],
        "already_stopped": bool((refreshed_op.get("result") or {}).get("already_stopped", False)),
        "session": refreshed_sess,
    }


@router.post("/gpu/stop-all", status_code=status.HTTP_202_ACCEPTED)
async def stop_all_gpus(
    payload: GpuStopAllRequest,
    request: Request,
    wait: bool = Query(default=False),
) -> Any:
    state = request.app.state.app_state
    req_id = _request_id(request)
    if not _is_admin(_principal(request), state):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="Administrator role required for Emergency Stop All",
            request_id=req_id,
        )
    if not payload.confirmed:
        return make_error_response(
            status_code=400,
            code="confirmation_required",
            message="Emergency Stop All requires confirmed=true.",
            request_id=req_id,
        )

    reason = payload.reason or "emergency_stop_all"
    op = await state.repos.operations.create(
        owner=_owner(request),
        op_type="stop_all",
        status="PENDING",
        all_confirmed_stopped=False,
        billing_may_continue=True,
        result={"reason": reason},
        provider_scope=state.config.provider_scope,
    )
    op_id = op["operation_id"]

    async def _run_stop_all() -> dict[str, Any]:
        try:
            stop_all_kwargs: dict[str, Any] = {"confirmed": True, "reason": reason}
            sa_sig = inspect.signature(state.sessions.stop_all)
            if "operation_id" in sa_sig.parameters:
                stop_all_kwargs["operation_id"] = op_id
            res = await state.sessions.stop_all(**stop_all_kwargs)
            if state.provider.is_mock:
                await state.refresh_usage()
            else:
                state.schedule_background_refresh()
            raw_cp = res.get("cleanup_pending_count")
            cp = None if raw_cp is None else int(raw_cp)
            all_conf = (cp == 0) and bool(res.get("ok", False))
            raw_err = res.get("error")
            safe_err = redact_sensitive(str(raw_err))[:240] if raw_err else None
            await state.repos.operations.update(
                op_id,
                {
                    "status": "VERIFIED_STOPPED" if all_conf else "CLEANUP_PENDING",
                    "all_confirmed_stopped": all_conf,
                    "billing_may_continue": not all_conf,
                    "error_code": None if all_conf else "termination_failed",
                    "result": {
                        "stopped_count": int(res.get("stopped_count") or 0),
                        "cleanup_pending_count": cp,
                        "reconcile_failed": bool(res.get("reconcile_failed", False)),
                        "error": safe_err,
                    },
                },
                provider_scope=state.config.provider_scope,
            )
            return res
        except Exception as exc:
            safe_err = redact_sensitive(str(exc))[:240]
            await state.repos.operations.update(
                op_id,
                {
                    "status": "FAILED",
                    "all_confirmed_stopped": False,
                    "billing_may_continue": True,
                    "error_code": type(exc).__name__,
                    "result": {
                        "stopped_count": 0,
                        "cleanup_pending_count": None,
                        "reconcile_failed": True,
                        "error": safe_err,
                    },
                },
                provider_scope=state.config.provider_scope,
            )
            return {
                "ok": False,
                "stopped_count": 0,
                "cleanup_pending_count": None,
                "reconcile_failed": True,
                "error": safe_err,
            }

    task = asyncio.create_task(_run_stop_all(), name=f"async-stop-all-{op_id}")
    bg_tasks = getattr(state.sessions, "_async_ops_tasks", None)
    if isinstance(bg_tasks, set):
        bg_tasks.add(task)
        task.add_done_callback(bg_tasks.discard)

    result: dict[str, Any] | None = None
    if wait or state.provider.is_mock:
        result = await task
    else:
        try:
            result = await asyncio.wait_for(asyncio.shield(task), timeout=0.20)
        except asyncio.TimeoutError:
            result = None

    refreshed_op = (
        await state.repos.operations.get(op_id, provider_scope=state.config.provider_scope) or op
    )
    if result is not None:
        raw_res_cp = result.get("cleanup_pending_count")
        dto = serialize_stop_operation(
            refreshed_op,
            op_type_override="stop_all",
            cleanup_pending_count=(None if raw_res_cp is None else int(raw_res_cp)),
            request_id=req_id,
        )
        body = {
            **result,
            **dto,
        }
        if wait:
            all_conf = bool(refreshed_op.get("all_confirmed_stopped", False))
            resp = JSONResponse(
                status_code=status.HTTP_200_OK if all_conf else status.HTTP_502_BAD_GATEWAY,
                content=body,
            )
            if req_id:
                resp.headers["X-Request-ID"] = req_id
            return resp
        return body

    pending_dto = serialize_stop_operation(
        refreshed_op,
        op_type_override="stop_all",
        cleanup_pending_count=None,
        request_id=req_id,
    )
    return {
        **pending_dto,
        "stopped_count": 0,
    }


@router.post("/gpu/emergency-lock/clear")
async def clear_emergency_lock(payload: EmergencyLockClearRequest, request: Request) -> Any:
    """Admin-only endpoint clearing persistent Emergency Stop-All lock after verified drain (Wire Contract #2)."""
    state = request.app.state.app_state
    req_id = _request_id(request)
    principal = _principal(request)
    if not _is_admin(principal, state):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="Administrator role required to clear Emergency Stop-All lock.",
            request_id=req_id,
        )
    actor = _owner(request)
    return await state.sessions.clear_emergency_stop_lock(
        expected_lock_revision=payload.expected_lock_revision,
        actor=actor,
        reason=payload.reason or "admin_unlock",
    )


@router.get("/gpu/telemetry")
async def get_telemetry(
    request: Request,
    session_id: str | None = Query(default=None),
    limit: int = Query(default=60, ge=1, le=200),
) -> Any:
    state = request.app.state.app_state
    principal = _principal(request)
    target_session_id = session_id

    if target_session_id is not None:
        if not _is_admin(principal, state):
            sess = await state.repos.sessions.get(target_session_id)
            if sess is not None and not _can_access(principal, sess.get("owner"), state):
                return make_error_response(
                    status_code=403,
                    code="forbidden",
                    message="You do not have permission to inspect telemetry for this session",
                    request_id=_request_id(request),
                )
    else:
        running = await state.repos.sessions.list_running()
        if not _is_admin(principal, state):
            running = [s for s in running if _can_access(principal, s.get("owner"), state)]
        if running:
            target_session_id = running[0]["id"]

    if target_session_id is None:
        return {"session_id": None, "samples": [], "latest": None}
    return {
        "session_id": target_session_id,
        "samples": state.telemetry.get_history(target_session_id, limit=limit),
        "latest": state.telemetry.get_latest(target_session_id),
    }


@router.post("/sessions/{session_id}/reconcile-absent")
async def reconcile_session_absent(
    session_id: str,
    payload: ReconcileAbsentRequest,
    request: Request,
) -> Any:
    """Manually reconcile an unidentified CLEANUP_PENDING session after live provider inventory proves absence."""
    state = request.app.state.app_state
    principal = _principal(request)
    req_id = _request_id(request)
    if principal is None and not _is_admin(principal, state):
        return make_error_response(
            status_code=401,
            code="unauthenticated",
            message="Authentication required",
            request_id=req_id,
        )
    if not payload.confirmed:
        return make_error_response(
            status_code=400,
            code="confirmation_required",
            message="Manual reconciliation requires explicit confirmation (confirmed=true).",
            request_id=req_id,
        )
    expected_owner = _expected_owner_arg(principal, state)
    try:
        return await state.sessions.reconcile_unidentified_absent(
            session_id,
            expected_owner=expected_owner,
            confirmed=payload.confirmed,
        )
    except NotFoundError as exc:
        return make_error_response(
            status_code=404,
            code=exc.code,
            message=exc.message,
            request_id=req_id,
        )
    except ConfigError as exc:
        return make_error_response(
            status_code=400,
            code=exc.code,
            message=exc.message,
            request_id=req_id,
        )
    except ProviderError as exc:
        return make_error_response(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            request_id=req_id,
            details=exc.details,
        )


@router.post("/sessions/{session_id}/tunnel/reconnect")
async def reconnect_session_tunnel(session_id: str, request: Request) -> Any:
    """Reconnect a DEGRADED or disconnected SSH tunnel slot without stopping GPU billing (BE-08)."""
    state = request.app.state.app_state
    principal = _principal(request)
    req_id = _request_id(request)
    target, forbidden = await _resolve_authorized_session(
        state,
        principal,
        session_id=session_id,
        require_running=True,
    )
    if forbidden:
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to reconnect tunnels for this session",
            request_id=req_id,
        )
    if target is None:
        return make_error_response(
            status_code=404,
            code="not_found",
            message=f"Active RUNNING session '{session_id}' not found.",
            request_id=req_id,
        )
    reconnect_fn = getattr(state.tunnels, "reconnect_slot", None)
    if callable(reconnect_fn):
        binding = await reconnect_fn(target["id"])
        if binding is not None:
            return {
                "ok": True,
                "session_id": target["id"],
                "binding": binding.to_dict(),
                "tunnel": state.tunnels.get_status(session_id=target["id"]),
            }
    return await state.sessions.restart_tunnel(
        session_id=target["id"],
        session_name=target["name"],
    )


@router.post("/tunnel/restart")
async def restart_tunnel(payload: TunnelRestartRequest, request: Request) -> Any:
    state = request.app.state.app_state
    principal = _principal(request)
    explicit_name = "session_name" in payload.model_fields_set and bool(payload.session_name)
    target, forbidden = await _resolve_authorized_session(
        state,
        principal,
        session_id=payload.session_id,
        session_name=payload.session_name,
        explicit_name=explicit_name,
        require_running=True,
    )
    if forbidden:
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to restart tunnels for this session",
            request_id=_request_id(request),
        )
    if target is None:
        return make_error_response(
            status_code=404,
            code="not_found",
            message="No active RUNNING session found for tunnel restart.",
            request_id=_request_id(request),
        )
    kwargs: dict[str, Any] = {"session_name": target["name"]}
    sig = inspect.signature(state.sessions.restart_tunnel)
    if "session_id" in sig.parameters:
        kwargs["session_id"] = target["id"]
    expected_owner = _expected_owner_arg(principal, state)
    if expected_owner is not None and "expected_owner" in sig.parameters:
        kwargs["expected_owner"] = expected_owner
    return await state.sessions.restart_tunnel(**kwargs)


@router.post("/exec")
async def exec_preset(payload: ExecPresetRequest, request: Request) -> Any:
    state = request.app.state.app_state
    principal = _principal(request)
    explicit_name = "session_name" in payload.model_fields_set and bool(payload.session_name)
    target, forbidden = await _resolve_authorized_session(
        state,
        principal,
        session_id=payload.session_id,
        session_name=payload.session_name,
        explicit_name=explicit_name,
        require_running=True,
    )
    if forbidden:
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to run diagnostics on this session",
            request_id=_request_id(request),
        )
    if target is None:
        return make_error_response(
            status_code=404,
            code="not_found",
            message="No active RUNNING GPU runtime found for exec preset.",
            request_id=_request_id(request),
        )
    if not payload.preset:
        raise ConfigError("Exec preset is required.")
    kwargs: dict[str, Any] = {"session_name": target["name"], "preset": payload.preset}
    sig = inspect.signature(state.sessions.exec_preset)
    if "session_id" in sig.parameters:
        kwargs["session_id"] = target["id"]
    expected_owner = _expected_owner_arg(principal, state)
    if expected_owner is not None and "expected_owner" in sig.parameters:
        kwargs["expected_owner"] = expected_owner
    return await state.sessions.exec_preset(**kwargs)
