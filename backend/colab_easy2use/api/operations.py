from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Query, Request

from ..auth.base import Principal
from ..auth.middleware import make_error_response
from ..observability.redact import redact_payload

router = APIRouter(prefix="/api/v1/operations", tags=["operations"])


def serialize_stop_operation(
    op: dict[str, Any],
    *,
    op_type_override: str | None = None,
    cleanup_pending_count: int | None = None,
    request_id: str = "",
) -> dict[str, Any]:
    """Canonical StopOperation DTO serializer (§3.2 / BE-11).

    NEVER coerces unknown `cleanup_pending_count` to 0.
    Only `VERIFIED_STOPPED` with `all_confirmed_stopped=True` reports `cleanup_pending_count=0`
    and `billing_may_continue=False`.
    """
    status_val = str(op.get("status") or "PENDING")
    op_type = op_type_override or str(op.get("op_type") or "stop")
    all_confirmed = bool(op.get("all_confirmed_stopped", False))
    billing_may_continue = bool(op.get("billing_may_continue", True))
    raw_result = op.get("result")
    result_dict = redact_payload(raw_result) if isinstance(raw_result, dict) else {}

    resolved_cp_count: int | None = cleanup_pending_count
    if status_val == "VERIFIED_STOPPED" and all_confirmed and not billing_may_continue:
        resolved_cp_count = 0
    if resolved_cp_count is None and "cleanup_pending_count" in result_dict:
        raw_cp = result_dict.get("cleanup_pending_count")
        if raw_cp is not None:
            resolved_cp_count = int(raw_cp)
    if resolved_cp_count is None:
        if status_val == "CLEANUP_PENDING" and op_type == "stop":
            resolved_cp_count = 1
        else:
            # PENDING / FAILED / unknown count MUST remain None (never coerced to 0!)
            resolved_cp_count = None

    updated_at_ms = op.get("updated_at_ms")
    if updated_at_ms is None:
        updated_at_ms = int(time.time() * 1000)

    is_ok = (
        status_val not in ("FAILED", "CLEANUP_PENDING")
        and not bool(result_dict.get("reconcile_failed"))
    )

    return {
        "ok": is_ok,
        "operation_id": str(op.get("operation_id") or op.get("id") or ""),
        "op_type": op_type,
        "status": status_val,
        "session_id": op.get("target_session_id"),
        "target_session_id": op.get("target_session_id"),
        "owner": op.get("owner"),
        "access_revoked": bool(op.get("access_revoked", False)),
        "all_confirmed_stopped": all_confirmed,
        "billing_may_continue": billing_may_continue,
        "cleanup_pending": status_val == "CLEANUP_PENDING",
        "cleanup_pending_count": resolved_cp_count,
        "error_code": op.get("error_code"),
        "result": result_dict,
        "created_at_ms": op.get("created_at_ms"),
        "updated_at_ms": int(updated_at_ms),
        "request_id": request_id,
    }


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "") or ""


def _principal(request: Request) -> Principal | None:
    p = getattr(request.state, "principal", None)
    return p if isinstance(p, Principal) else None


def _is_admin(principal: Principal | None, state: Any | None = None) -> bool:
    if principal is None:
        return getattr(getattr(state, "config", None), "auth_mode", None) == "none"
    return principal.is_admin()


@router.get("")
async def list_operations(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
) -> Any:
    state = request.app.state.app_state
    principal = _principal(request)
    if principal is None and not _is_admin(principal, state):
        return make_error_response(
            status_code=401,
            code="unauthenticated",
            message="Authentication required",
            request_id=_request_id(request),
        )
    owner_filter = None if _is_admin(principal, state) else principal.id  # type: ignore[union-attr]
    items = await state.repos.operations.list_recent(
        owner=owner_filter,
        limit=limit,
        provider_scope=state.config.provider_scope,
    )
    return {"items": items}


@router.get("/{operation_id}")
async def get_operation(operation_id: str, request: Request) -> Any:
    state = request.app.state.app_state
    principal = _principal(request)
    req_id = _request_id(request)

    op = await state.repos.operations.get(
        operation_id,
        provider_scope=state.config.provider_scope,
    )
    if op is None:
        return make_error_response(
            status_code=404,
            code="operation_not_found",
            message=f"Operation '{operation_id}' not found",
            request_id=req_id,
            details={"operation_id": operation_id},
        )

    if not _is_admin(principal, state):
        if principal is None:
            return make_error_response(
                status_code=401,
                code="unauthenticated",
                message="Authentication required",
                request_id=req_id,
            )
        if str(op.get("owner") or "") != principal.id:
            return make_error_response(
                status_code=403,
                code="forbidden",
                message="You do not have permission to inspect this operation",
                request_id=req_id,
            )

    return serialize_stop_operation(op, request_id=req_id)
