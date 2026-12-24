from __future__ import annotations

import inspect
from typing import Any

from fastapi import APIRouter, Query, Request, status
from fastapi.responses import JSONResponse

from ..auth.base import Principal
from ..auth.middleware import make_error_response
from ..providers.base import ConfigError
from .schemas import (
    ExecPresetRequest,
    GpuStartRequest,
    GpuStopAllRequest,
    GpuStopRequest,
    TunnelRestartRequest,
)

router = APIRouter(prefix="/api/v1", tags=["sessions"])


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "") or ""


def _principal(request: Request) -> Principal | None:
    p = getattr(request.state, "principal", None)
    return p if isinstance(p, Principal) else None


def _is_admin(principal: Principal | None) -> bool:
    return principal is None or principal.is_admin()


def _can_access(principal: Principal | None, owner: str | None) -> bool:
    if _is_admin(principal):
        return True
    assert principal is not None
    return (owner or "") == principal.id


def _owner(request: Request) -> str:
    principal = _principal(request)
    return principal.id if principal is not None else "local"


def _expected_owner_arg(principal: Principal | None) -> str | None:
    if _is_admin(principal):
        return None
    assert principal is not None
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
    """Resolve one target session strictly without falling back across explicit targets.

    Returns `(session_or_none, forbidden_flag)`.
    When an explicit `session_id` or `session_name` does not exist, returns `(None, False)`
    so callers return `404` instead of operating on a different GPU session!
    """
    if session_id:
        sess = await state.repos.sessions.get(session_id)
        if sess is None:
            return None, False
        if not _can_access(principal, sess.get("owner")):
            return None, True
        if require_running and sess.get("status") != "RUNNING":
            return None, False
        return sess, False

    if session_name:
        sess = await state.repos.sessions.get_active_by_name(session_name)
        if sess is not None:
            if not _can_access(principal, sess.get("owner")):
                return None, True
            if not require_running or sess.get("status") == "RUNNING":
                return sess, False
            if explicit_name:
                return None, False
        elif explicit_name:
            # Explicit nonexistent session_name MUST fail closed with 404 (never stop another GPU!)
            return None, False

    candidates = (
        await state.repos.sessions.list_running()
        if require_running
        else await state.repos.sessions.list_active()
    )
    if _is_admin(principal):
        return (candidates[0] if candidates else None), False

    assert principal is not None
    owned = [s for s in candidates if s.get("owner") == principal.id]
    if owned:
        return owned[0], False
    if candidates:
        return None, True
    return None, False


@router.post("/gpu/start", status_code=status.HTTP_202_ACCEPTED)
async def start_gpu(payload: GpuStartRequest, request: Request) -> Any:
    state = request.app.state.app_state
    if not payload.confirmed:
        return make_error_response(
            status_code=400,
            code="confirmation_required",
            message="Paid GPU allocation requires explicit confirmation (confirmed=true).",
            request_id=_request_id(request),
        )

    actual_mock = bool(state.provider.is_mock)
    actual_instance_id = getattr(state, "instance_id", None)

    # For real paid launches (mock_mode=False), expected_mock_mode & expected_instance_id are mandatory!
    if not actual_mock and (payload.expected_mock_mode is None or not payload.expected_instance_id):
        return make_error_response(
            status_code=409,
            code="provider_mode_changed",
            message="Real paid GPU launch requires bound expected_mock_mode and expected_instance_id; refresh state and re-confirm.",
            request_id=_request_id(request),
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
            request_id=_request_id(request),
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

    kwargs: dict[str, Any] = {
        "accelerator": payload.accelerator,
        "session_name": payload.session_name,
        "high_mem": payload.high_mem,
        "auto_fallback": payload.auto_fallback,
        "fallback_chain": payload.fallback_chain,
        "cu_cap": payload.cu_cap,
        "confirmed": payload.confirmed,
        "owner": _owner(request),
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

    result = await state.sessions.start_session(**kwargs)
    if state.provider.is_mock:
        await state.refresh_usage()
    else:
        state.schedule_background_refresh()
    return result


@router.post("/gpu/stop", status_code=status.HTTP_202_ACCEPTED)
async def stop_gpu(payload: GpuStopRequest, request: Request) -> Any:
    state = request.app.state.app_state
    principal = _principal(request)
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
            request_id=_request_id(request),
        )
    if target is None:
        return make_error_response(
            status_code=404,
            code="not_found",
            message="No matching GPU session found to stop.",
            request_id=_request_id(request),
        )

    stop_kwargs: dict[str, Any] = {
        "session_id": target["id"],
        "session_name": target["name"],
        "reason": "user_requested",
    }
    sig = inspect.signature(state.sessions.stop_session)
    expected_owner = _expected_owner_arg(principal)
    if expected_owner is not None and "expected_owner" in sig.parameters:
        stop_kwargs["expected_owner"] = expected_owner

    result = await state.sessions.stop_session(**stop_kwargs)
    if state.provider.is_mock:
        await state.refresh_usage()
    else:
        state.schedule_background_refresh()
    if result.get("cleanup_pending"):
        request_id = _request_id(request)
        resp = JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={
                "ok": False,
                "already_stopped": False,
                "cleanup_pending": True,
                "session": result.get("session"),
                "error": {
                    "code": "termination_failed",
                    "message": "Provider failed to confirm termination; session marked CLEANUP_PENDING.",
                    "details": {"session_id": (result.get("session") or {}).get("id")},
                },
                "request_id": request_id,
            },
        )
        if request_id:
            resp.headers["X-Request-ID"] = request_id
        return resp
    return result


@router.post("/gpu/stop-all", status_code=status.HTTP_202_ACCEPTED)
async def stop_all_gpus(payload: GpuStopAllRequest, request: Request) -> Any:
    state = request.app.state.app_state
    if not _is_admin(_principal(request)):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="Administrator role required for Emergency Stop All",
            request_id=_request_id(request),
        )
    if not payload.confirmed:
        return make_error_response(
            status_code=400,
            code="confirmation_required",
            message="Emergency Stop All requires confirmed=true.",
            request_id=_request_id(request),
        )
    result = await state.sessions.stop_all(confirmed=True, reason="emergency_stop_all")
    if state.provider.is_mock:
        await state.refresh_usage()
    else:
        state.schedule_background_refresh()
    return result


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
        if not _is_admin(principal):
            sess = await state.repos.sessions.get(target_session_id)
            if sess is not None and not _can_access(principal, sess.get("owner")):
                return make_error_response(
                    status_code=403,
                    code="forbidden",
                    message="You do not have permission to inspect telemetry for this session",
                    request_id=_request_id(request),
                )
    else:
        running = await state.repos.sessions.list_running()
        if not _is_admin(principal):
            running = [s for s in running if _can_access(principal, s.get("owner"))]
        if running:
            target_session_id = running[0]["id"]

    if target_session_id is None:
        return {"session_id": None, "samples": [], "latest": None}
    return {
        "session_id": target_session_id,
        "samples": state.telemetry.get_history(target_session_id, limit=limit),
        "latest": state.telemetry.get_latest(target_session_id),
    }


@router.post("/tunnel/restart")
async def restart_tunnel(payload: TunnelRestartRequest, request: Request) -> Any:
    state = request.app.state.app_state
    principal = _principal(request)
    explicit_name = "session_name" in payload.model_fields_set and bool(payload.session_name)
    target, forbidden = await _resolve_authorized_session(
        state,
        principal,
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
    expected_owner = _expected_owner_arg(principal)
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
    expected_owner = _expected_owner_arg(principal)
    if expected_owner is not None and "expected_owner" in sig.parameters:
        kwargs["expected_owner"] = expected_owner
    return await state.sessions.exec_preset(**kwargs)
