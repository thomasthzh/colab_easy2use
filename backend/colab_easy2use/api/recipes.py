from __future__ import annotations

import inspect
from typing import Any

from fastapi import APIRouter, Query, Request, status

from ..auth.base import Principal
from ..auth.middleware import make_error_response
from ..providers.base import ConfigError, NotFoundError, ProviderError
from ..services.recipes import RECIPE_BY_ID, compile_experiment_spec
from .quotas import build_personal_quota_summary
from .schemas import RecipeCompileRequest, RecipeLaunchRequest

router = APIRouter(prefix="/api/v1/recipes", tags=["recipes"])


def _principal(request: Request) -> Principal | None:
    p = getattr(request.state, "principal", None)
    return p if isinstance(p, Principal) else None


def _is_admin(principal: Principal | None, state: Any | None = None) -> bool:
    if principal is None:
        return getattr(getattr(state, "config", None), "auth_mode", None) == "none"
    return principal.is_admin()


@router.get("")
async def list_recipes(
    request: Request,
    gpu: str | None = Query(default=None),
    session_id: str | None = Query(default=None),
) -> Any:
    state = request.app.state.app_state
    principal = _principal(request)
    request_id = getattr(request.state, "request_id", "") or ""
    if principal is None and not _is_admin(principal, state):
        return make_error_response(
            status_code=401,
            code="unauthenticated",
            message="Authentication required",
            request_id=request_id,
        )
    active_session: dict[str, Any] | None = None
    if session_id is not None:
        bound = await state.repos.sessions.get(session_id)
        if bound is None:
            return make_error_response(
                status_code=404,
                code="not_found",
                message=f"GPU session '{session_id}' not found.",
                request_id=request_id,
                details={"session_id": session_id},
            )
        if not _is_admin(principal, state):
            assert principal is not None
            if bound.get("owner") != principal.id:
                return make_error_response(
                    status_code=403,
                    code="forbidden",
                    message="You do not have permission to inspect recipes for this GPU session",
                    request_id=request_id,
                )
        if bound.get("status") == "RUNNING" and not bound.get("external_unmanaged"):
            active_session = bound
    else:
        running = await state.repos.sessions.list_running()
        if not _is_admin(principal, state):
            assert principal is not None
            running = [s for s in running if s.get("owner") == principal.id]
        active_session = running[0] if running else None
    items = state.recipes.list_recipes(gpu=gpu, active_session=active_session)
    return {"items": items}


@router.post("/compile")
async def compile_recipe(
    payload: RecipeCompileRequest,
    request: Request,
) -> Any:
    """Strictly 0-CU authoritative compiler: ExperimentSpec -> LaunchQuote + YAML/ComfyUI/Marimo/JobPayload."""
    state = request.app.state.app_state
    principal = _principal(request)
    is_admin = _is_admin(principal, state)
    if principal is None and not is_admin:
        return make_error_response(
            status_code=401,
            code="unauthenticated",
            message="Authentication required",
            request_id=getattr(request.state, "request_id", "") or "",
        )
    owner = principal.id if principal is not None else "local"

    quota_profile = None
    available_to_commit_cu: float | None = None
    if not is_admin:
        quota_profile = await state.repos.user_quotas.get_profile(owner) or (
            principal.quota_profile if principal is not None else None
        )
        personal = await build_personal_quota_summary(state, owner, principal=principal)
        available_to_commit_cu = float(personal.get("available_to_commit_cu") or 0.0)
    else:
        usage_cache = getattr(state, "usage_cache", None)
        usage_info = (
            usage_cache.last_usage
            if usage_cache is not None and usage_cache.last_usage is not None
            else getattr(state, "_usage_cache", None)
        )
        if usage_info is not None:
            headroom = await state.budget.get_budget_headroom(float(usage_info.balance))
            available_to_commit_cu = float(headroom.get("available_to_commit") or 0.0)

    compiled = compile_experiment_spec(
        payload.spec,
        target=payload.target,
        accelerator=payload.accelerator,
        duration_minutes=payload.duration_minutes,
        cu_cap=payload.cu_cap,
        allow_higher_cost_fallback=payload.allow_higher_cost_fallback,
        max_rate_per_hour=payload.max_rate_per_hour,
        quota_profile=quota_profile,
        available_to_commit_cu=available_to_commit_cu,
        mock_mode=bool(state.provider.is_mock),
        is_admin=is_admin,
    )
    return compiled.model_dump()


@router.post("/{recipe_id}/launch", status_code=status.HTTP_202_ACCEPTED)
async def launch_recipe(
    recipe_id: str,
    payload: RecipeLaunchRequest,
    request: Request,
) -> Any:
    state = request.app.state.app_state
    request_id = getattr(request.state, "request_id", "") or ""
    principal = _principal(request)

    recipe = RECIPE_BY_ID.get(recipe_id)
    resolved_session_name = payload.session_name
    resolved_session_id: str | None = None
    explicit_name = "session_name" in payload.model_fields_set and bool(payload.session_name)

    if recipe is not None and recipe.requires_gpu:
        if payload.session_id:
            bound = await state.repos.sessions.get(payload.session_id)
            if bound is None:
                return make_error_response(
                    status_code=404,
                    code="not_found",
                    message=f"GPU session '{payload.session_id}' not found.",
                    request_id=request_id,
                    details={"session_id": payload.session_id},
                )
            if not _is_admin(principal, state):
                assert principal is not None
                if bound.get("owner") != principal.id:
                    return make_error_response(
                        status_code=403,
                        code="forbidden",
                        message="You do not have permission to deploy tools onto this GPU session",
                        request_id=request_id,
                    )
            if bound.get("status") != "RUNNING" or bound.get("external_unmanaged"):
                return make_error_response(
                    status_code=409,
                    code="session_changed",
                    message="Target GPU session is no longer running or does not match; refresh and re-confirm deployment.",
                    request_id=request_id,
                    details={"session_id": payload.session_id},
                )
            resolved_session_id = bound["id"]
            resolved_session_name = bound["name"]
        else:
            owner_arg = None if _is_admin(principal, state) else principal.id  # type: ignore[union-attr]
            session = await state.repos.sessions.get_active_by_name(
                payload.session_name, owner=owner_arg
            )
            if session is None and owner_arg is not None:
                foreign = await state.repos.sessions.get_active_by_name(payload.session_name)
                if foreign is not None and foreign.get("owner") != owner_arg:
                    return make_error_response(
                        status_code=403,
                        code="forbidden",
                        message="You do not have permission to deploy tools onto this GPU session",
                        request_id=request_id,
                    )
            if session is not None and (session.get("status") != "RUNNING" or session.get("external_unmanaged")):
                session = None

            if session is not None:
                if not _is_admin(principal, state):
                    assert principal is not None
                    if session.get("owner") != principal.id:
                        return make_error_response(
                            status_code=403,
                            code="forbidden",
                            message="You do not have permission to deploy tools onto this GPU session",
                            request_id=request_id,
                        )
                resolved_session_id = session["id"]
                resolved_session_name = session["name"]
            elif explicit_name:
                return make_error_response(
                    status_code=404,
                    code="not_found",
                    message=f"No active RUNNING GPU session named '{payload.session_name}' found.",
                    request_id=request_id,
                )
            else:
                running = [
                    s
                    for s in await state.repos.sessions.list_running()
                    if not s.get("external_unmanaged")
                ]
                if _is_admin(principal, state):
                    if running:
                        resolved_session_id = running[0]["id"]
                        resolved_session_name = running[0]["name"]
                else:
                    assert principal is not None
                    owned_running = [s for s in running if s.get("owner") == principal.id]
                    if owned_running:
                        resolved_session_id = owned_running[0]["id"]
                        resolved_session_name = owned_running[0]["name"]
                    elif running:
                        return make_error_response(
                            status_code=403,
                            code="forbidden",
                            message="You do not have permission to deploy tools onto another user's GPU session",
                            request_id=request_id,
                        )
                if resolved_session_id is None:
                    return make_error_response(
                        status_code=400,
                        code="config_error",
                        message="No active RUNNING managed GPU runtime found. Start a Colab GPU first before deploying tools.",
                        request_id=request_id,
                    )

    try:
        kwargs: dict[str, Any] = {
            "session_name": resolved_session_name,
            "confirmed": payload.confirmed,
        }
        sig = inspect.signature(state.recipes.launch_recipe)
        if resolved_session_id is not None and "session_id" in sig.parameters:
            kwargs["session_id"] = resolved_session_id
        if not _is_admin(principal, state):
            assert principal is not None
            if "owner" in sig.parameters:
                kwargs["owner"] = principal.id
            if "expected_owner" in sig.parameters:
                kwargs["expected_owner"] = principal.id
        result = await state.recipes.launch_recipe(recipe_id, **kwargs)
    except NotFoundError as exc:
        return make_error_response(
            status_code=404,
            code=exc.code,
            message=exc.message,
            request_id=request_id,
        )
    except ConfigError as exc:
        return make_error_response(
            status_code=400,
            code=exc.code,
            message=exc.message,
            request_id=request_id,
        )
    except ProviderError as exc:
        return make_error_response(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            request_id=request_id,
        )

    activity_session_id = (
        result.get("session_id") if isinstance(result, dict) else None
    ) or resolved_session_id
    if state.watchdog is not None:
        if hasattr(state.watchdog, "record_activity_async"):
            await state.watchdog.record_activity_async(
                session_id=activity_session_id, source=f"recipe:{recipe_id}"
            )
        else:
            state.watchdog.record_activity(
                session_id=activity_session_id, source=f"recipe:{recipe_id}"
            )
    return result
