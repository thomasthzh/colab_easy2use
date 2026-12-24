from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from ..auth.base import Principal
from ..auth.middleware import make_error_response
from ..config import VALID_ACCELERATORS
from ..db.repositories import RevisionConflictError
from .schemas import NON_NULLABLE_SETTINGS_FIELDS, SettingsPatchRequest

router = APIRouter(prefix="/api/v1/settings", tags=["settings"])


def _is_admin(request: Request) -> bool:
    principal = getattr(request.state, "principal", None)
    if not isinstance(principal, Principal):
        return True
    return principal.is_admin()


@router.get("")
async def get_settings(request: Request) -> dict[str, Any]:
    state = request.app.state.app_state
    return await state.get_settings_view()


@router.patch("")
async def patch_settings(payload: SettingsPatchRequest, request: Request) -> Any:
    state = request.app.state.app_state
    request_id = getattr(request.state, "request_id", "") or ""
    if not _is_admin(request):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="Administrator role required to modify runtime settings",
            request_id=request_id,
        )

    updates = payload.model_dump(exclude_unset=True)
    expected_revision = updates.pop("revision", None)

    null_forbidden = sorted(
        k for k in NON_NULLABLE_SETTINGS_FIELDS if k in updates and updates[k] is None
    )
    if null_forbidden:
        return make_error_response(
            status_code=422,
            code="validation_error",
            message=f"Non-nullable settings cannot be null: {', '.join(null_forbidden)}",
            request_id=request_id,
            details={"fields": null_forbidden},
        )

    if "fallback_chain" in updates and updates["fallback_chain"] is not None:
        normalized_chain = [str(g).strip().upper() for g in updates["fallback_chain"] if str(g).strip()]
        invalid = [g for g in normalized_chain if g not in VALID_ACCELERATORS]
        if invalid:
            return make_error_response(
                status_code=400,
                code="invalid_accelerator",
                message=f"Unsupported accelerator(s) in fallback_chain: {', '.join(invalid)}",
                request_id=request_id,
                details={"invalid": invalid, "allowed": sorted(VALID_ACCELERATORS)},
            )
        updates["fallback_chain"] = normalized_chain

    try:
        updated = await state.repos.settings.patch(updates, expected_revision=expected_revision)
    except RevisionConflictError as exc:
        return make_error_response(
            status_code=409,
            code="revision_conflict",
            message=str(exc),
            request_id=request_id,
            details={"expected": exc.expected, "actual": exc.actual},
        )

    principal = getattr(request.state, "principal", None)
    actor = principal.id if isinstance(principal, Principal) else "local"
    await state.events.publish(
        level="info",
        event_type="settings.updated",
        message="Runtime settings updated",
        payload={"keys": sorted(updates.keys()), "revision": updated.get("revision"), "owner": actor},
    )
    return await state.get_settings_view()
