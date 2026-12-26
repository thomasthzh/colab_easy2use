from __future__ import annotations

import os
from typing import Any

from fastapi import APIRouter, Request

from ..auth.base import Principal
from ..auth.middleware import make_error_response
from ..config import VALID_ACCELERATORS
from ..db.repositories import PreconditionRequiredError, RevisionConflictError
from .schemas import NON_NULLABLE_SETTINGS_FIELDS, SettingsPatchRequest

router = APIRouter(prefix="/api/v1/settings", tags=["settings"])


_NON_ADMIN_SETTINGS_FIELDS: tuple[str, ...] = (
    "theme",
    "language",
    "juicer_mode",
    "fallback_chain",
    "auto_fallback",
    "mock_mode",
    "auth_mode",
)


def _is_admin(request: Request) -> bool:
    principal = getattr(request.state, "principal", None)
    if not isinstance(principal, Principal):
        state = getattr(request.app.state, "app_state", None)
        return getattr(getattr(state, "config", None), "auth_mode", None) == "none"
    return principal.is_admin()


def _parse_if_match_revision(request: Request) -> tuple[bool, int | None]:
    """Return `(header_present, parsed_revision_or_none)` from If-Match header."""
    raw = request.headers.get("if-match") or request.headers.get("If-Match")
    if raw is None:
        return False, None
    cleaned = raw.strip()
    if cleaned.startswith("W/"):
        cleaned = cleaned[2:].strip()
    cleaned = cleaned.strip('"').strip("'")
    if cleaned.startswith("rev-"):
        cleaned = cleaned[4:]
    try:
        val = int(cleaned)
        return True, (val if val >= 0 else None)
    except ValueError:
        return True, None


async def _apply_settings_update(
    payload: SettingsPatchRequest,
    request: Request,
    *,
    strict_require_revision: bool,
) -> Any:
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
    body_rev_explicit_null = (
        ("expected_revision" in payload.model_fields_set and payload.expected_revision is None)
        or ("revision" in payload.model_fields_set and payload.revision is None)
    )
    updates.pop("expected_revision", None)
    updates.pop("revision", None)

    expected_revision = payload.resolved_expected_revision()
    has_if_match, if_match_rev = _parse_if_match_revision(request)
    if expected_revision is None and has_if_match:
        expected_revision = if_match_rev

    strict_env = os.environ.get("COLAB_STRICT_OCC", "").strip().lower() in {"1", "true", "yes"}
    if expected_revision is None and (
        strict_require_revision or strict_env or body_rev_explicit_null or has_if_match
    ):
        return make_error_response(
            status_code=428,
            code="precondition_required",
            message="Settings update requires expected_revision (body or If-Match header)",
            request_id=request_id,
            details={"resource": "settings"},
        )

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
        updated = await state.repos.settings.patch(
            updates,
            expected_revision=expected_revision,
            require_revision=strict_require_revision or strict_env,
        )
    except PreconditionRequiredError as exc:
        return make_error_response(
            status_code=428,
            code="precondition_required",
            message=str(exc),
            request_id=request_id,
            details={"resource": "settings"},
        )
    except RevisionConflictError as exc:
        details: dict[str, Any] = {"expected": exc.expected, "actual": exc.actual}
        if exc.current is not None:
            details["current"] = exc.current
        return make_error_response(
            status_code=409,
            code="revision_conflict",
            message=str(exc),
            request_id=request_id,
            details=details,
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


@router.get("")
async def get_settings(request: Request) -> dict[str, Any]:
    state = request.app.state.app_state
    full = await state.get_settings_view()
    if not _is_admin(request):
        return {k: full[k] for k in _NON_ADMIN_SETTINGS_FIELDS if k in full}
    return full


@router.patch("")
async def patch_settings(payload: SettingsPatchRequest, request: Request) -> Any:
    return await _apply_settings_update(payload, request, strict_require_revision=True)


@router.put("")
async def put_settings(payload: SettingsPatchRequest, request: Request) -> Any:
    return await _apply_settings_update(payload, request, strict_require_revision=True)
