from __future__ import annotations

import csv
import io
import json
from typing import Any, Literal

from fastapi import APIRouter, Query, Request
from fastapi.responses import Response

from ..auth.base import Principal
from ..auth.middleware import make_error_response

router = APIRouter(prefix="/api/v1/analytics", tags=["analytics"])

_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

_EXPORT_SESSION_FIELDS: tuple[str, ...] = (
    "id",
    "name",
    "accelerator",
    "status",
    "created_at",
    "started_at",
    "stopped_at",
    "cu_used",
    "rate_per_hour",
    "stop_reason",
)

_EXPORT_SNAPSHOT_FIELDS_ADMIN: tuple[str, ...] = (
    "session_id",
    "sampled_at",
    "balance",
    "rate_per_hour",
    "delta",
)

# Non-admin snapshot export strictly strips primary account `balance` (P0-07)!
_EXPORT_SNAPSHOT_FIELDS_MEMBER: tuple[str, ...] = (
    "session_id",
    "sampled_at",
    "rate_per_hour",
    "delta",
)


def _principal(request: Request) -> Principal | None:
    p = getattr(request.state, "principal", None)
    return p if isinstance(p, Principal) else None


def _is_admin(principal: Principal | None, state: Any | None = None) -> bool:
    if principal is None:
        return getattr(getattr(state, "config", None), "auth_mode", None) == "none"
    return principal.is_admin()


def _can_view_global_balance(state: Any, principal: Principal | None) -> bool:
    if _is_admin(principal, state):
        return True
    return bool(getattr(state.config, "expose_account_balance_to_users", False))


def _sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection (CSV/DDE injection) on string cells."""
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return value
    text = str(value)
    if text and text[0] in _CSV_FORMULA_PREFIXES:
        return "'" + text
    return text


async def _scoped_analytics(state: Any, principal: Principal | None) -> dict[str, Any]:
    if _is_admin(principal, state):
        data = await state.build_analytics()
        return {**data, "global_usage_redacted": False}

    assert principal is not None
    data = await state.build_analytics(owner=principal.id)
    owned_sessions = [
        s for s in data.get("sessions", []) if s.get("owner") == principal.id
    ]
    expose_global = _can_view_global_balance(state, principal)
    snapshots = list(data.get("snapshots", []))
    if not expose_global:
        # Strip global primary account balance from every snapshot returned to non-admins!
        snapshots = [
            {k: v for k, v in snap.items() if k != "balance"}
            for snap in snapshots
            if isinstance(snap, dict)
        ]
    return {
        **data,
        "sessions": owned_sessions,
        "snapshots": snapshots,
        "global_usage_redacted": not expose_global,
    }


def _minimized_export_payload(data: dict[str, Any], *, include_balance: bool) -> dict[str, Any]:
    """Return an explicit minimized analytics schema stripping internal operational diagnostics & non-admin balance."""
    snap_fields = _EXPORT_SNAPSHOT_FIELDS_ADMIN if include_balance else _EXPORT_SNAPSHOT_FIELDS_MEMBER
    return {
        "summary": data.get("summary", {}),
        "sessions": [
            {field: sess.get(field) for field in _EXPORT_SESSION_FIELDS}
            for sess in data.get("sessions", [])
        ],
        "snapshots": [
            {field: snap.get(field) for field in snap_fields}
            for snap in data.get("snapshots", [])
        ],
        "by_accelerator": data.get("by_accelerator", []),
        "global_usage_redacted": not include_balance,
    }


@router.get("")
async def get_analytics(request: Request) -> Any:
    state = request.app.state.app_state
    principal = _principal(request)
    if principal is None and not _is_admin(principal, state):
        return make_error_response(
            status_code=401,
            code="unauthenticated",
            message="Authentication required",
            request_id=getattr(request.state, "request_id", "") or "",
        )
    return await _scoped_analytics(state, principal)


@router.get("/export")
async def export_analytics(
    request: Request,
    format: Literal["csv", "json"] = Query(default="csv"),
) -> Response:
    state = request.app.state.app_state
    principal = _principal(request)
    if principal is None and not _is_admin(principal, state):
        return make_error_response(
            status_code=401,
            code="unauthenticated",
            message="Authentication required",
            request_id=getattr(request.state, "request_id", "") or "",
        )
    data = await _scoped_analytics(state, principal)
    include_balance = _can_view_global_balance(state, principal)
    minimized = _minimized_export_payload(data, include_balance=include_balance)

    if format == "json":
        payload = json.dumps(minimized, ensure_ascii=False, indent=2, default=str)
        return Response(
            content=payload,
            media_type="application/json; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="colab_easy2use_ledger.json"',
            },
        )

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(_EXPORT_SESSION_FIELDS))
    writer.writeheader()
    for sess in minimized["sessions"]:
        writer.writerow(
            {key: _sanitize_csv_cell(sess.get(key, "")) for key in _EXPORT_SESSION_FIELDS}
        )

    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="colab_easy2use_ledger.csv"',
        },
    )
