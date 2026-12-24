from __future__ import annotations

import csv
import io
import json
from typing import Any, Literal

from fastapi import APIRouter, Query, Request
from fastapi.responses import Response

from ..auth.base import Principal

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

_EXPORT_SNAPSHOT_FIELDS: tuple[str, ...] = (
    "session_id",
    "sampled_at",
    "balance",
    "rate_per_hour",
    "delta",
)


def _principal(request: Request) -> Principal | None:
    p = getattr(request.state, "principal", None)
    return p if isinstance(p, Principal) else None


def _is_admin(principal: Principal | None) -> bool:
    return principal is None or principal.is_admin()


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
    if _is_admin(principal):
        return await state.build_analytics()

    assert principal is not None
    # Push owner filter into SQL before LIMIT (including SQL-joined cu_snapshots) and compute
    # avg_cu_per_job from attributed completed-job CU. Do NOT intersect SQL-scoped snapshots
    # against the truncated 200-session slice (which would drop valid recent snapshots for older sessions).
    data = await state.build_analytics(owner=principal.id)
    owned_sessions = [
        s for s in data.get("sessions", []) if s.get("owner") == principal.id
    ]
    return {
        **data,
        "sessions": owned_sessions,
    }


def _minimized_export_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Return an explicit minimized analytics schema stripping internal operational diagnostics."""
    return {
        "summary": data.get("summary", {}),
        "sessions": [
            {field: sess.get(field) for field in _EXPORT_SESSION_FIELDS}
            for sess in data.get("sessions", [])
        ],
        "snapshots": [
            {field: snap.get(field) for field in _EXPORT_SNAPSHOT_FIELDS}
            for snap in data.get("snapshots", [])
        ],
        "by_accelerator": data.get("by_accelerator", []),
    }


@router.get("")
async def get_analytics(request: Request) -> dict[str, Any]:
    state = request.app.state.app_state
    return await _scoped_analytics(state, _principal(request))


@router.get("/export")
async def export_analytics(
    request: Request,
    format: Literal["csv", "json"] = Query(default="csv"),
) -> Response:
    state = request.app.state.app_state
    data = await _scoped_analytics(state, _principal(request))
    minimized = _minimized_export_payload(data)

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
