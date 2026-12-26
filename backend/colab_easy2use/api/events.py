from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import StreamingResponse

from ..auth.base import Principal
from ..auth.middleware import make_error_response
from ..services.events import SSE_HEARTBEAT_INTERVAL_S

router = APIRouter(prefix="/api/v1", tags=["events"])

_PRIVATE_EVENT_PREFIXES = ("dataset.", "job.", "session.", "recipe.", "watchdog.", "quota.")


def _principal(request: Request) -> Principal | None:
    p = getattr(request.state, "principal", None)
    return p if isinstance(p, Principal) else None


def _is_admin(principal: Principal | None, state: Any | None = None) -> bool:
    if principal is None:
        return getattr(getattr(state, "config", None), "auth_mode", None) == "none"
    return principal.is_admin()


async def _owned_entity_ids(state: Any, owner_id: str) -> set[str]:
    owned: set[str] = set()
    datasets = await state.repos.datasets.list_all(limit=500, owner=owner_id)
    for ds in datasets:
        if ds.get("owner") == owner_id and ds.get("id"):
            owned.add(str(ds["id"]))
    jobs = await state.repos.batch_jobs.list_all(limit=500, owner=owner_id)
    for job in jobs:
        if job.get("owner") == owner_id and job.get("id"):
            owned.add(str(job["id"]))
    sessions = await state.repos.sessions.list_recent(limit=200, owner=owner_id)
    for sess in sessions:
        if sess.get("owner") == owner_id and sess.get("id"):
            owned.add(str(sess["id"]))
    return owned


async def _owned_entity_ids_for_events(
    state: Any,
    owner_id: str,
    events: list[dict[str, Any]],
) -> set[str]:
    candidate_ids: set[str] = set()
    for ev in events:
        payload = ev.get("payload")
        if isinstance(payload, dict) and payload.get("owner"):
            continue
        if ev.get("owner"):
            continue
        eid = ev.get("entity_id")
        if eid:
            candidate_ids.add(str(eid))

    if not candidate_ids:
        return set()

    owned: set[str] = set()
    for eid in candidate_ids:
        sess = await state.repos.sessions.get(eid, all_scopes=True)
        if sess is not None:
            if sess.get("owner") == owner_id:
                owned.add(eid)
            continue
        job = await state.repos.batch_jobs.get(eid, all_scopes=True)
        if job is not None:
            if job.get("owner") == owner_id:
                owned.add(eid)
            continue
        ds = await state.repos.datasets.get(eid)
        if ds is not None and ds.get("owner") == owner_id:
            owned.add(eid)
    return owned


def event_visible_to_user(
    event: dict[str, Any],
    *,
    owner_id: str,
    owned_entities: set[str],
) -> bool:
    """Strictly filter events so non-admin users never see another user's private records."""
    payload = event.get("payload")
    if isinstance(payload, dict) and payload.get("owner"):
        return str(payload["owner"]) == owner_id
    if event.get("owner"):
        return str(event["owner"]) == owner_id

    ev_type = str(event.get("type") or "")
    entity_id = event.get("entity_id")
    if entity_id:
        return str(entity_id) in owned_entities

    if any(ev_type.startswith(prefix) for prefix in _PRIVATE_EVENT_PREFIXES):
        return False
    return True


def _extract_sse_event_dict(chunk: str) -> dict[str, Any] | None:
    for line in chunk.splitlines():
        if line.startswith("data: "):
            try:
                parsed = json.loads(line[6:])
                return parsed if isinstance(parsed, dict) else None
            except Exception:
                return None
    return None


@router.get("/events")
async def list_events(
    request: Request,
    after: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
) -> Any:
    state = request.app.state.app_state
    principal = _principal(request)
    if principal is None and not _is_admin(principal, state):
        return make_error_response(
            status_code=401,
            code="unauthenticated",
            message="Authentication required",
            request_id=getattr(request.state, "request_id", "") or "",
        )
    owner_filter = None if _is_admin(principal, state) else principal.id  # type: ignore[union-attr]
    if after > 0:
        items = await state.events.replay(after_id=after, limit=limit, owner=owner_filter)
    else:
        items = await state.events.recent(limit=limit, owner=owner_filter)

    if owner_filter is not None:
        owned = await _owned_entity_ids_for_events(state, owner_filter, items)
        items = [
            ev
            for ev in items
            if event_visible_to_user(ev, owner_id=owner_filter, owned_entities=owned)
        ]
    return {
        "items": items,
        "watermark": await state.events.get_watermark(),
        "event_epoch": getattr(state.events, "event_epoch", ""),
    }


@router.get("/events/stream")
async def stream_events(
    request: Request,
    after: int = Query(default=0, ge=0),
) -> Any:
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
    owner_filter = None if is_admin else principal.id  # type: ignore[union-attr]
    conn_owner = principal.id if principal is not None else "local"
    session_jti = getattr(principal, "session_jti", None) if principal is not None else None

    header_last_id = request.headers.get("last-event-id") or request.headers.get("Last-Event-ID")
    after_id = after
    if header_last_id:
        try:
            after_id = max(after_id, int(header_last_id.strip()))
        except ValueError:
            pass

    async def event_generator():
        async for chunk in state.events.stream_sse(
            after_id=after_id,
            ping_interval_s=SSE_HEARTBEAT_INTERVAL_S,
            owner=owner_filter,
            is_admin=is_admin,
            connections=getattr(state, "connections", None),
            connection_owner=conn_owner,
            session_jti=session_jti,
        ):
            if await request.is_disconnected():
                break
            if (
                is_admin
                or chunk.startswith(":")
                or chunk.startswith("event: heartbeat")
                or chunk.startswith("event: resync_required")
            ):
                yield chunk
                continue
            ev = _extract_sse_event_dict(chunk)
            if ev is None:
                continue
            assert owner_filter is not None
            owned = await _owned_entity_ids_for_events(state, owner_filter, [ev])
            if event_visible_to_user(ev, owner_id=owner_filter, owned_entities=owned):
                yield chunk
            else:
                await asyncio.sleep(0)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )
