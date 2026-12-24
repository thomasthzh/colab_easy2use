from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request

from ..auth.base import Principal
from .events import _owned_entity_ids_for_events, event_visible_to_user

router = APIRouter(prefix="/api/v1", tags=["overview"])


def _sanitize_public_usage_error(raw_error: str | None) -> str | None:
    if not raw_error:
        return None
    lower = raw_error.lower()
    if any(tok in lower for tok in ("traceback", "stderr", "http://", "https://", "bearer ", "token", "key")):
        return "Provider usage refresh temporarily unavailable."
    return raw_error[:200]


@router.get("/state")
async def get_state(
    request: Request,
    refresh: int = Query(default=0, ge=0, le=1),
) -> dict[str, Any]:
    state = request.app.state.app_state
    backend = state.auth_backend
    principal: Principal | None = getattr(request.state, "principal", None)
    user_info = (
        {
            "id": principal.id,
            "roles": sorted(principal.roles),
            "mode": getattr(backend, "mode", state.config.auth_mode),
            "can_logout": bool(getattr(backend, "can_logout", False)),
            "login_url": getattr(backend, "login_url", None),
        }
        if isinstance(principal, Principal)
        else {
            "id": "local",
            "roles": ["admin"],
            "mode": state.config.auth_mode,
            "can_logout": False,
            "login_url": None,
        }
    )
    snapshot = await state.build_cached_state(user=user_info, refresh=bool(refresh))

    # Sanitize raw provider refresh exceptions from public state usage block.
    usage_block = snapshot.get("usage")
    if isinstance(usage_block, dict) and usage_block.get("error"):
        usage_block = {**usage_block, "error": _sanitize_public_usage_error(str(usage_block["error"]))}
        snapshot = {**snapshot, "usage": usage_block}

    # Enforce strict owner-scoped visibility for non-admin users (push owner filter into SQL before LIMIT).
    if isinstance(principal, Principal) and not principal.is_admin():
        active_owned = await state.repos.sessions.list_active(
            provider_scope=state.config.provider_scope,
            owner=principal.id,
        )
        recent_owned = await state.repos.sessions.list_recent(
            limit=50,
            provider_scope=state.config.provider_scope,
            owner=principal.id,
        )
        # Union active owned sessions with recent owned sessions so a live GPU NEVER disappears
        # from `active_session` or `sessions` after 50+ newer stopped sessions!
        seen_ids: set[str] = set()
        owned_sessions: list[dict[str, Any]] = []
        for s in (*active_owned, *recent_owned):
            sid = str(s.get("id") or "")
            if sid and sid in seen_ids:
                continue
            if sid:
                seen_ids.add(sid)
            owned_sessions.append(s)

        managed_active_owned = [s for s in active_owned if not s.get("external_unmanaged")]
        active_session = (
            managed_active_owned[0]
            if managed_active_owned
            else (active_owned[0] if active_owned else None)
        )
        owner_logs = await state.events.recent(limit=50, owner=principal.id)
        owned_entities = await _owned_entity_ids_for_events(state, principal.id, owner_logs)
        filtered_logs = [
            ev
            for ev in owner_logs
            if event_visible_to_user(ev, owner_id=principal.id, owned_entities=owned_entities)
        ]

        running_owned = [s for s in owned_sessions if s.get("status") == "RUNNING"]
        telemetry_history = (
            state.telemetry.get_history(running_owned[0]["id"], limit=60)
            if running_owned
            else []
        )
        raw_tunnel = snapshot.get("tunnel") or {}
        tunnel_sid = raw_tunnel.get("session_id")
        owned_running_ids = {s.get("id") for s in running_owned if s.get("id")}
        if running_owned and (
            (tunnel_sid and tunnel_sid in owned_running_ids)
            or (not tunnel_sid and raw_tunnel.get("session") == running_owned[0].get("name"))
        ):
            scoped_tunnel = raw_tunnel
        else:
            raw_ports = dict(raw_tunnel.get("ports") or {})
            scoped_tunnel = {
                "alive": False,
                "session": None,
                "session_id": None,
                "ports": {
                    k: (v if k == "marimo" else False)
                    for k, v in raw_ports.items()
                },
            }

        scoped_queue = await state.scheduler.get_queue_summary(owner=principal.id)

        # Scope busy / busy_action strictly to caller's own transitioning sessions (never leak another user's session name!).
        owned_transitioning = [
            s for s in owned_sessions if s.get("status") in ("STARTING", "STOPPING")
        ]
        scoped_busy = bool(owned_transitioning)
        scoped_busy_action = (
            f"{owned_transitioning[0]['status'].lower()} {owned_transitioning[0]['name']}"
            if owned_transitioning
            else ""
        )

        snapshot = {
            **snapshot,
            "busy": scoped_busy,
            "busy_action": scoped_busy_action,
            "active_session": active_session,
            "sessions": owned_sessions,
            "telemetry_history": telemetry_history,
            "tunnel": scoped_tunnel,
            "queue": scoped_queue,
            "recipes": state.recipes.list_recipes(active_session=active_session),
            "logs": filtered_logs,
        }

    return snapshot
