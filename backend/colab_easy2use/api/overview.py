from __future__ import annotations

import inspect
from typing import Any

from fastapi import APIRouter, Query, Request

from .. import __version__
from ..auth.authz import serialize_auth_user, strip_non_admin_state
from ..auth.base import Principal
from ..config import DEFAULT_STOP_BUFFER_SECONDS
from .events import _owned_entity_ids_for_events, event_visible_to_user
from .quotas import build_personal_quota_summary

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
    expose_balance = bool(getattr(state.config, "expose_account_balance_to_users", False))

    if isinstance(principal, Principal):
        pending_admin_count: int | None = None
        if principal.is_admin():
            badge_fn = getattr(backend, "get_admin_badge_count", None)
            if callable(badge_fn):
                try:
                    res = badge_fn(principal)
                    pending_admin_count = int(await res if inspect.isawaitable(res) else res)
                except Exception:
                    pending_admin_count = None
        personal_quota = await build_personal_quota_summary(state, principal.id, principal=principal)
        quota_profile = await state.repos.user_quotas.get_profile(principal.id) or principal.quota_profile
        user_info = serialize_auth_user(
            principal,
            backend,
            request=request,
            quota_summary=personal_quota,
            quota_profile=quota_profile,
            pending_admin_count=pending_admin_count,
            expose_account_balance=expose_balance,
        )
    else:
        local_principal = Principal(id="local", roles=frozenset({"admin"}), auth_mode=state.config.auth_mode)
        personal_quota = await build_personal_quota_summary(state, "local", principal=local_principal)
        user_info = serialize_auth_user(
            local_principal,
            backend,
            request=request,
            quota_summary=personal_quota,
            expose_account_balance=True,
        )

    snapshot = await state.build_cached_state(
        user=user_info,
        refresh=bool(refresh),
    )

    # Sanitize raw provider refresh exceptions from public state usage block.
    usage_block = snapshot.get("usage")
    if isinstance(usage_block, dict) and usage_block.get("error"):
        usage_block = {**usage_block, "error": _sanitize_public_usage_error(str(usage_block["error"]))}
        snapshot = {**snapshot, "usage": usage_block}

    # Include current event watermark, string event_epoch, stop_buffer_seconds & zero-PII slot_status
    active_managed_all = await state.repos.sessions.list_active(
        provider_scope=state.config.provider_scope,
        include_external=False,
    )
    max_concurrent = max(1, int(getattr(state.config, "max_concurrent_sessions", 1)))
    active_all_count = len(active_managed_all)
    event_epoch_raw = getattr(state.events, "event_epoch", None)
    event_epoch_str = str(event_epoch_raw) if event_epoch_raw else None
    stop_buf_s = int(getattr(state.config, "stop_buffer_seconds", DEFAULT_STOP_BUFFER_SECONDS))

    if isinstance(principal, Principal) and not principal.is_admin():
        own_active_count = sum(
            1 for s in active_managed_all if str(s.get("owner") or "") == principal.id
        )
        other_active_count = max(0, active_all_count - own_active_count)
    else:
        own_active_count = active_all_count
        other_active_count = 0

    slot_status: dict[str, Any] = {
        "max_concurrent_sessions": max_concurrent,
        "active_count": active_all_count,
        "available_slots": max(0, max_concurrent - active_all_count),
        "occupied_by_self": own_active_count > 0,
        "occupied_by_other": other_active_count > 0,
        "at_capacity": active_all_count >= max_concurrent,
    }

    lock_state = (
        await state.sessions.get_emergency_lock_state()
        if callable(getattr(state.sessions, "get_emergency_lock_state", None))
        else {"emergency_stop_locked": False, "drain_verified": True, "lock_revision": 0}
    )

    snapshot = {
        **snapshot,
        "version": __version__,
        "event_watermark": await state.events.get_watermark(),
        "event_epoch": event_epoch_str,
        "stop_buffer_seconds": stop_buf_s,
        "slot_status": slot_status,
        "deployment_role": getattr(state.config, "deployment_role", "active"),
    }
    if not (isinstance(principal, Principal) and not principal.is_admin()):
        snapshot["emergency_stop_locked"] = bool(lock_state.get("emergency_stop_locked", False))
        snapshot["drain_verified"] = bool(lock_state.get("drain_verified", True))
        snapshot["lock_revision"] = int(lock_state.get("lock_revision", 0))

    # Enforce strict owner-scoped visibility AND global balance/usage redaction for non-admin users.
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
        raw_tunnel = state.tunnels.get_status(
            session_id=running_owned[0]["id"] if running_owned else None
        )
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
                "owner": None,
                "ports": {
                    k: (v if k == "marimo" else False)
                    for k, v in raw_ports.items()
                },
            }

        scoped_queue = await state.scheduler.get_queue_summary(owner=principal.id)

        owned_transitioning = [
            s for s in owned_sessions if s.get("status") in ("STARTING", "STOPPING")
        ]
        scoped_busy = bool(owned_transitioning)
        scoped_busy_action = (
            f"{owned_transitioning[0]['status'].lower()} {owned_transitioning[0]['name']}"
            if owned_transitioning
            else ""
        )

        owned_tunnels_by_session: dict[str, Any] = {
            str(s["id"]): state.tunnels.get_status(session_id=str(s["id"]))
            for s in managed_active_owned
            if s.get("id")
        }

        snapshot = {
            **snapshot,
            "busy": scoped_busy,
            "busy_action": scoped_busy_action,
            "active_session": active_session,
            "active_sessions": managed_active_owned,
            "sessions": owned_sessions,
            "telemetry_history": telemetry_history,
            "tunnel": scoped_tunnel,
            "tunnels_by_session": owned_tunnels_by_session,
            "queue": scoped_queue,
            "recipes": state.recipes.list_recipes(active_session=active_session),
            "logs": filtered_logs,
        }
        snapshot = strip_non_admin_state(
            snapshot,
            principal,
            expose_account_balance=expose_balance,
            personal_quota=personal_quota,
        )
        # Admin-only emergency stop lock diagnostics (strictly omitted for non-admins)
        for _lock_k in ("emergency_stop_locked", "drain_verified", "lock_revision"):
            snapshot.pop(_lock_k, None)
    else:
        snapshot["active_sessions"] = active_managed_all
        snapshot["tunnels_by_session"] = {
            str(s["id"]): state.tunnels.get_status(session_id=str(s["id"]))
            for s in active_managed_all
            if s.get("id")
        }
        snapshot["quota"] = personal_quota

    return snapshot
