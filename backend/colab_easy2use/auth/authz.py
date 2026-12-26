"""Central PolicyEngine, minimal-PII serializer, ActiveConnectionRegistry, and unified session revocation."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import inspect
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import Request, Response, WebSocket

from .base import (
    AuthBackend,
    AuthForbiddenError,
    LogoutResult,
    Principal,
    QuotaProfile,
    is_safe_relative_path,
)

logger = logging.getLogger(__name__)

Action = Literal[
    "view_state",
    "use_compute",
    "stop_own_gpu",
    "stop_all_gpu",
    "manage_settings",
    "manage_members",
    "view_global_usage",
    "manage_datasets",
    "manage_jobs",
    "manage_quotas",
    "view_operations",
    "admin_fleet",
    "proxy_tool",
    "view_protection_health",
]

_ADMIN_ONLY_ACTIONS: frozenset[str] = frozenset(
    {
        "stop_all_gpu",
        "manage_settings",
        "manage_members",
        "manage_quotas",
        "admin_fleet",
        "view_protection_health",
    }
)


def compute_capabilities(
    principal: Principal,
    *,
    quota_profile: QuotaProfile | None = None,
    expose_account_balance: bool = False,
) -> dict[str, bool]:
    """Build Section 2.2 AuthCapabilities strictly from principal roles and quota projection."""
    is_admin = principal.is_admin()
    eff_quota = quota_profile if quota_profile is not None else principal.quota_profile
    if is_admin:
        use_compute = True if eff_quota is None else bool(eff_quota.compute_enabled)
    else:
        use_compute = bool(eff_quota.compute_enabled) if eff_quota is not None else False
    return {
        "use_compute": use_compute,
        "stop_all_gpu": is_admin,
        "manage_settings": is_admin,
        "manage_members": is_admin,
        "view_global_usage": is_admin or bool(expose_account_balance),
    }


def serialize_auth_user(
    principal: Principal,
    backend: Any,
    *,
    request: Request | None = None,
    quota_summary: dict[str, Any] | None = None,
    quota_profile: QuotaProfile | None = None,
    pending_admin_count: int | None = None,
    expose_account_balance: bool = False,
) -> dict[str, Any]:
    """Single canonical serializer for `/api/v1/auth/me` and `/api/v1/state['user']` (A8 minimal PII).

    NEVER emits `email`, `session_jti`, or raw `metadata`.
    Admin URL and pending badge count are emitted ONLY when `principal.is_admin()`.
    """
    mode = str(getattr(backend, "mode", None) or principal.auth_mode or "none")
    can_logout = bool(getattr(backend, "can_logout", False))

    raw_login_url: str | None = None
    resolve_login = getattr(backend, "resolve_login_url", None)
    if request is not None and callable(resolve_login):
        with contextlib.suppress(Exception):
            raw_login_url = resolve_login(request)
    if raw_login_url is None:
        raw_login_url = getattr(backend, "login_url", None)
    login_url = raw_login_url if is_safe_relative_path(raw_login_url) else None

    admin_url: str | None = None
    account_url: str | None = None
    if principal.is_admin():
        resolve_admin = getattr(backend, "resolve_admin_url", None)
        if callable(resolve_admin):
            with contextlib.suppress(Exception):
                cand = resolve_admin(principal)
                if is_safe_relative_path(cand):
                    admin_url = cand
    resolve_account = getattr(backend, "resolve_account_url", None)
    if callable(resolve_account):
        with contextlib.suppress(Exception):
            cand = resolve_account(principal)
            if is_safe_relative_path(cand):
                account_url = cand

    caps = compute_capabilities(
        principal,
        quota_profile=quota_profile,
        expose_account_balance=expose_account_balance,
    )

    payload: dict[str, Any] = {
        "id": principal.id,
        "roles": sorted(principal.roles),
        "mode": mode,
        "can_logout": can_logout,
        "login_url": login_url,
        "capabilities": caps,
    }
    if principal.display_name is not None:
        payload["display_name"] = principal.display_name
    if admin_url is not None:
        payload["admin_url"] = admin_url
    if account_url is not None:
        payload["account_url"] = account_url
    if pending_admin_count is not None and principal.is_admin():
        payload["pending_admin_count"] = max(0, int(pending_admin_count))
    if quota_summary is not None:
        payload["quota"] = dict(quota_summary)
    return payload


def strip_non_admin_state(
    state_payload: dict[str, Any],
    principal: Principal | None,
    *,
    expose_account_balance: bool = False,
    personal_quota: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Server-side redaction of global balance, derived hours, and foreign resources for non-admins (P0-07)."""
    if principal is None or principal.is_admin():
        out = copy.deepcopy(state_payload)
        if personal_quota is not None:
            out["quota"] = copy.deepcopy(personal_quota)
        return out

    out = copy.deepcopy(state_payload)
    owner_id = principal.id

    # Filter sessions and active_session strictly to this owner (never expose foreign or external sessions)
    raw_sessions = out.get("sessions") or []
    own_sessions = [
        s
        for s in raw_sessions
        if isinstance(s, dict)
        and str(s.get("owner") or "") == owner_id
        and not s.get("external_unmanaged")
    ]
    out["sessions"] = own_sessions
    own_active = [
        s for s in own_sessions if s.get("status") in ("STARTING", "RUNNING", "STOPPING", "CLEANUP_PENDING")
    ]
    out["active_session"] = own_active[0] if own_active else None

    # Scope tunnel status to owner
    tunnel = out.get("tunnel")
    if isinstance(tunnel, dict) and tunnel.get("owner") not in (None, owner_id):
        out["tunnel"] = {
            "alive": False,
            "session": None,
            "session_id": None,
            "owner": None,
            "generation": 0,
            "simulated": bool(tunnel.get("simulated", False)),
            "ports": {k: False for k in (tunnel.get("ports") or {})},
        }

    # Filter logs strictly to owner or unowned system notices
    raw_logs = out.get("logs") or []
    out["logs"] = [
        ev
        for ev in raw_logs
        if isinstance(ev, dict) and ev.get("owner") in (None, owner_id)
    ]

    if personal_quota is not None:
        out["quota"] = copy.deepcopy(personal_quota)
        if isinstance(out.get("user"), dict):
            out["user"]["quota"] = copy.deepcopy(personal_quota)

    if not expose_account_balance:
        # Strip global primary account balance, global usage, global caps, and derived balance hours!
        out["usage"] = None
        out["juicer"] = None

    return out


class PolicyEngine:
    """Centralized RBAC and resource-ownership authorization engine for all routes."""

    def __init__(self, *, expose_account_balance_to_users: bool = False) -> None:
        self.expose_account_balance_to_users = bool(expose_account_balance_to_users)

    def authorize(
        self,
        principal: Principal | None,
        action: Action,
        *,
        resource_owner: str | None = None,
        quota_profile: QuotaProfile | None = None,
    ) -> bool:
        if principal is None:
            return False
        if principal.is_admin():
            return True

        if action in _ADMIN_ONLY_ACTIONS:
            return False

        if action == "view_global_usage":
            return self.expose_account_balance_to_users

        if action == "view_state":
            return True

        if action == "use_compute":
            eff_quota = quota_profile if quota_profile is not None else principal.quota_profile
            return bool(eff_quota.compute_enabled) if eff_quota is not None else False

        if action in {
            "stop_own_gpu",
            "manage_datasets",
            "manage_jobs",
            "view_operations",
            "proxy_tool",
        }:
            if resource_owner is not None and str(resource_owner) != principal.id:
                return False
            return True

        return False

    def require(
        self,
        principal: Principal | None,
        action: Action,
        *,
        resource_owner: str | None = None,
        quota_profile: QuotaProfile | None = None,
        message: str | None = None,
    ) -> None:
        if not self.authorize(
            principal,
            action,
            resource_owner=resource_owner,
            quota_profile=quota_profile,
        ):
            raise AuthForbiddenError(
                message or f"Principal is not permitted to perform '{action}'",
                code="forbidden",
            )


CloseCallback = Callable[[int, str], Awaitable[None] | None]


@dataclass(frozen=True)
class _ConnHandle:
    handle_id: int
    owner: str
    jti: str | None
    kind: Literal["ws", "sse"]
    close_fn: CloseCallback


class ActiveConnectionRegistry:
    """Tracks live WebSocket and SSE connections for <=1s targeted JTI or full-owner teardown."""

    def __init__(self) -> None:
        self._seq: int = 0
        self._handles: dict[int, _ConnHandle] = {}
        self._by_owner: dict[str, set[int]] = {}
        self._by_jti: dict[str, set[int]] = {}

    @property
    def active_count(self) -> int:
        return len(self._handles)

    def register_ws(
        self,
        owner: str,
        websocket: WebSocket,
        *,
        jti: str | None = None,
    ) -> int:
        async def _close_ws(code: int, reason: str) -> None:
            with contextlib.suppress(Exception):
                await websocket.close(code=code, reason=reason)

        return self._register(owner=owner, jti=jti, kind="ws", close_fn=_close_ws)

    def register_sse(
        self,
        owner: str,
        close_fn: CloseCallback,
        *,
        jti: str | None = None,
    ) -> int:
        return self._register(owner=owner, jti=jti, kind="sse", close_fn=close_fn)

    def _register(
        self,
        *,
        owner: str,
        jti: str | None,
        kind: Literal["ws", "sse"],
        close_fn: CloseCallback,
    ) -> int:
        self._seq += 1
        hid = self._seq
        handle = _ConnHandle(
            handle_id=hid,
            owner=str(owner),
            jti=str(jti) if jti else None,
            kind=kind,
            close_fn=close_fn,
        )
        self._handles[hid] = handle
        self._by_owner.setdefault(handle.owner, set()).add(hid)
        if handle.jti is not None:
            self._by_jti.setdefault(handle.jti, set()).add(hid)
        return hid

    def unregister(self, handle_id: int) -> None:
        handle = self._handles.pop(handle_id, None)
        if handle is None:
            return
        owner_set = self._by_owner.get(handle.owner)
        if owner_set is not None:
            owner_set.discard(handle_id)
            if not owner_set:
                self._by_owner.pop(handle.owner, None)
        if handle.jti is not None:
            jti_set = self._by_jti.get(handle.jti)
            if jti_set is not None:
                jti_set.discard(handle_id)
                if not jti_set:
                    self._by_jti.pop(handle.jti, None)

    async def _close_handles(
        self,
        handle_ids: list[int],
        *,
        code: int,
        reason: str,
        timeout_s: float = 0.8,
    ) -> int:
        targets: list[_ConnHandle] = []
        for hid in handle_ids:
            handle = self._handles.get(hid)
            if handle is not None:
                self.unregister(hid)
                targets.append(handle)
        if not targets:
            return 0

        async def _invoke(h: _ConnHandle) -> None:
            res = h.close_fn(code, reason)
            if inspect.isawaitable(res):
                await res

        tasks = [asyncio.create_task(_invoke(h)) for h in targets]
        with contextlib.suppress(asyncio.TimeoutError, Exception):
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=timeout_s,
            )
        return len(targets)

    async def close_for_jti(
        self,
        jti: str | None,
        *,
        code: int = 4401,
        reason: str = "Session logged out",
    ) -> int:
        """Close ONLY connections bound to a single revoked cookie/session JTI (<=1s)."""
        if not jti:
            return 0
        hids = list(self._by_jti.get(str(jti), ()))
        return await self._close_handles(hids, code=code, reason=reason)

    async def close_for_owner(
        self,
        owner: str,
        *,
        code: int = 4403,
        reason: str = "Access revoked",
    ) -> int:
        """Close ALL live WS and SSE connections belonging to `owner` (<=1s)."""
        hids = list(self._by_owner.get(str(owner), ()))
        return await self._close_handles(hids, code=code, reason=reason)

    async def close_all(
        self,
        *,
        code: int = 1001,
        reason: str = "Server shutting down",
    ) -> int:
        hids = list(self._handles.keys())
        return await self._close_handles(hids, code=code, reason=reason)


async def revoke_current_session(
    backend: AuthBackend | Any,
    request: Request,
    response: Response,
    *,
    connections: ActiveConnectionRegistry | None = None,
    principal: Principal | None = None,
) -> LogoutResult:
    """Unified server-side logout helper shared by `/api/v1/auth/logout` and plugin `/auth/logout` (P0-03)."""
    resolved_principal = principal
    if resolved_principal is None:
        req_p = getattr(request.state, "principal", None)
        if isinstance(req_p, Principal):
            resolved_principal = req_p

    raw_result: Any = None
    logout_called = False
    logout_fn = getattr(backend, "logout", None)
    if callable(logout_fn):
        logout_called = True
        res = logout_fn(request, response)
        raw_result = await res if inspect.isawaitable(res) else res

    if isinstance(raw_result, LogoutResult):
        result = raw_result
    elif isinstance(raw_result, dict):
        raw_redir = raw_result.get("redirect_url")
        # BE-10 (§3.5): NEVER coerce missing `session_revoked` to True!
        result = LogoutResult(
            ok=bool(raw_result.get("ok", False)),
            session_revoked=bool(raw_result.get("session_revoked", False)),
            revoked_jti=(
                str(raw_result["revoked_jti"])
                if raw_result.get("revoked_jti")
                else (resolved_principal.session_jti if resolved_principal else None)
            ),
            redirect_url=raw_redir if is_safe_relative_path(raw_redir) else None,
            federated_supported=bool(raw_result.get("federated_supported", False)),
        )
    elif logout_called:
        login_url = getattr(backend, "login_url", None)
        result = LogoutResult(
            ok=False,
            session_revoked=False,
            revoked_jti=None,
            redirect_url=login_url if is_safe_relative_path(login_url) else None,
            federated_supported=False,
        )
    else:
        login_url = getattr(backend, "login_url", None)
        result = LogoutResult(
            ok=True,
            session_revoked=True,
            revoked_jti=resolved_principal.session_jti if resolved_principal else None,
            redirect_url=login_url if is_safe_relative_path(login_url) else None,
            federated_supported=False,
        )

    # Single-device logout: close ONLY connections bound to the revoked session JTI (never stop GPUs!)
    if connections is not None and result.revoked_jti:
        with contextlib.suppress(Exception):
            await connections.close_for_jti(result.revoked_jti, code=4401, reason="Logged out")

    return result
