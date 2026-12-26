from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request, Response, WebSocket

from .base import AUTH_PLUGIN_API_VERSION, LogoutResult, Principal, QuotaProfile


class NoneAuthBackend:
    """Anonymous local administrator backend (safe only for loopback 127.0.0.1 binding)."""

    mode: str = "none"
    plugin_api_version: str = AUTH_PLUGIN_API_VERSION
    public_paths: tuple[str, ...] = ()
    csrf_exempt_paths: tuple[str, ...] = ()
    can_logout: bool = False
    default_deny_cookies: bool = False
    allowed_proxy_cookies: tuple[str, ...] = ()
    sensitive_headers: tuple[str, ...] = ()
    sensitive_cookies: tuple[str, ...] = ()
    login_url: str | None = None

    def __init__(self) -> None:
        self._principal = Principal(
            id="local",
            roles=frozenset({"admin"}),
            auth_mode="none",
            display_name="Local Admin",
            metadata={"via": "none"},
        )

    async def authenticate_http(self, request: Request) -> Principal | None:
        return self._principal

    async def authenticate_ws(self, websocket: WebSocket) -> Principal | None:
        return self._principal

    async def is_principal_active(
        self, principal: Principal, request: Request | None = None
    ) -> bool:
        return True

    async def logout(self, request: Request, response: Response) -> LogoutResult:
        return LogoutResult(ok=True, session_revoked=False, redirect_url=None)

    def mount_routes(self, app: FastAPI) -> None:
        return None

    def resolve_login_url(self, request: Request) -> str | None:
        return None

    def resolve_admin_url(self, principal: Principal) -> str | None:
        return None

    def resolve_account_url(self, principal: Principal) -> str | None:
        return None

    async def get_quota_profile(self, principal_id: str) -> QuotaProfile | None:
        return None

    async def get_admin_badge_count(self, principal: Principal) -> int:
        return 0

    async def list_extra_presets(self, principal: Principal) -> list[dict[str, Any]]:
        return []

    async def health_check(self) -> dict[str, Any]:
        return {"ok": True, "mode": self.mode}

    async def startup(self, app_state: Any) -> None:
        return None

    async def shutdown(self) -> None:
        return None
