from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from fastapi import Request, Response, WebSocket


class AuthForbiddenError(Exception):
    """Raised by an AuthBackend when identity is verified but access is forbidden (403 / WS 4403)."""

    def __init__(self, message: str = "Access forbidden") -> None:
        super().__init__(message)
        self.message = message


@dataclass(frozen=True)
class Principal:
    """Authenticated identity attached to HTTP requests and WebSocket connections.

    Defaults to least-privilege `user` role; administrative privileges must be
    explicitly granted by the active AuthBackend.
    """

    id: str
    roles: frozenset[str] = frozenset({"user"})
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_admin(self) -> bool:
        return "admin" in self.roles

    def to_dict(
        self,
        mode: str,
        can_logout: bool = False,
        login_url: str | None = None,
    ) -> dict[str, Any]:
        return {
            "id": self.id,
            "roles": sorted(self.roles),
            "mode": mode,
            "can_logout": can_logout,
            "login_url": login_url,
        }


@runtime_checkable
class AuthBackend(Protocol):
    """Pluggable authentication backend contract.

    Optional extensions supported by the gateway:
    - `unauthenticated_redirect(request: Request) -> str | None`
    - `async def logout(request: Request, response: Response) -> None`
    - `sensitive_headers: tuple[str, ...]` (stripped before proxying to upstream tools)
    - `sensitive_cookies: tuple[str, ...]` (stripped before proxying to upstream tools)
    - `default_deny_cookies: bool` (strip all cookies unless in `allowed_proxy_cookies`)
    - `allowed_proxy_cookies: tuple[str, ...]`
    """

    mode: str
    public_paths: tuple[str, ...]
    can_logout: bool

    async def authenticate_http(self, request: Request) -> Principal | None:
        """Authenticate an HTTP request. Return Principal, None (401), or raise AuthForbiddenError (403)."""
        ...

    async def authenticate_ws(self, websocket: WebSocket) -> Principal | None:
        """Authenticate a WebSocket handshake BEFORE accept(). Return Principal, None (4401), or raise AuthForbiddenError (4403)."""
        ...
