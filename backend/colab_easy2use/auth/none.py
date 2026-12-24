from __future__ import annotations

from fastapi import Request, WebSocket

from .base import Principal


class NoneAuthBackend:
    """Anonymous local administrator backend (safe only for loopback 127.0.0.1 binding)."""

    mode: str = "none"
    public_paths: tuple[str, ...] = ()
    can_logout: bool = False

    def __init__(self) -> None:
        self._principal = Principal(
            id="local",
            roles=frozenset({"admin"}),
            metadata={"via": "none"},
        )

    async def authenticate_http(self, request: Request) -> Principal | None:
        return self._principal

    async def authenticate_ws(self, websocket: WebSocket) -> Principal | None:
        return self._principal
