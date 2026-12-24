from __future__ import annotations

import ipaddress
import os
from typing import Iterable, Mapping

from fastapi import Request, WebSocket

from .base import Principal

IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


def _parse_trusted_proxies(raw: str | Iterable[str]) -> tuple[IPNetwork, ...]:
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",") if part.strip()]
    else:
        items = [str(part).strip() for part in raw if str(part).strip()]
    networks: list[IPNetwork] = []
    for item in items:
        networks.append(ipaddress.ip_network(item, strict=False))
    return tuple(networks)


def _parse_csv_set(raw: str | Iterable[str] | None) -> frozenset[str]:
    if raw is None:
        return frozenset()
    if isinstance(raw, str):
        return frozenset(part.strip() for part in raw.split(",") if part.strip())
    return frozenset(str(part).strip() for part in raw if str(part).strip())


def _extract_ip(host: str | None) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if not host:
        return None
    cleaned = host.strip()
    # Strip IPv6 zone identifier if present
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


class ForwardAuthBackend:
    """Trusts a reverse-proxy identity header ONLY when transport peer IP is in COLAB_TRUSTED_PROXIES.

    Applies least-privilege by default (`user` role) unless the identity is explicitly
    listed in `admin_users` / `COLAB_FORWARD_AUTH_ADMIN_USERS`, and defaults to stripping
    all cookies across the proxy boundary so reverse-proxy SSO cookies never leak upstream.
    """

    mode: str = "forward_auth"
    public_paths: tuple[str, ...] = ()
    can_logout: bool = False
    sensitive_cookies: tuple[str, ...] = ()
    default_deny_cookies: bool = True

    def __init__(
        self,
        header_name: str = "X-Forwarded-User",
        trusted_proxies: str | Iterable[str] = ("127.0.0.1/32", "::1/128"),
        *,
        admin_users: str | Iterable[str] | None = None,
        allowed_proxy_cookies: str | Iterable[str] | None = None,
    ) -> None:
        cleaned_header = (header_name or "X-Forwarded-User").strip()
        if not cleaned_header:
            raise ValueError("COLAB_FORWARD_AUTH_HEADER must be non-empty")
        self._header_name = cleaned_header.lower()
        self._trusted_networks = _parse_trusted_proxies(trusted_proxies)
        if not self._trusted_networks:
            raise ValueError("COLAB_TRUSTED_PROXIES must contain at least one valid CIDR")

        raw_admins = (
            os.environ.get("COLAB_FORWARD_AUTH_ADMIN_USERS", "")
            if admin_users is None
            else admin_users
        )
        self._admin_users = _parse_csv_set(raw_admins)

        raw_allowed_cookies = (
            os.environ.get("COLAB_PROXY_FORWARD_COOKIES")
            or os.environ.get("COLAB_PROXY_ALLOWED_COOKIES", "")
            if allowed_proxy_cookies is None
            else allowed_proxy_cookies
        )
        self.allowed_proxy_cookies: tuple[str, ...] = tuple(sorted(_parse_csv_set(raw_allowed_cookies)))

    @property
    def sensitive_headers(self) -> tuple[str, ...]:
        return (
            self._header_name,
            "x-forwarded-user",
            "x-forwarded-email",
            "x-forwarded-groups",
            "x-forwarded-for",
            "x-forwarded-host",
            "x-forwarded-proto",
            "x-real-ip",
            "remote-user",
            "forwarded",
        )

    def is_trusted_peer(self, host: str | None) -> bool:
        """Return True iff the raw transport peer IP belongs to COLAB_TRUSTED_PROXIES."""
        addr = _extract_ip(host)
        if addr is None:
            return False
        for network in self._trusted_networks:
            if addr.version == network.version and addr in network:
                return True
        return False

    def _is_trusted_peer(self, host: str | None) -> bool:
        return self.is_trusted_peer(host)

    def _lookup_header(self, headers: Mapping[str, str]) -> str | None:
        direct = headers.get(self._header_name)
        if direct is not None:
            return direct
        for key, value in headers.items():
            if key.lower() == self._header_name:
                return value
        return None

    def _authenticate(self, peer_host: str | None, headers: Mapping[str, str]) -> Principal | None:
        if not self.is_trusted_peer(peer_host):
            return None
        user_value = self._lookup_header(headers)
        if not user_value:
            return None
        cleaned_user = user_value.strip()
        if not cleaned_user or any(ch in cleaned_user for ch in ("\r", "\n", "\x00")):
            return None
        roles = (
            frozenset({"admin", "user"})
            if cleaned_user in self._admin_users
            else frozenset({"user"})
        )
        return Principal(
            id=cleaned_user,
            roles=roles,
            metadata={"via": "forward_auth", "peer": peer_host or ""},
        )

    async def authenticate_http(self, request: Request) -> Principal | None:
        peer = request.client.host if request.client else None
        return self._authenticate(peer, request.headers)

    async def authenticate_ws(self, websocket: WebSocket) -> Principal | None:
        peer = websocket.client.host if websocket.client else None
        return self._authenticate(peer, websocket.headers)
