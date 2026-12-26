from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from typing import Any, Callable, Iterable
from urllib.parse import urlparse

from fastapi import WebSocket, WebSocketDisconnect
from websockets.asyncio.client import connect as _ws_connect
from websockets.exceptions import ConnectionClosed, WebSocketException

from ..auth.base import AuthBackend, Principal
from ..auth.forward_auth import _extract_ip, _parse_trusted_proxies
from ..auth.middleware import authenticate_websocket
from .http import (
    ProxyTarget,
    build_upstream_path,
    collect_backend_sensitive_metadata,
    inject_marimo_ui_prefs_query,
    sanitize_proxy_subpath,
    strip_hop_by_hop_headers,
    validate_safe_host,
)

logger = logging.getLogger(__name__)
WS_ACTIVITY_MIN_INTERVAL_S: float = 2.0  # <= 0.5 writes/s/session
DEFAULT_WS_OPEN_TIMEOUT_S: float = 10.0


def _valid_ws_close_code(code: int | None) -> int:
    """Validate RFC 6455 close code before propagating across WebSocket bridge (BE-P1-05)."""
    if not isinstance(code, int):
        return 1000
    if code in {1000, 1001, 1002, 1003, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014}:
        return code
    if 3000 <= code <= 4999:
        return code
    return 1000


class _LoopbackOnlyWSConnect(_ws_connect):
    """WebSocket client locked to loopback upstream: never follows redirects."""

    def process_redirect(self, exc: Exception) -> Exception | str:
        return exc


def _canonical_http_origin(url_str: str) -> tuple[str, str, int] | None:
    parsed = urlparse((url_str or "").strip())
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    return (scheme, parsed.hostname.lower(), port)


def _effective_ws_http_scheme(
    websocket: WebSocket,
    trusted_proxies: tuple[str, ...],
) -> str:
    ws_scheme = (websocket.url.scheme or "ws").lower()
    expected = "https" if ws_scheme in {"wss", "https"} else "http"
    peer_host = websocket.client.host if websocket.client else None
    addr = _extract_ip(peer_host)
    if addr is not None:
        try:
            networks = _parse_trusted_proxies(trusted_proxies)
            if any(addr.version == net.version and addr in net for net in networks):
                fwd_proto = (websocket.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
                if fwd_proto in {"http", "https"}:
                    return fwd_proto
        except ValueError:
            pass
    return expected


def is_allowed_ws_origin(
    origin: str | None,
    *,
    host_header: str | None,
    expected_scheme: str | None = None,
    allowed_origins: Iterable[str] = (),
) -> bool:
    """Validate browser Origin strictly against canonical (scheme, host, port); reject empty Origin (4403)."""
    if not origin or not origin.strip():
        return False
    origin_canon = _canonical_http_origin(origin)
    if origin_canon is None:
        return False

    for allowed in allowed_origins:
        allowed_canon = _canonical_http_origin(str(allowed))
        if allowed_canon is not None and allowed_canon == origin_canon:
            return True

    if host_header:
        host_norm = host_header.strip()
        if expected_scheme in {"http", "https"}:
            expected_canon = _canonical_http_origin(f"{expected_scheme}://{host_norm}")
            if expected_canon is not None and origin_canon == expected_canon:
                return True
        else:
            for sch in ("http", "https"):
                expected_canon = _canonical_http_origin(f"{sch}://{host_norm}")
                if expected_canon is not None and origin_canon == expected_canon:
                    return True

    return False


async def proxy_websocket_connection(
    websocket: WebSocket,
    target: ProxyTarget,
    subpath: str,
    auth_backend: AuthBackend,
    *,
    principal: Principal | None = None,
    allowed_origins: Iterable[str] = (),
    trusted_proxies: tuple[str, ...] = ("127.0.0.1/32", "::1/128"),
    verify_binding: Callable[[], bool] | None = None,
    on_activity: Callable[[str], None] | None = None,
    connections: Any | None = None,
    activity_min_interval_s: float = WS_ACTIVITY_MIN_INTERVAL_S,
) -> None:
    """Authenticate BEFORE accept(), reject missing/untrusted Origin (4403), verify binding before/after dial,
    register with ActiveConnectionRegistry for <=1s teardown, and coalesce ONLY client-originated activity."""
    if principal is None:
        principal = await authenticate_websocket(websocket, auth_backend)
        if principal is None:
            return

    if verify_binding is not None and not verify_binding():
        await websocket.close(code=4403, reason="Tunnel binding changed")
        return

    origin = websocket.headers.get("origin")
    host_header = websocket.headers.get("host")
    expected_scheme = _effective_ws_http_scheme(websocket, trusted_proxies)
    if not is_allowed_ws_origin(
        origin,
        host_header=host_header,
        expected_scheme=expected_scheme,
        allowed_origins=allowed_origins,
    ):
        await websocket.close(code=4403, reason="Forbidden origin")
        return

    raw_path = websocket.scope.get("raw_path")
    try:
        sanitized = sanitize_proxy_subpath(subpath, raw_path=raw_path)
    except ValueError:
        await websocket.close(code=4400, reason="Invalid proxy path")
        return

    upstream_path = build_upstream_path(target, sanitized)
    query = websocket.url.query
    if target.key == "marimo":
        query = inject_marimo_ui_prefs_query(query, websocket.cookies, include_nested_query_params=True)
    upstream_url = f"ws://127.0.0.1:{target.port}{upstream_path}"
    if query:
        upstream_url = f"{upstream_url}?{query}"

    extra_hdrs, extra_cookies, default_deny_cookies, allowed_cookies = (
        collect_backend_sensitive_metadata(auth_backend)
    )
    fwd_headers = strip_hop_by_hop_headers(
        websocket.headers,
        is_request=True,
        extra_sensitive_headers=extra_hdrs,
        extra_sensitive_cookies=extra_cookies,
        default_deny_cookies=default_deny_cookies,
        allowed_cookies=allowed_cookies,
    )
    for ws_hdr in list(fwd_headers):
        if ws_hdr.lower().startswith("sec-websocket-"):
            fwd_headers.pop(ws_hdr, None)
    fwd_headers["X-Forwarded-Prefix"] = f"/{target.key}"
    fwd_headers["X-Forwarded-Proto"] = expected_scheme
    safe_host = validate_safe_host(host_header)
    if safe_host:
        fwd_headers["X-Forwarded-Host"] = safe_host

    requested_subprotocols = [
        proto.strip()
        for proto in (websocket.headers.get("sec-websocket-protocol") or "").split(",")
        if proto.strip()
    ]

    open_timeout_s = DEFAULT_WS_OPEN_TIMEOUT_S
    app_state_obj = getattr(getattr(getattr(websocket, "app", None), "state", None), "app_state", None)
    cfg = getattr(app_state_obj, "config", None)
    if cfg is not None and getattr(cfg, "ws_open_timeout_s", None) is not None:
        open_timeout_s = max(1.0, float(cfg.ws_open_timeout_s))
    else:
        raw_env = (os.environ.get("COLAB_WS_OPEN_TIMEOUT_S") or "").strip()
        if raw_env:
            with contextlib.suppress(ValueError):
                open_timeout_s = max(1.0, float(raw_env))

    try:
        upstream_cm = _LoopbackOnlyWSConnect(
            upstream_url,
            additional_headers=fwd_headers,
            subprotocols=requested_subprotocols or None,
            proxy=None,
            host="127.0.0.1",
            port=target.port,
            open_timeout=open_timeout_s,
            ping_interval=20,
            ping_timeout=20,
            close_timeout=5,
            max_size=16 * 1024 * 1024,
        )
        upstream_ws = await upstream_cm.__aenter__()
    except (OSError, TimeoutError, WebSocketException, ValueError) as exc:
        logger.warning(
            "WebSocket upstream connect failed for tool=%s err=%s",
            target.key,
            type(exc).__name__,
        )
        await websocket.close(code=1013, reason="Upstream service unavailable")
        return

    conn_handle_id: int | None = None
    close_code_out: int = 1000
    close_reason_out: str = ""
    try:
        if verify_binding is not None and not verify_binding():
            close_code_out = 4403
            close_reason_out = "Tunnel binding changed"
            await websocket.close(code=4403, reason=close_reason_out)
            return
        await websocket.accept(subprotocol=getattr(upstream_ws, "subprotocol", None))
        # NOTE: Do NOT call on_activity() on accept() or upstream pushes (prevents idle watchdog bypass!).
        if connections is not None and hasattr(connections, "register_ws"):
            conn_handle_id = connections.register_ws(
                principal.id,
                websocket,
                jti=getattr(principal, "session_jti", None),
            )

        last_activity_mono = 0.0
        min_interval = max(0.0, float(activity_min_interval_s))

        def _record_coalesced_client_activity() -> None:
            nonlocal last_activity_mono
            if on_activity is None:
                return
            now_mono = time.monotonic()
            if (now_mono - last_activity_mono) >= min_interval:
                last_activity_mono = now_mono
                on_activity(f"ws:{target.key}")

        async def client_to_upstream() -> None:
            nonlocal close_code_out, close_reason_out
            try:
                while True:
                    msg = await websocket.receive()
                    msg_type = msg.get("type")
                    if msg_type == "websocket.disconnect":
                        close_code_out = _valid_ws_close_code(msg.get("code"))
                        break
                    if verify_binding is not None and not verify_binding():
                        close_code_out = 4403
                        close_reason_out = "Tunnel binding changed"
                        await websocket.close(code=4403, reason=close_reason_out)
                        break
                    _record_coalesced_client_activity()
                    if msg.get("text") is not None:
                        await upstream_ws.send(msg["text"])
                    elif msg.get("bytes") is not None:
                        await upstream_ws.send(msg["bytes"])
            except WebSocketDisconnect as exc:
                close_code_out = _valid_ws_close_code(getattr(exc, "code", None))
            except ConnectionClosed as exc:
                close_code_out = _valid_ws_close_code(getattr(exc, "code", None))
                close_reason_out = str(getattr(exc, "reason", "") or "")[:100]

        async def upstream_to_client() -> None:
            nonlocal close_code_out, close_reason_out
            try:
                async for payload in upstream_ws:
                    if verify_binding is not None and not verify_binding():
                        close_code_out = 4403
                        close_reason_out = "Tunnel binding changed"
                        await websocket.close(code=4403, reason=close_reason_out)
                        break
                    # Strictly NO on_activity() on upstream pushes!
                    if isinstance(payload, bytes):
                        await websocket.send_bytes(payload)
                    else:
                        await websocket.send_text(str(payload))
                raw_code = getattr(upstream_ws, "close_code", None)
                if raw_code is not None:
                    close_code_out = _valid_ws_close_code(raw_code)
                    close_reason_out = str(getattr(upstream_ws, "close_reason", "") or "")[:100]
            except WebSocketDisconnect as exc:
                close_code_out = _valid_ws_close_code(getattr(exc, "code", None))
            except ConnectionClosed as exc:
                close_code_out = _valid_ws_close_code(getattr(exc, "code", None))
                close_reason_out = str(getattr(exc, "reason", "") or "")[:100]

        task_c2u = asyncio.create_task(client_to_upstream())
        task_u2c = asyncio.create_task(upstream_to_client())
        done, pending = await asyncio.wait(
            {task_c2u, task_u2c},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            if not task.cancelled():
                with contextlib.suppress(Exception):
                    task.exception()
    finally:
        if connections is not None and conn_handle_id is not None:
            connections.unregister(conn_handle_id)
        with contextlib.suppress(Exception):
            await asyncio.shield(upstream_cm.__aexit__(None, None, None))
        with contextlib.suppress(Exception):
            await websocket.close(code=_valid_ws_close_code(close_code_out), reason=close_reason_out)
