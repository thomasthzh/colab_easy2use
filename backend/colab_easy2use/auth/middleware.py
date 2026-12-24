from __future__ import annotations

import os
import uuid
from typing import Iterable
from urllib.parse import urlparse

from fastapi import Request, WebSocket
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response
from starlette.types import ASGIApp

from .base import AuthBackend, AuthForbiddenError, Principal
from .forward_auth import _extract_ip, _parse_trusted_proxies

CORE_PUBLIC_PATHS: tuple[str, ...] = (
    "/api/v1/health/live",
    "/api/v1/auth/login",
    "/api/v1/auth/logout",
)

_MUTATING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_PROXY_TOOL_PREFIXES: tuple[str, ...] = ("/marimo", "/llama", "/comfy", "/webui", "/files", "/tb")


def _is_api_on_tool_proxy_host(request: Request) -> bool:
    """Block ALL /api/* requests arriving on the configured COLAB_TOOL_PROXY_ORIGIN host."""
    if not request.url.path.startswith("/api/"):
        return False
    raw_tool_origin = os.environ.get("COLAB_TOOL_PROXY_ORIGIN", "").strip()
    if not raw_tool_origin:
        return False
    parsed = urlparse(raw_tool_origin)
    if not parsed.netloc:
        return False
    req_host = (request.headers.get("host") or "").strip().lower()
    return bool(req_host) and req_host == parsed.netloc.lower()


def _is_proxied_tool_referer(request: Request) -> bool:
    """Detect API requests initiated from a proxied upstream tool page (single-origin isolation)."""
    if not request.url.path.startswith("/api/"):
        return False
    referer = (request.headers.get("referer") or "").strip()
    if not referer:
        return False
    parsed = urlparse(referer)
    ref_path = parsed.path or ""
    return any(
        ref_path == prefix or ref_path.startswith(prefix + "/")
        for prefix in _PROXY_TOOL_PREFIXES
    )


def _canonical_origin(url_str: str) -> tuple[str, str, int] | None:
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


def _request_effective_scheme(request: Request, trusted_proxies: tuple[str, ...]) -> str:
    scheme = request.url.scheme.lower()
    peer_host = request.client.host if request.client else None
    addr = _extract_ip(peer_host)
    if addr is not None:
        try:
            networks = _parse_trusted_proxies(trusted_proxies)
            if any(addr.version == net.version and addr in net for net in networks):
                fwd_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
                if fwd_proto in {"http", "https"}:
                    return fwd_proto
        except ValueError:
            pass
    return scheme if scheme in {"http", "https"} else "http"


def is_trusted_mutation_origin(
    request: Request,
    *,
    allowed_origins: Iterable[str] = (),
    trusted_proxies: tuple[str, ...] = ("127.0.0.1/32", "::1/128"),
) -> bool:
    """Enforce CSRF / trusted-origin checks on browser state-changing HTTP mutations."""
    if request.method.upper() not in _MUTATING_METHODS:
        return True

    origin = request.headers.get("origin")
    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()

    allowed_canonical = {
        c for raw in allowed_origins if (c := _canonical_origin(str(raw))) is not None
    }

    if origin:
        origin_canon = _canonical_origin(origin)
        if origin_canon is None:
            return False
        if origin_canon in allowed_canonical:
            return True
        host = (request.headers.get("host") or "").strip()
        if host:
            eff_scheme = _request_effective_scheme(request, trusted_proxies)
            expected_canon = _canonical_origin(f"{eff_scheme}://{host}")
            if expected_canon is not None and origin_canon == expected_canon:
                return True
        return False

    if sec_fetch_site == "cross-site":
        return False

    return True


def is_public_path(path: str, extra_public_paths: Iterable[str] = ()) -> bool:
    if not path or not path.startswith("/") or "\\" in path or "\x00" in path or "//" in path:
        return False
    if ".." in path.split("/"):
        return False

    for pattern in (*CORE_PUBLIC_PATHS, *extra_public_paths):
        if not isinstance(pattern, str) or not pattern or not pattern.startswith("/"):
            continue
        if pattern == "/" or "*" in pattern:
            # Unrestricted root or wildcards are never permitted as public allowlist entries.
            continue
        if pattern.endswith("/"):
            if path == pattern[:-1] or path.startswith(pattern):
                return True
        elif path == pattern:
            return True
    return False


def make_error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    details: dict | None = None,
) -> JSONResponse:
    response = JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "details": details or {},
            },
            "request_id": request_id,
        },
    )
    response.headers["X-Request-ID"] = request_id
    return response


class ToolOriginIsolationMiddleware(BaseHTTPMiddleware):
    """Outermost middleware blocking ALL /api/* requests (including CORS OPTIONS preflights)
    arriving on the dedicated COLAB_TOOL_PROXY_ORIGIN host."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if _is_api_on_tool_proxy_host(request):
            request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
            return make_error_response(
                status_code=403,
                code="proxy_origin_isolated",
                message="Gateway API is disabled on the isolated tool proxy origin",
                request_id=request_id,
            )
        return await call_next(request)


class AuthMiddleware(BaseHTTPMiddleware):
    """Enforces pluggable AuthBackend and CSRF origin boundary on HTTP routes."""

    def __init__(self, app: ASGIApp, auth_backend: AuthBackend) -> None:
        super().__init__(app)
        self._auth_backend = auth_backend

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        request.state.principal = None

        app_state = getattr(request.app.state, "app_state", None)
        cfg = getattr(app_state, "config", None)
        allowed_origins = getattr(cfg, "cors_origins", ()) or ()
        trusted_proxies = getattr(cfg, "trusted_proxies", ("127.0.0.1/32", "::1/128"))

        # Block ALL /api/* requests arriving on the dedicated COLAB_TOOL_PROXY_ORIGIN host.
        if _is_api_on_tool_proxy_host(request):
            return make_error_response(
                status_code=403,
                code="proxy_origin_isolated",
                message="Gateway API is disabled on the isolated tool proxy origin",
                request_id=request_id,
            )

        # Block browser API requests originating from proxied upstream tool paths.
        if _is_proxied_tool_referer(request):
            return make_error_response(
                status_code=403,
                code="proxy_origin_isolated",
                message="Gateway API access from proxied tool pages is blocked",
                request_id=request_id,
            )

        # Enforce CSRF trusted-origin boundary on browser state-changing requests.
        if not is_trusted_mutation_origin(
            request,
            allowed_origins=allowed_origins,
            trusted_proxies=trusted_proxies,
        ):
            return make_error_response(
                status_code=403,
                code="csrf_origin_rejected",
                message="Cross-origin state-changing request rejected",
                request_id=request_id,
            )

        backend: AuthBackend = getattr(request.app.state, "auth_backend", self._auth_backend)
        raw_public = getattr(backend, "public_paths", ())
        public_paths = raw_public if isinstance(raw_public, tuple) else ()

        if is_public_path(request.url.path, public_paths):
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            return response

        try:
            principal = await backend.authenticate_http(request)
        except AuthForbiddenError as exc:
            return make_error_response(
                status_code=403,
                code="forbidden",
                message=exc.message,
                request_id=request_id,
            )

        # Strictly require a genuine Principal instance (fail closed on any malformed backend result).
        if not isinstance(principal, Principal):
            redirect_fn = getattr(backend, "unauthenticated_redirect", None)
            if principal is None and callable(redirect_fn):
                redirect_url = redirect_fn(request)
                if isinstance(redirect_url, str) and redirect_url.startswith("/"):
                    resp = RedirectResponse(url=redirect_url, status_code=302)
                    resp.headers["X-Request-ID"] = request_id
                    return resp
            return make_error_response(
                status_code=401,
                code="unauthenticated",
                message="Authentication required",
                request_id=request_id,
                details={
                    "auth_mode": getattr(backend, "mode", "unknown"),
                    "login_url": getattr(backend, "login_url", None),
                },
            )

        request.state.principal = principal
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response


async def authenticate_websocket(websocket: WebSocket, auth_backend: AuthBackend) -> Principal | None:
    """Authenticate a WebSocket BEFORE calling websocket.accept().

    On failure or malformed principal, closes the socket with 4401 (unauthenticated)
    or 4403 (forbidden) without accepting the upgrade and returns None.
    """
    try:
        principal = await auth_backend.authenticate_ws(websocket)
    except AuthForbiddenError:
        await websocket.close(code=4403, reason="Forbidden")
        return None

    if not isinstance(principal, Principal):
        await websocket.close(code=4401, reason="Unauthenticated")
        return None

    websocket.state.principal = principal
    return principal
