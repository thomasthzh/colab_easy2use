from __future__ import annotations

import inspect
import os
import uuid
from functools import lru_cache
from typing import Any, Iterable
from urllib.parse import quote, urlparse

from fastapi import Request, WebSocket
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

from .base import AuthBackend, AuthForbiddenError, Principal, is_safe_relative_path
from .forward_auth import _extract_ip, _parse_trusted_proxies

CORE_PUBLIC_PATHS: tuple[str, ...] = (
    "/api/v1/health/live",
    "/health/live",
    "/health/ready",
    "/api/v1/auth/login",
    "/api/v1/auth/logout",
    "/auth/login",
    "/assets/design-tokens.css",
    "/assets/lab-primitives.css",
    "/favicon.svg",
    "/favicon-32.png",
)

OPTIONAL_AUTH_PATHS: tuple[str, ...] = (
    "/health/protection",
    "/api/v1/health/protection",
)

_MUTATING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_PROXY_TOOL_PREFIXES: tuple[str, ...] = ("/marimo", "/llama", "/comfy", "/webui", "/files", "/tb")


def _is_on_tool_proxy_host(request: Request) -> bool:
    """Return True if the request Host matches configured COLAB_TOOL_PROXY_ORIGIN."""
    raw_tool_origin = os.environ.get("COLAB_TOOL_PROXY_ORIGIN", "").strip()
    if not raw_tool_origin:
        return False
    parsed = urlparse(raw_tool_origin)
    if not parsed.netloc:
        return False
    req_host = (request.headers.get("host") or "").strip().lower()
    return bool(req_host) and req_host == parsed.netloc.lower()


def _is_api_on_tool_proxy_host(request: Request) -> bool:
    """Block ALL non-tool requests (except /health/live) arriving on COLAB_TOOL_PROXY_ORIGIN."""
    if not _is_on_tool_proxy_host(request):
        return False
    path = request.url.path or ""
    if path == "/health/live":
        return False
    if any(path == prefix or path.startswith(prefix + "/") for prefix in _PROXY_TOOL_PREFIXES):
        return False
    return True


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


@lru_cache(maxsize=32)
def _parse_trusted_proxies_cached(trusted_proxies: tuple[str, ...]) -> tuple[Any, ...]:
    return tuple(_parse_trusted_proxies(trusted_proxies))


def _request_effective_scheme(request: Request, trusted_proxies: tuple[str, ...]) -> str:
    scheme = request.url.scheme.lower()
    peer_host = request.client.host if request.client else None
    addr = _extract_ip(peer_host)
    if addr is not None:
        try:
            networks = _parse_trusted_proxies_cached(tuple(trusted_proxies))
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

    if sec_fetch_site:
        if sec_fetch_site == "same-origin":
            return True
        if sec_fetch_site != "none":
            return False

    referer = (request.headers.get("referer") or "").strip()
    if referer:
        ref_canon = _canonical_origin(referer)
        if ref_canon is None:
            return False
        if ref_canon in allowed_canonical:
            return True
        host = (request.headers.get("host") or "").strip()
        if host:
            eff_scheme = _request_effective_scheme(request, trusted_proxies)
            expected_canon = _canonical_origin(f"{eff_scheme}://{host}")
            if expected_canon is not None and ref_canon == expected_canon:
                return True
        return False

    return True


def _matches_path_patterns(path: str, patterns: Iterable[str]) -> bool:
    if not path or not path.startswith("/") or "\\" in path or "\x00" in path or "//" in path:
        return False
    if ".." in path.split("/"):
        return False

    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern or not pattern.startswith("/"):
            continue
        if pattern == "/" or "*" in pattern:
            continue
        if pattern.endswith("/"):
            if path == pattern[:-1] or path.startswith(pattern):
                return True
        elif path == pattern:
            return True
    return False


def is_public_path(path: str, extra_public_paths: Iterable[str] = ()) -> bool:
    return _matches_path_patterns(path, (*CORE_PUBLIC_PATHS, *extra_public_paths))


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


def _resolve_backend_login_url(backend: Any, request: Request) -> str | None:
    resolver = getattr(backend, "resolve_login_url", None)
    candidate: str | None = None
    if callable(resolver):
        try:
            val = resolver(request)
            if isinstance(val, str):
                candidate = val
        except Exception:
            candidate = None
    if candidate is None:
        raw = getattr(backend, "login_url", None)
        if isinstance(raw, str):
            candidate = raw
    return candidate if is_safe_relative_path(candidate) else None


class ToolOriginIsolationMiddleware:
    """Pure ASGI outermost middleware blocking ALL /api/* requests (including CORS OPTIONS preflights)
    arriving on the dedicated COLAB_TOOL_PROXY_ORIGIN host (BE-P1-06)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        raw_tool_origin = os.environ.get("COLAB_TOOL_PROXY_ORIGIN", "").strip()
        if raw_tool_origin:
            parsed = urlparse(raw_tool_origin)
            path = scope.get("path") or ""
            if parsed.netloc and (path == "/api" or path.startswith("/api/")):
                hdrs = {k.lower(): v.decode("latin-1") for k, v in (scope.get("headers") or ())}
                req_host = hdrs.get(b"host", "").strip().lower()
                if req_host == parsed.netloc.lower():
                    request_id = hdrs.get(b"x-request-id") or uuid.uuid4().hex[:16]
                    resp = make_error_response(
                        status_code=403,
                        code="proxy_origin_isolated",
                        message="Gateway API is disabled on the isolated tool proxy origin",
                        request_id=request_id,
                    )
                    await resp(scope, receive, send)
                    return
        await self.app(scope, receive, send)


class AuthMiddleware(BaseHTTPMiddleware):
    """Enforces pluggable AuthBackend, principal-active revalidation, and CSRF origin boundary."""

    def __init__(self, app: ASGIApp, auth_backend: AuthBackend) -> None:
        super().__init__(app)
        self._auth_backend = auth_backend

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        request.state.principal = None

        app_state = getattr(request.app.state, "app_state", None)
        cfg = getattr(app_state, "config", None)
        allowed_origins = list(getattr(cfg, "cors_origins", ()) or ())
        public_origin = getattr(cfg, "public_origin", None)
        if public_origin and public_origin not in allowed_origins:
            allowed_origins.append(public_origin)
        trusted_proxies = getattr(cfg, "trusted_proxies", ("127.0.0.1/32", "::1/128"))

        if _is_api_on_tool_proxy_host(request):
            return make_error_response(
                status_code=403,
                code="proxy_origin_isolated",
                message="Gateway API is disabled on the isolated tool proxy origin",
                request_id=request_id,
            )

        if _is_proxied_tool_referer(request):
            return make_error_response(
                status_code=403,
                code="proxy_origin_isolated",
                message="Gateway API access from proxied tool pages is blocked",
                request_id=request_id,
            )

        backend: AuthBackend = getattr(request.app.state, "auth_backend", self._auth_backend)
        raw_csrf_exempt = getattr(backend, "csrf_exempt_paths", ())
        csrf_exempt_paths = raw_csrf_exempt if isinstance(raw_csrf_exempt, tuple) else ()

        if not _matches_path_patterns(request.url.path, csrf_exempt_paths):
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
            # Cookie-authenticated writes missing all of Origin / Sec-Fetch-Site / Referer
            # are rejected with 403 csrf_origin_missing (explicit Authorization: Bearer exempt).
            if request.method.upper() in _MUTATING_METHODS:
                authz_hdr = (request.headers.get("authorization") or "").strip()
                has_bearer = authz_hdr.lower().startswith("bearer ")
                has_cookie = bool((request.headers.get("cookie") or "").strip())
                has_origin_signal = bool(
                    (request.headers.get("origin") or "").strip()
                    or (request.headers.get("sec-fetch-site") or "").strip()
                    or (request.headers.get("referer") or "").strip()
                )
                if has_cookie and not has_bearer and not has_origin_signal:
                    return make_error_response(
                        status_code=403,
                        code="csrf_origin_missing",
                        message="State-changing cookie request must include Origin, Sec-Fetch-Site, or Referer",
                        request_id=request_id,
                    )

        # CRIT-P0-01: Reject direct pre-compressed sidecars (.br/.gz) and dot-segments (except /.well-known/)
        # with 404 BEFORE Tier-3 auth redirect/401 across both plugin and token modes.
        _raw_path = request.url.path or ""
        _norm_parts = [p for p in _raw_path.split("/") if p]
        _is_well_known = bool(_norm_parts and _norm_parts[0].lower() == ".well-known")
        _has_dot_segment = (not _is_well_known) and any(
            p.startswith(".") and p not in {".", ".."} for p in _norm_parts
        )
        _is_sidecar_ext = _raw_path.lower().endswith((".br", ".gz"))
        if _has_dot_segment or _is_sidecar_ext:
            return make_error_response(
                status_code=404,
                code="not_found",
                message="Not found",
                request_id=request_id,
            )

        raw_public = getattr(backend, "public_paths", ())
        public_paths = raw_public if isinstance(raw_public, tuple) else ()

        # Tier 1: Anonymous Public paths
        if is_public_path(request.url.path, public_paths):
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            return response

        # Tier 2: Optional-Auth paths (e.g. /health/protection) — parse Principal if present;
        # AL-P0-10: Fail closed 403 on AuthForbiddenError, inactive/revoked principal, or invalid presented credentials!
        if _matches_path_patterns(request.url.path, OPTIONAL_AUTH_PATHS):
            opt_principal: Principal | None = None
            has_presented_creds = bool(
                (request.headers.get("authorization") or "").strip()
                or (request.headers.get("cookie") or "").strip()
            )
            try:
                cand = await backend.authenticate_http(request)
            except AuthForbiddenError as exc:
                return make_error_response(
                    status_code=403,
                    code=getattr(exc, "code", "forbidden") or "forbidden",
                    message=exc.message,
                    request_id=request_id,
                )
            if isinstance(cand, Principal):
                active_fn = getattr(backend, "is_principal_active", None)
                if callable(active_fn):
                    try:
                        active_res = active_fn(cand, request)
                        is_active = await active_res if inspect.isawaitable(active_res) else bool(active_res)
                    except AuthForbiddenError as exc:
                        return make_error_response(
                            status_code=403,
                            code=getattr(exc, "code", "forbidden") or "forbidden",
                            message=exc.message,
                            request_id=request_id,
                        )
                    if not is_active:
                        return make_error_response(
                            status_code=403,
                            code="forbidden",
                            message="Session or principal is no longer active",
                            request_id=request_id,
                        )
                opt_principal = cand
            elif has_presented_creds and getattr(backend, "mode", "none") != "none":
                return make_error_response(
                    status_code=403,
                    code="invalid_credentials",
                    message="Presented credentials are invalid or expired",
                    request_id=request_id,
                )
            request.state.principal = opt_principal
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            return response

        # Tier 3: Mandatory-Auth paths

        try:
            principal = await backend.authenticate_http(request)
        except AuthForbiddenError as exc:
            return make_error_response(
                status_code=403,
                code=getattr(exc, "code", "forbidden") or "forbidden",
                message=exc.message,
                request_id=request_id,
            )

        if isinstance(principal, Principal):
            active_fn = getattr(backend, "is_principal_active", None)
            if callable(active_fn):
                try:
                    active_res = active_fn(principal, request)
                    is_active = await active_res if inspect.isawaitable(active_res) else bool(active_res)
                except AuthForbiddenError as exc:
                    return make_error_response(
                        status_code=403,
                        code=getattr(exc, "code", "forbidden") or "forbidden",
                        message=exc.message,
                        request_id=request_id,
                    )
                if not is_active:
                    principal = None

        if not isinstance(principal, Principal):
            redirect_fn = getattr(backend, "unauthenticated_redirect", None)
            if principal is None and callable(redirect_fn):
                redirect_url = redirect_fn(request)
                if is_safe_relative_path(redirect_url):
                    resp = RedirectResponse(url=str(redirect_url), status_code=302)
                    resp.headers["X-Request-ID"] = request_id
                    return resp
            # IX-P2-03: Document-navigation HTML requests to /marimo/* redirect cleanly to login with ?next=
            req_path = request.url.path or ""
            accept_hdr = (request.headers.get("accept") or "").lower()
            if (
                request.method.upper() in {"GET", "HEAD"}
                and (req_path == "/marimo" or req_path.startswith("/marimo/"))
                and "text/html" in accept_hdr
                and "application/json" not in accept_hdr
            ):
                login_target = _resolve_backend_login_url(backend, request)
                if login_target:
                    full_next = req_path + (f"?{request.url.query}" if request.url.query else "")
                    sep = "&" if "?" in login_target else "?"
                    dest = (
                        f"{login_target}{sep}next={quote(full_next, safe='/?=&')}"
                        if is_safe_relative_path(full_next)
                        else login_target
                    )
                    resp = RedirectResponse(url=dest, status_code=302)
                    resp.headers["X-Request-ID"] = request_id
                    return resp
            return make_error_response(
                status_code=401,
                code="unauthenticated",
                message="Authentication required",
                request_id=request_id,
                details={
                    "auth_mode": getattr(backend, "mode", "unknown"),
                    "login_url": _resolve_backend_login_url(backend, request),
                },
            )

        request.state.principal = principal
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response


async def authenticate_websocket(websocket: WebSocket, auth_backend: AuthBackend) -> Principal | None:
    """Authenticate a WebSocket BEFORE calling websocket.accept().

    On failure, inactive principal, or malformed principal, closes the socket with
    4401 (unauthenticated) or 4403 (forbidden) without accepting the upgrade and returns None.
    """
    try:
        principal = await auth_backend.authenticate_ws(websocket)
    except AuthForbiddenError:
        await websocket.close(code=4403, reason="Forbidden")
        return None

    if isinstance(principal, Principal):
        active_fn = getattr(auth_backend, "is_principal_active", None)
        if callable(active_fn):
            try:
                active_res = active_fn(principal, None)
                is_active = await active_res if inspect.isawaitable(active_res) else bool(active_res)
            except AuthForbiddenError:
                await websocket.close(code=4403, reason="Forbidden")
                return None
            if not is_active:
                principal = None

    if not isinstance(principal, Principal):
        await websocket.close(code=4401, reason="Unauthenticated")
        return None

    websocket.state.principal = principal
    return principal
