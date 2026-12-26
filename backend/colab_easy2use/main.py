from __future__ import annotations

import gzip
import hashlib
import html
import logging
import mimetypes
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import __version__
from .api import ALL_ROUTERS
from .auth import (
    AuthBackend,
    AuthForbiddenError,
    AuthMiddleware,
    Principal,
    ToolOriginIsolationMiddleware,
    build_auth_backend,
    make_error_response,
)
from .auth.forward_auth import _extract_ip
from .auth.middleware import _parse_trusted_proxies_cached
from .config import Settings, load_settings
from .db.repositories import PreconditionRequiredError, RevisionConflictError
from .observability.redact import redact_payload, redact_sensitive
from .providers.base import ColabProvider, ProviderError, resolve_diag_spec
from .proxy.http import ProxyTransportManager
from .services.budget import BudgetExceededError
from .state import AppState, create_app_state

logger = logging.getLogger(__name__)

_SPA_FALLBACK_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="theme-color" id="lab-theme-color" content="#F5F5F3" />
  <link rel="icon" type="image/png" sizes="32x32" href="/favicon-32.png" />
  <link rel="icon" type="image/svg+xml" href="/favicon.svg" />
  <title>colab_easy2use</title>
</head>
<body>
  <div id="root">
    <h1>colab_easy2use API Online</h1>
    <p>Frontend bundle has not been built yet. Run <code>npm run build</code> inside <code>frontend/</code>.</p>
  </div>
</body>
</html>"""

_HASHED_ASSET_RE = re.compile(r"^assets/.+-[A-Za-z0-9_-]{6,}\.(?:js|css|woff2)$")
_FIXED_THEME_ASSETS: frozenset[str] = frozenset(
    {"assets/design-tokens.css", "assets/lab-primitives.css"}
)
_GZIP_MIN_BYTES = 1024


def _req_id(request: Request) -> str:
    return getattr(request.state, "request_id", "") or ""


def _validate_cors_origins(origins: tuple[str, ...] | list[str]) -> list[str]:
    """Reject wildcard or malformed CORS origins when credentials are enabled."""
    validated: list[str] = []
    for raw in origins:
        origin = str(raw).strip()
        if not origin:
            continue
        if origin == "*" or "*" in origin:
            raise ValueError(
                "Wildcard COLAB_CORS_ORIGINS is not permitted when credentials are enabled; "
                "specify explicit origins (e.g. 'https://colab.example.com')."
            )
        parsed = urlparse(origin)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.path not in {"", "/"}:
            raise ValueError(
                f"Invalid COLAB_CORS_ORIGINS entry {origin!r}; expected explicit 'scheme://host[:port]'."
            )
        validated.append(f"{parsed.scheme}://{parsed.netloc}")
    return validated


def _sanitize_validation_errors(raw_errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return safe public validation fields without leaking internal stack or raw values."""
    sanitized: list[dict[str, Any]] = []
    for err in raw_errors:
        sanitized.append(
            {
                "loc": list(err.get("loc") or ()),
                "msg": str(err.get("msg") or "Invalid value"),
                "type": str(err.get("type") or "value_error"),
            }
        )
    return sanitized


_CANONICAL_PROVIDER_MESSAGES: dict[str, str] = {
    "provider_error": "Provider operation failed.",
    "provider_unavailable": "Upstream provider service is temporarily unavailable.",
    "capacity_503": "Requested GPU accelerator is temporarily at capacity.",
    "capacity_exhausted": "Requested GPU accelerator is temporarily at capacity.",
    "rate_limit_429": "Provider rate limit reached; please retry shortly.",
    "auth_error": "Provider authentication failed; re-authenticate the Colab CLI.",
    "provider_timeout": "Provider operation timed out; verifying runtime status.",
    "timeout_error": "Provider operation timed out; verifying runtime status.",
    "allocation_outcome_unknown": "Allocation outcome is uncertain after dispatch; verify inventory before retrying.",
    "quota_exceeded": "Compute Unit quota exceeded.",
    "malformed_usage": "Provider returned malformed Compute Unit usage output.",
    "malformed_inventory": "Provider returned malformed runtime inventory output.",
    "termination_failed": "Provider failed to confirm runtime termination; marked CLEANUP_PENDING.",
}


def _sanitize_public_error_message(
    message: str,
    *,
    code: str = "provider_error",
    fallback: str = "Provider operation failed.",
) -> str:
    """Return a clean public error message without leaking raw CLI stderr/stdout/paths/tokens."""
    if code in _CANONICAL_PROVIDER_MESSAGES:
        return _CANONICAL_PROVIDER_MESSAGES[code]
    text = (message or "").strip()
    if not text:
        return fallback
    first_line = text.splitlines()[0].strip()
    lower = first_line.lower()
    if any(
        tok in lower
        for tok in (
            "traceback",
            "stderr",
            "stdout",
            "exit code",
            "http://",
            "https://",
            "bearer ",
            "authorization:",
            "sk-",
            "ya29.",
            "/home/",
            "/root/",
            "c:\\",
        )
    ):
        return fallback
    return first_line[:240]


def _sanitize_error_details(details: dict[str, Any] | None) -> dict[str, Any]:
    """Strip potentially sensitive raw command output / stack details from public API errors."""
    if not isinstance(details, dict):
        return {}
    blocked_keys = {"stdout", "stderr", "raw_output", "traceback", "command", "token", "secret"}
    return {
        k: v
        for k, v in details.items()
        if str(k).lower() not in blocked_keys
    }


def make_diagnostic_error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    diag_code: str,
    billing_impact: str,
    remediation: str,
    operation_id: str | None = None,
    retryable: bool | None = None,
    ambiguous_allocation: bool | None = None,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    """Emit canonical 3-part DiagnosticErrorEnvelope preserving v1 {error, request_id} compatibility."""
    err_body: dict[str, Any] = {
        "code": code,
        "message": message,
        "diag_code": diag_code,
        "billing_impact": billing_impact,
        "remediation": remediation,
        "details": details or {},
    }
    if operation_id is not None:
        err_body["operation_id"] = operation_id
    if retryable is not None:
        err_body["retryable"] = retryable
    if ambiguous_allocation is not None:
        err_body["ambiguous_allocation"] = ambiguous_allocation

    payload: dict[str, Any] = {
        "error": err_body,
        "request_id": request_id,
        "diag_code": diag_code,
        "billing_impact": billing_impact,
        "remediation": remediation,
    }
    if operation_id is not None:
        payload["operation_id"] = operation_id
    resp = JSONResponse(status_code=status_code, content=payload)
    if request_id:
        resp.headers["X-Request-ID"] = request_id
    return resp


_DEFAULT_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "font-src 'self' data:; "
    "connect-src 'self' ws: wss:; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)
_PROXY_PREFIXES = ("/marimo", "/llama", "/comfy", "/webui", "/files", "/tb")


def _parse_accept_encoding(header_val: str | None) -> dict[str, float]:
    """Parse RFC 9110 §12.5.3 Accept-Encoding q-weights (default 1.0, explicit q=0 rejection)."""
    if not header_val or not header_val.strip():
        return {}
    weights: dict[str, float] = {}
    for raw_part in header_val.split(","):
        part = raw_part.strip()
        if not part:
            continue
        segs = [s.strip() for s in part.split(";")]
        coding = segs[0].lower()
        if not coding:
            continue
        q_val = 1.0
        valid = True
        for param in segs[1:]:
            if "=" not in param:
                continue
            k, v = param.split("=", 1)
            if k.strip().lower() == "q":
                try:
                    q_val = float(v.strip())
                except ValueError:
                    valid = False
                    break
                if not (0.0 <= q_val <= 1.0):
                    valid = False
                    break
        if not valid:
            continue
        if coding == "x-gzip":
            coding = "gzip"
        prev = weights.get(coding)
        if prev is None or q_val > prev:
            weights[coding] = q_val
    return weights


def _encoding_weight(weights: dict[str, float], coding: str) -> float:
    """Resolve effective q-weight for `coding` (RFC 9110: identity defaults to 1.0 unless identity/wildcard explicitly 0)."""
    if not weights:
        return 1.0 if coding == "identity" else 0.0
    if coding in weights:
        return weights[coding]
    if "*" in weights:
        return weights["*"]
    return 1.0 if coding == "identity" else 0.0


def _matches_if_none_match(header_val: str | None, strong_etag: str) -> bool:
    """RFC 9110 §13.1.2 weak ETag comparison supporting `*`, comma lists, and `W/"..."`."""
    if not header_val or not header_val.strip():
        return False
    raw = header_val.strip()
    if raw == "*":
        return True

    def _strip_weak(tag: str) -> str:
        t = tag.strip()
        if t.startswith("W/") or t.startswith("w/"):
            t = t[2:].strip()
        return t

    target_opaque = _strip_weak(strong_etag)
    for item in raw.split(","):
        cand = item.strip()
        if not cand:
            continue
        if cand == "*" or _strip_weak(cand) == target_opaque:
            return True
    return False


def _render_not_found_html(path: str, *, theme: str = "light") -> str:
    """Swiss Lab inline-styled 404 page for browser document requests (AR-P0-04 / UI-P2-02)."""
    is_dark = str(theme).strip().lower() == "dark"
    bg = "#090A0B" if is_dark else "#F5F5F3"
    fg = "#F2F4F7" if is_dark else "#090A0B"
    card_bg = "#111214" if is_dark else "#FFFFFF"
    border = "#2E3138" if is_dark else "#D6D8DD"
    muted = "#8D94A1" if is_dark else "#525866"
    btn_bg = "#F2F4F7" if is_dark else "#090A0B"
    btn_fg = "#090A0B" if is_dark else "#F5F5F3"
    safe_path = html.escape(path[:120])
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="{'dark' if is_dark else 'light'}">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="theme-color" id="lab-theme-color" content="{bg}" />
  <link rel="icon" type="image/png" sizes="32x32" href="/favicon-32.png" />
  <link rel="icon" type="image/svg+xml" href="/favicon.svg" />
  <title>404 — Not Found | colab_easy2use</title>
  <style>
    :root {{ color-scheme: {'dark' if is_dark else 'light'}; }}
    body {{
      margin: 0; font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: {bg}; color: {fg}; min-height: 100vh;
      display: flex; align-items: center; justify-content: center; padding: 24px;
    }}
    .card {{
      max-width: 480px; width: 100%; background: {card_bg}; border: 1px solid {border};
      border-radius: 12px; padding: 28px;
    }}
    .stamp {{
      display: inline-block; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
      padding: 4px 10px; border-radius: 6px; border: 1px solid {border}; color: {muted};
    }}
    h1 {{ margin: 14px 0 8px; font-size: 20px; color: {fg}; }}
    p {{ margin: 0 0 16px; line-height: 1.6; color: {muted}; font-size: 14px; }}
    code {{
      display: block; background: {bg}; border: 1px solid {border}; border-radius: 8px;
      padding: 10px 12px; font-size: 12px; color: {muted}; margin-bottom: 18px; word-break: break-all;
    }}
    a.btn {{
      display: inline-flex; align-items: center; justify-content: center; min-height: 44px;
      padding: 0 18px; border-radius: 8px; background: {btn_bg}; color: {btn_fg};
      text-decoration: none; font-size: 14px; font-weight: 600;
    }}
  </style>
</head>
<body>
  <main class="card">
    <span class="stamp">404 · Not Found</span>
    <h1>Resource not found</h1>
    <p>The requested path does not exist on this workbench.</p>
    <code>/{safe_path}</code>
    <a class="btn" href="/">Return to Workbench</a>
  </main>
</body>
</html>"""


class SecurityHeadersMiddleware:
    """Pure ASGI middleware attaching baseline defense-in-depth security headers (BE-01 / NW-P1-07)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    @staticmethod
    def _is_https_scope(scope: Scope) -> bool:
        scheme = (scope.get("scheme") or "http").lower()
        if scheme == "https":
            return True
        client = scope.get("client")
        peer_host = client[0] if (isinstance(client, (tuple, list)) and client) else None
        addr = _extract_ip(peer_host)
        if addr is None:
            return False
        app_obj = scope.get("app")
        app_state = getattr(getattr(app_obj, "state", None), "app_state", None)
        cfg = getattr(app_state, "config", None)
        trusted_proxies = tuple(getattr(cfg, "trusted_proxies", ("127.0.0.1/32", "::1/128")))
        try:
            networks = _parse_trusted_proxies_cached(trusted_proxies)
        except ValueError:
            return False
        if not any(addr.version == net.version and addr in net for net in networks):
            return False
        req_headers = {k.lower(): v for k, v in (scope.get("headers") or ())}
        fwd_proto = (
            req_headers.get(b"x-forwarded-proto", b"")
            .decode("latin-1")
            .split(",")[0]
            .strip()
            .lower()
        )
        return fwd_proto == "https"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path") or ""
        is_proxy = any(path == p or path.startswith(p + "/") for p in _PROXY_PREFIXES)
        is_https = self._is_https_scope(scope)

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                raw_headers = list(message.get("headers") or [])
                existing = {k.lower() for k, _ in raw_headers}

                def _ensure(name: bytes, value: bytes) -> None:
                    if name.lower() not in existing:
                        raw_headers.append((name, value))
                        existing.add(name.lower())

                _ensure(b"x-content-type-options", b"nosniff")
                _ensure(b"referrer-policy", b"same-origin")
                _ensure(b"permissions-policy", b"camera=(), microphone=(), geolocation=()")
                if not is_proxy:
                    _ensure(b"x-frame-options", b"DENY")
                    _ensure(b"content-security-policy", _DEFAULT_CSP.encode("ascii"))
                if is_https:
                    _ensure(b"strict-transport-security", b"max-age=31536000; includeSubDomains")
                message = {**message, "headers": raw_headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


class ApiJsonGzipMiddleware:
    """Pure ASGI dynamic GZip ONLY for non-streaming `/api/v1/*` JSON (fast SSE/proxy bypass & RFC 9110 q=0, BE-P1-06)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path") or ""
        if (
            not path.startswith("/api/v1/")
            or path.startswith("/api/v1/events/stream")
            or path.startswith("/api/v1/auth/")
        ):
            await self.app(scope, receive, send)
            return

        req_headers = {k.lower(): v for k, v in (scope.get("headers") or ())}
        accept_enc = req_headers.get(b"accept-encoding", b"").decode("latin-1")
        weights = _parse_accept_encoding(accept_enc)
        if _encoding_weight(weights, "gzip") <= 0.0:
            await self.app(scope, receive, send)
            return

        start_msg: Message | None = None
        buffered_chunks: list[bytes] = []
        pass_through = False

        async def _send_wrapper(message: Message) -> None:
            nonlocal start_msg, pass_through
            msg_type = message["type"]
            if msg_type == "http.response.start":
                raw_hdrs = list(message.get("headers") or [])
                hdr_map = {k.lower(): v.decode("latin-1") for k, v in raw_hdrs}
                ctype = hdr_map.get(b"content-type", "").lower()
                if "application/json" not in ctype or b"content-encoding" in hdr_map:
                    pass_through = True
                    await send(message)
                    return
                start_msg = message
                return

            if pass_through or start_msg is None:
                await send(message)
                return

            if msg_type == "http.response.body":
                chunk = message.get("body") or b""
                if chunk:
                    buffered_chunks.append(bytes(chunk))
                if message.get("more_body", False):
                    return

                full_body = b"".join(buffered_chunks)
                raw_hdrs = list(start_msg.get("headers") or [])
                if len(full_body) >= _GZIP_MIN_BYTES:
                    compressed = gzip.compress(full_body, compresslevel=5)
                    if len(compressed) < len(full_body):
                        new_hdrs: list[tuple[bytes, bytes]] = []
                        has_vary = False
                        for k, v in raw_hdrs:
                            kl = k.lower()
                            if kl == b"content-length":
                                continue
                            if kl == b"vary":
                                has_vary = True
                                v_str = v.decode("latin-1")
                                if "accept-encoding" not in v_str.lower():
                                    v = f"{v_str}, Accept-Encoding".encode("latin-1")
                            new_hdrs.append((k, v))
                        new_hdrs.append((b"content-encoding", b"gzip"))
                        new_hdrs.append((b"content-length", str(len(compressed)).encode("ascii")))
                        if not has_vary:
                            new_hdrs.append((b"vary", b"Accept-Encoding"))
                        await send({**start_msg, "headers": new_hdrs})
                        await send({"type": "http.response.body", "body": compressed, "more_body": False})
                        return

                await send(start_msg)
                await send({"type": "http.response.body", "body": full_body, "more_body": False})
                return

            await send(message)

        await self.app(scope, receive, _send_wrapper)


_SENSITIVE_GLOBAL_BUDGET_KEYS: frozenset[str] = frozenset(
    {
        "balance",
        "available_balance",
        "effective_balance",
        "intervening_spend",
        "active_reserved",
        "daily_cap",
        "daily_used",
        "remaining_daily",
        "session_cap",
    }
)


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(BudgetExceededError)
    async def handle_budget_exceeded(request: Request, exc: BudgetExceededError) -> Any:
        spec = resolve_diag_spec("quota_exceeded")
        details = _sanitize_error_details(exc.details)
        message = exc.message
        principal = getattr(request.state, "principal", None)
        app_state = getattr(request.app.state, "app_state", None)
        expose_balance = bool(
            getattr(getattr(app_state, "config", None), "expose_account_balance_to_users", False)
        )
        if isinstance(principal, Principal) and not principal.is_admin() and not expose_balance:
            leaked_global = any(
                str(k).lower() in _SENSITIVE_GLOBAL_BUDGET_KEYS for k in details
            )
            if leaked_global:
                details = {
                    k: v
                    for k, v in details.items()
                    if str(k).lower() not in _SENSITIVE_GLOBAL_BUDGET_KEYS
                }
                message = "Compute capacity is temporarily unavailable; please contact an administrator."
        return make_diagnostic_error_response(
            status_code=exc.status_code,
            code=exc.code,
            message=message,
            request_id=_req_id(request),
            diag_code=spec.diag_code,
            billing_impact=spec.billing_impact,
            remediation=spec.remediation,
            retryable=False,
            details=details,
        )

    @app.exception_handler(AuthForbiddenError)
    async def handle_auth_forbidden(request: Request, exc: AuthForbiddenError) -> Any:
        return make_error_response(
            status_code=403,
            code=getattr(exc, "code", "forbidden") or "forbidden",
            message=getattr(exc, "message", str(exc)) or "Access forbidden",
            request_id=_req_id(request),
        )

    @app.exception_handler(PreconditionRequiredError)
    async def handle_precondition_required(
        request: Request, exc: PreconditionRequiredError
    ) -> Any:
        return make_error_response(
            status_code=428,
            code="precondition_required",
            message=str(exc),
            request_id=_req_id(request),
            details={"resource": getattr(exc, "resource", "resource")},
        )

    @app.exception_handler(RevisionConflictError)
    async def handle_revision_conflict(request: Request, exc: RevisionConflictError) -> Any:
        details: dict[str, Any] = {"expected": exc.expected, "actual": exc.actual}
        if getattr(exc, "current", None) is not None:
            details["current"] = exc.current
        return make_error_response(
            status_code=409,
            code="revision_conflict",
            message=str(exc),
            request_id=_req_id(request),
            details=details,
        )

    @app.exception_handler(ProviderError)
    async def handle_provider_error(request: Request, exc: ProviderError) -> Any:
        sanitized_details = _sanitize_error_details(exc.details)
        ambiguous = bool(sanitized_details.get("ambiguous_allocation"))
        spec = resolve_diag_spec(
            getattr(exc, "diag_code", None) or exc.code,
            ambiguous_allocation=ambiguous,
        )
        diag_code = getattr(exc, "diag_code", None) or spec.diag_code
        billing_impact = getattr(exc, "billing_impact", None) or spec.billing_impact
        remediation = getattr(exc, "remediation", None) or spec.remediation
        op_id = sanitized_details.get("operation_id")
        return make_diagnostic_error_response(
            status_code=exc.status_code,
            code=exc.code,
            message=_sanitize_public_error_message(exc.message, code=exc.code),
            request_id=_req_id(request),
            diag_code=str(diag_code),
            billing_impact=str(billing_impact),
            remediation=str(remediation),
            operation_id=str(op_id) if op_id else None,
            retryable=bool(exc.retryable),
            ambiguous_allocation=ambiguous,
            details=sanitized_details,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> Any:
        return make_error_response(
            status_code=422,
            code="validation_error",
            message="Request validation failed",
            request_id=_req_id(request),
            details={"errors": jsonable_encoder(_sanitize_validation_errors(exc.errors()))},
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> Any:
        if isinstance(exc.detail, dict) and "code" in exc.detail:
            code = str(exc.detail["code"])
            message = str(exc.detail.get("message", "HTTP error"))
            details = exc.detail.get("details") or {}
        else:
            code = f"http_{exc.status_code}"
            message = str(exc.detail) if exc.detail else "HTTP error"
            details = {}
        return make_error_response(
            status_code=exc.status_code,
            code=code,
            message=message,
            request_id=_req_id(request),
            details=details,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> Any:
        route_obj = request.scope.get("route")
        route_template = getattr(route_obj, "path", None) or "<unmatched>"
        logger.error(
            "Unhandled error for %s %s: %s",
            request.method,
            route_template,
            redact_sensitive(str(exc)),
        )
        return make_diagnostic_error_response(
            status_code=500,
            code="internal_error",
            message="Internal server error",
            request_id=_req_id(request),
            diag_code="provider_unavailable",
            billing_impact="no_change",
            remediation="Retry the request or inspect server logs with the X-Request-ID.",
            retryable=True,
        )


_ETAG_CACHE: dict[tuple[str, int, int, str], str] = {}
_REVALIDATE_ASSETS: frozenset[str] = frozenset(
    {"assets/design-tokens.css", "assets/lab-primitives.css", "favicon.svg", "favicon-32.png", "index.html"}
)


def _compute_strong_etag(path: Path, encoding: str = "id") -> str:
    """Cached RFC 9110 strong ETag distinct per content encoding: `"{sha[:20]}-{enc}"` (BE-10)."""
    st = path.stat()
    cache_key = (str(path), int(st.st_mtime_ns), int(st.st_size), encoding)
    cached = _ETAG_CACHE.get(cache_key)
    if cached is not None:
        return cached
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:20]
    etag = f'"{digest}-{encoding}"'
    if len(_ETAG_CACHE) > 256:
        _ETAG_CACHE.clear()
    _ETAG_CACHE[cache_key] = etag
    return etag


def _serve_tiered_static_file(
    rel_path: str,
    static_file: Path,
    request: Request,
) -> Response:
    """Serve static assets with RFC 9110 q-weight negotiation (406 on all-q=0), weak/multi-list/* ETag 304 & Vary."""
    norm_rel = rel_path.lstrip("/")
    headers: dict[str, str] = {"Vary": "Accept-Encoding"}

    media_type, _ = mimetypes.guess_type(str(static_file))
    weights = _parse_accept_encoding(request.headers.get("accept-encoding"))

    br_candidate = static_file.with_name(static_file.name + ".br")
    gz_candidate = static_file.with_name(static_file.name + ".gz")

    options: list[tuple[float, int, str, Path]] = []
    if br_candidate.is_file():
        q_br = _encoding_weight(weights, "br")
        if q_br > 0.0:
            options.append((q_br, 3, "br", br_candidate))
    if gz_candidate.is_file():
        q_gz = _encoding_weight(weights, "gzip")
        if q_gz > 0.0:
            options.append((q_gz, 2, "gzip", gz_candidate))
    q_id = _encoding_weight(weights, "identity")
    if q_id > 0.0:
        options.append((q_id, 1, "id", static_file))

    if not options:
        return Response(status_code=406, headers=headers)

    options.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, chosen_enc, chosen_path = options[0]
    if chosen_enc in {"br", "gzip"}:
        headers["Content-Encoding"] = chosen_enc

    etag = _compute_strong_etag(chosen_path, chosen_enc)
    if norm_rel in _REVALIDATE_ASSETS:
        headers["Cache-Control"] = "public, max-age=0, must-revalidate"
        headers["ETag"] = etag
        if _matches_if_none_match(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=headers)
    elif _HASHED_ASSET_RE.match(norm_rel):
        headers["Cache-Control"] = "public, max-age=31536000, immutable"
        headers["ETag"] = etag
        if _matches_if_none_match(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=headers)
    else:
        headers["Cache-Control"] = "public, max-age=60"
        headers["ETag"] = etag
        if _matches_if_none_match(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=headers)

    return FileResponse(
        chosen_path,
        media_type=media_type or "application/octet-stream",
        headers=headers,
    )


def _register_spa_routes(app: FastAPI, static_dir: Path) -> None:
    resolved_root = static_dir.resolve()

    def _serve_index(request: Request) -> Any:
        index_file = resolved_root / "index.html"
        if index_file.is_file():
            return _serve_tiered_static_file("index.html", index_file, request)
        return HTMLResponse(content=_SPA_FALLBACK_HTML, status_code=200)

    def _safe_static_file(rel_path: str) -> Path | None:
        if not rel_path or ".." in rel_path or "\\" in rel_path or "\x00" in rel_path:
            return None
        stripped = rel_path.lstrip("/")
        if not stripped:
            return None
        # BP-OPS-MAJ-06 / OP-P1-04: Reject ALL dot-segments (e.g. .vite/*) and direct .br/.gz sidecar requests -> 404
        segments = stripped.split("/")
        if any(seg.startswith(".") for seg in segments if seg):
            return None
        lower_path = stripped.lower()
        if lower_path.endswith(".br") or lower_path.endswith(".gz"):
            return None
        try:
            candidate = (resolved_root / stripped).resolve()
        except OSError:
            return None
        if not candidate.is_relative_to(resolved_root):
            return None
        if candidate.is_file():
            return candidate
        return None

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    async def spa_root(request: Request) -> Any:
        return _serve_index(request)

    @app.api_route("/{full_path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    async def spa_fallback(full_path: str, request: Request) -> Any:
        # NEVER swallow /api/* 404s into SPA index.html!
        if full_path == "api" or full_path.startswith("api/"):
            return make_error_response(
                status_code=404,
                code="not_found",
                message=f"API endpoint '/{full_path}' not found",
                request_id=_req_id(request),
            )

        static_file = _safe_static_file(full_path)
        if static_file is not None:
            return _serve_tiered_static_file(full_path, static_file, request)

        clean_path = full_path.strip("/")
        top_segment = clean_path.split("/", 1)[0] if clean_path else ""
        if clean_path == "" or top_segment in {"tools", "queue", "learn", "analytics", "admin"}:
            return _serve_index(request)

        accept = (request.headers.get("accept") or "").lower()
        if "text/html" in accept and "application/json" not in accept:
            theme_cookie = (request.cookies.get("colab_theme") or "").strip().lower()
            theme = "dark" if theme_cookie == "dark" else "light"
            return HTMLResponse(
                content=_render_not_found_html(full_path, theme=theme),
                status_code=404,
            )

        return make_error_response(
            status_code=404,
            code="not_found",
            message=f"Resource '/{full_path}' not found",
            request_id=_req_id(request),
        )


def create_app(
    config: Settings | None = None,
    *,
    provider: ColabProvider | None = None,
    auth_backend: AuthBackend | None = None,
    start_loops: bool = True,
) -> FastAPI:
    """Build and wire the complete FastAPI application."""
    cfg = config or load_settings()
    validated_cors = _validate_cors_origins(cfg.cors_origins) if cfg.cors_origins else []
    app_state: AppState = create_app_state(cfg, provider=provider, auth_backend=auth_backend)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        # Per-(session_id, generation) isolated loopback transport manager (zero shared cookie jar, trust_env=False)
        transport_mgr = ProxyTransportManager()
        fastapi_app.state.proxy_transport_manager = transport_mgr
        if hasattr(app_state.tunnels, "register_teardown_hook"):
            app_state.tunnels.register_teardown_hook(transport_mgr.close_for_binding)
        await app_state.startup(start_loops=start_loops)
        try:
            yield
        finally:
            await app_state.shutdown()
            await transport_mgr.close_all()

    app = FastAPI(
        title="colab_easy2use",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    resolved_auth = auth_backend or build_auth_backend(cfg, app, app_state)
    app_state.auth_backend = resolved_auth
    app.state.app_state = app_state
    app.state.auth_backend = resolved_auth

    app.add_middleware(ApiJsonGzipMiddleware)
    app.add_middleware(AuthMiddleware, auth_backend=resolved_auth)
    if validated_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=validated_cors,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    app.add_middleware(ToolOriginIsolationMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)

    _register_exception_handlers(app)

    for router in ALL_ROUTERS:
        app.include_router(router)

    _register_spa_routes(app, cfg.static_dir)
    return app
