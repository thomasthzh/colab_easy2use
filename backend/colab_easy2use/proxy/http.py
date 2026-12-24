from __future__ import annotations

import html
import logging
import os
import posixpath
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import unquote, urlparse

import httpx
from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

from ..auth.token import SESSION_COOKIE_NAME

logger = logging.getLogger(__name__)

HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)

SENSITIVE_REQUEST_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "x-forwarded-user",
        "x-forwarded-email",
        "x-forwarded-groups",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-proto",
        "x-forwarded-prefix",
        "x-real-ip",
        "remote-user",
        "forwarded",
    }
)

_SAFE_HOST_RE = re.compile(r"^(?:\[[0-9a-fA-F:]+\]|[A-Za-z0-9.-]+)(?::\d{1,5})?$")
DEFAULT_MAX_PROXY_BODY_BYTES = 50 * 1024 * 1024  # 50 MiB


def _max_proxy_body_bytes() -> int:
    raw = os.environ.get("COLAB_PROXY_MAX_BODY_BYTES", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_MAX_PROXY_BODY_BYTES


@dataclass(frozen=True)
class ProxyTarget:
    key: str
    label: str
    port: int
    preserve_prefix: bool = False
    requires_gpu: bool = True


def build_proxy_allowlist(ports: Mapping[str, int] | None = None) -> dict[str, ProxyTarget]:
    """Return the fixed loopback-only allowlist of reverse-proxy targets."""
    cfg = dict(ports or {})
    return {
        "marimo": ProxyTarget(
            key="marimo",
            label="Marimo AI Lab (0 CU)",
            port=int(cfg.get("marimo", 18781)),
            preserve_prefix=False,
            requires_gpu=False,
        ),
        "llama": ProxyTarget(
            key="llama",
            label="LLaMA-Factory WebUI",
            port=int(cfg.get("llama", 18782)),
            preserve_prefix=False,
            requires_gpu=True,
        ),
        "comfy": ProxyTarget(
            key="comfy",
            label="ComfyUI Studio",
            port=int(cfg.get("comfy", 18783)),
            preserve_prefix=False,
            requires_gpu=True,
        ),
        "files": ProxyTarget(
            key="files",
            label="FileBrowser",
            port=int(cfg.get("files", 18784)),
            preserve_prefix=True,
            requires_gpu=True,
        ),
        "webui": ProxyTarget(
            key="webui",
            label="Open WebUI",
            port=int(cfg.get("webui", 18785)),
            preserve_prefix=False,
            requires_gpu=True,
        ),
        "tb": ProxyTarget(
            key="tb",
            label="TensorBoard",
            port=int(cfg.get("tb", 18786)),
            preserve_prefix=True,
            requires_gpu=True,
        ),
    }


def sanitize_proxy_subpath(subpath: str, raw_path: bytes | None = None) -> str:
    """Validate and normalize proxy subpath to block path traversal and SSRF smuggling."""
    candidates = [subpath or ""]
    if raw_path is not None:
        try:
            candidates.append(raw_path.decode("latin-1"))
        except Exception as exc:
            raise ValueError("Invalid raw path encoding") from exc

    for candidate in candidates:
        if "\x00" in candidate or "\\" in candidate:
            raise ValueError("Forbidden character in proxy path")
        once = unquote(candidate)
        twice = unquote(once)
        for variant in (candidate, once, twice):
            if "\x00" in variant or "\\" in variant:
                raise ValueError("Forbidden character in decoded proxy path")
            if "://" in variant or variant.startswith("//"):
                raise ValueError("Absolute URL or scheme-relative path rejected")
            segments = variant.split("/")
            if any(seg == ".." for seg in segments):
                raise ValueError("Path traversal segment '..' rejected")

    cleaned = "/" + (subpath or "").lstrip("/")
    normalized = posixpath.normpath(cleaned)
    if normalized == ".":
        normalized = "/"
    if normalized.startswith("..") or "/../" in normalized or normalized.endswith("/.."):
        raise ValueError("Normalized path escapes proxy root")
    if (subpath or "").endswith("/") and not normalized.endswith("/"):
        normalized += "/"
    return normalized


def build_upstream_path(target: ProxyTarget, sanitized_subpath: str) -> str:
    if target.preserve_prefix:
        prefix = f"/{target.key}"
        if sanitized_subpath == "/":
            return prefix + "/"
        return prefix + sanitized_subpath
    return sanitized_subpath


def collect_backend_sensitive_metadata(
    auth_backend: Any | None,
) -> tuple[tuple[str, ...], tuple[str, ...], bool, tuple[str, ...]]:
    """Collect sensitive headers, sensitive cookies, default-deny cookie flag, and allowlisted cookies."""
    if auth_backend is None:
        return (), (), False, ()
    raw_hdrs = getattr(auth_backend, "sensitive_headers", ()) or ()
    raw_cookies = getattr(auth_backend, "sensitive_cookies", ()) or ()
    default_deny_cookies = bool(getattr(auth_backend, "default_deny_cookies", False))
    raw_allowed = getattr(auth_backend, "allowed_proxy_cookies", ()) or ()
    hdrs = tuple(str(h).strip().lower() for h in raw_hdrs if str(h).strip())
    cookies = tuple(str(c).strip() for c in raw_cookies if str(c).strip())
    allowed = tuple(str(c).strip() for c in raw_allowed if str(c).strip())
    return hdrs, cookies, default_deny_cookies, allowed


def strip_hop_by_hop_headers(
    headers: Mapping[str, str],
    *,
    is_request: bool = False,
    extra_sensitive_headers: Iterable[str] = (),
    extra_sensitive_cookies: Iterable[str] = (),
    extra_blocked_headers: Iterable[str] = (),
    extra_blocked_cookies: Iterable[str] = (),
    default_deny_cookies: bool = False,
    allowed_cookies: Iterable[str] = (),
) -> dict[str, str]:
    connection_tokens: set[str] = set()
    for key, value in headers.items():
        if key.lower() == "connection":
            for tok in value.split(","):
                cleaned_tok = tok.strip().lower()
                if cleaned_tok:
                    connection_tokens.add(cleaned_tok)

    blocked = set(HOP_BY_HOP_HEADERS) | connection_tokens
    if is_request:
        blocked |= SENSITIVE_REQUEST_HEADERS
        blocked |= {
            str(h).strip().lower()
            for h in (*extra_sensitive_headers, *extra_blocked_headers)
            if str(h).strip()
        }

    blocked_cookies = {SESSION_COOKIE_NAME} | {
        str(c).strip()
        for c in (*extra_sensitive_cookies, *extra_blocked_cookies)
        if str(c).strip()
    }
    allowed_cookie_set = {str(c).strip() for c in allowed_cookies if str(c).strip()}

    out: dict[str, str] = {}
    for key, value in headers.items():
        lower = key.lower()
        if lower in blocked:
            continue
        if is_request and lower == "cookie":
            filtered_cookies: list[str] = []
            for part in value.split(";"):
                stripped = part.strip()
                if not stripped:
                    continue
                cookie_name = stripped.split("=", 1)[0].strip()
                if cookie_name in blocked_cookies:
                    continue
                if default_deny_cookies and cookie_name not in allowed_cookie_set:
                    continue
                filtered_cookies.append(stripped)
            if filtered_cookies:
                out[key] = "; ".join(filtered_cookies)
            continue
        out[key] = value
    return out


def sanitize_upstream_set_cookie(
    raw_set_cookie: str,
    *,
    target: ProxyTarget,
    blocked_cookie_names: set[str],
) -> str | None:
    """Block upstream tools from overwriting gateway auth cookies and scope remaining cookies to /{tool}/."""
    parts = [p.strip() for p in raw_set_cookie.split(";") if p.strip()]
    if not parts or "=" not in parts[0]:
        return None
    name = parts[0].split("=", 1)[0].strip()
    if not name:
        return None
    lower_name = name.lower()
    if name in blocked_cookie_names or lower_name in {b.lower() for b in blocked_cookie_names}:
        return None
    # Also block any cookie using gateway/host-wide prefixes (__Host-, __Secure-colab_)
    if lower_name.startswith("__host-") or lower_name.startswith("colab_easy2use"):
        return None

    kept_attrs: list[str] = [parts[0]]
    has_samesite = False
    for attr in parts[1:]:
        attr_lower = attr.lower()
        if attr_lower.startswith("domain=") or attr_lower.startswith("path="):
            # Strip upstream Domain and Path so we strictly lock to /{target.key}
            continue
        if attr_lower.startswith("samesite="):
            has_samesite = True
        kept_attrs.append(attr)

    kept_attrs.append(f"Path=/{target.key}")
    if not has_samesite:
        kept_attrs.append("SameSite=Lax")
    return "; ".join(kept_attrs)


def validate_safe_host(host: str | None) -> str | None:
    if not host:
        return None
    cleaned = host.strip()
    if not cleaned or len(cleaned) > 255:
        return None
    if not _SAFE_HOST_RE.match(cleaned):
        return None
    return cleaned


def normalize_upstream_redirect(
    location: str,
    target: ProxyTarget,
    *,
    request_subpath: str = "/",
) -> str | None:
    """Validate and rewrite allowed upstream redirects into safe gateway-relative paths.

    Returns a safe gateway-relative Location string beneath `/{target.key}/`, or None if blocked.
    """
    cleaned = (location or "").strip()
    if not cleaned:
        return ""
    if any(ch in cleaned for ch in ("\r", "\n", "\x00", "\\")):
        return None
    if cleaned.startswith("//"):
        return None

    parsed = urlparse(cleaned)
    if parsed.username is not None or parsed.password is not None:
        return None

    prefix = f"/{target.key}"
    if not parsed.scheme and not parsed.netloc:
        raw_rel = parsed.path or ""
        if any(seg == ".." for seg in unquote(raw_rel).split("/")):
            return None
        if raw_rel.startswith("/"):
            resolved = posixpath.normpath(raw_rel)
            if raw_rel.endswith("/") and not resolved.endswith("/"):
                resolved += "/"
            if not (resolved == prefix or resolved.startswith(prefix + "/")):
                resolved = prefix + (resolved if resolved.startswith("/") else "/" + resolved)
        else:
            # Resolve relative redirect (e.g. 'login' from '/llama' or '/llama/app/page') strictly under /{tool}/
            base_dir = request_subpath if request_subpath.endswith("/") else posixpath.dirname(request_subpath)
            if not base_dir.startswith("/"):
                base_dir = "/" + base_dir
            joined = posixpath.normpath(posixpath.join(base_dir, raw_rel))
            if raw_rel.endswith("/") and not joined.endswith("/"):
                joined += "/"
            if joined.startswith("..") or "/../" in joined:
                return None
            if not (joined == prefix or joined.startswith(prefix + "/")):
                resolved = prefix + (joined if joined.startswith("/") else "/" + joined)
            else:
                resolved = joined
        return f"{resolved}?{parsed.query}" if parsed.query else resolved

    if parsed.scheme.lower() not in {"http", "https"}:
        return None
    if parsed.hostname not in {"127.0.0.1", "localhost"} or parsed.port != target.port:
        return None

    # Rewrite absolute loopback redirect into gateway-relative path beneath /{target.key}/
    rel_path = parsed.path or "/"
    if any(seg == ".." for seg in unquote(rel_path).split("/")):
        return None
    norm_rel = posixpath.normpath(rel_path)
    if rel_path.endswith("/") and not norm_rel.endswith("/"):
        norm_rel += "/"
    if not (norm_rel == prefix or norm_rel.startswith(prefix + "/")):
        norm_rel = prefix + (norm_rel if norm_rel.startswith("/") else "/" + norm_rel)
    return f"{norm_rel}?{parsed.query}" if parsed.query else norm_rel


def is_allowed_upstream_redirect(location: str, target: ProxyTarget) -> bool:
    return normalize_upstream_redirect(location, target) is not None


def render_offline_html(target: ProxyTarget, detail: str = "") -> str:
    safe_label = html.escape(target.label)
    safe_key = html.escape(target.key)
    safe_detail = html.escape(detail or "Loopback upstream service is not accepting connections yet.")
    hint = (
        "Start a GPU session in the Cockpit and launch this tool from the Tool Launchpad."
        if target.requires_gpu
        else "Start the local 0-CU Marimo server on the configured COLAB_MARIMO_PORT to access local notebooks."
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{safe_label} — Offline | colab_easy2use</title>
  <style>
    :root {{ color-scheme: dark light; }}
    body {{
      margin: 0; font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #0b1020; color: #e2e8f0; min-height: 100vh;
      display: flex; align-items: center; justify-content: center; padding: 24px;
    }}
    .card {{
      max-width: 520px; width: 100%; background: #131b31; border: 1px solid #243252;
      border-radius: 16px; padding: 28px; box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
    }}
    .badge {{
      display: inline-block; font-size: 12px; font-weight: 600; letter-spacing: .04em;
      text-transform: uppercase; padding: 4px 10px; border-radius: 999px;
      background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.35);
    }}
    h1 {{ margin: 14px 0 8px; font-size: 22px; color: #f8fafc; }}
    p {{ margin: 0 0 14px; line-height: 1.6; color: #94a3b8; font-size: 14px; }}
    code {{
      display: block; background: #0b1020; border: 1px solid #1e293b; border-radius: 10px;
      padding: 10px 12px; font-size: 12px; color: #cbd5e1; margin-bottom: 18px; word-break: break-word;
    }}
    .actions {{ display: flex; gap: 10px; flex-wrap: wrap; }}
    a, button {{
      cursor: pointer; text-decoration: none; font-size: 14px; font-weight: 600;
      padding: 10px 16px; border-radius: 10px; border: 1px solid transparent;
    }}
    .primary {{ background: #3b82f6; color: #ffffff; }}
    .secondary {{ background: transparent; color: #cbd5e1; border-color: #334155; }}
  </style>
</head>
<body>
  <main class="card">
    <span class="badge">503 · Upstream Offline</span>
    <h1>{safe_label} is not running yet</h1>
    <p>{html.escape(hint)}</p>
    <code>tool={safe_key} · {safe_detail}</code>
    <div class="actions">
      <a class="primary" href="/tools">Open Tool Launchpad</a>
      <button class="secondary" onclick="window.location.reload()">Retry</button>
    </div>
  </main>
</body>
</html>"""


class _BodyTooLargeError(Exception):
    pass


async def _read_bounded_request_body(request: Request, max_bytes: int) -> bytes:
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                raise _BodyTooLargeError()
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise _BodyTooLargeError()
        chunks.append(chunk)
    return b"".join(chunks)


async def proxy_http_request(
    request: Request,
    target: ProxyTarget,
    subpath: str,
    *,
    transport: httpx.AsyncHTTPTransport | None = None,
    auth_backend: Any | None = None,
    verify_binding: Callable[[], bool] | None = None,
    request_id: str = "",
) -> Response:
    """Forward an HTTP request via stateless loopback transport (zero cookie jar, trust_env=False)."""
    raw_path = request.scope.get("raw_path")
    try:
        sanitized = sanitize_proxy_subpath(subpath, raw_path=raw_path)
    except ValueError as exc:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "code": "invalid_proxy_path",
                    "message": str(exc),
                    "details": {"tool": target.key},
                },
                "request_id": request_id,
            },
        )

    max_bytes = _max_proxy_body_bytes()
    try:
        body = await _read_bounded_request_body(request, max_bytes)
    except _BodyTooLargeError:
        return JSONResponse(
            status_code=413,
            content={
                "error": {
                    "code": "payload_too_large",
                    "message": f"Proxied request body exceeds maximum limit ({max_bytes} bytes)",
                    "details": {"tool": target.key, "max_bytes": max_bytes},
                },
                "request_id": request_id,
            },
        )

    # Re-verify tunnel binding immediately before dialing upstream (blocks concurrent rebinding races).
    if verify_binding is not None and not verify_binding():
        return JSONResponse(
            status_code=409,
            content={
                "error": {
                    "code": "tunnel_rebound",
                    "message": "Active GPU tunnel changed before upstream request could be dispatched",
                    "details": {"tool": target.key},
                },
                "request_id": request_id,
            },
        )

    upstream_path = build_upstream_path(target, sanitized)
    query = request.url.query
    # Strictly loopback 127.0.0.1 + integer allowlisted port: zero SSRF surface.
    upstream_url = f"http://127.0.0.1:{target.port}{upstream_path}"
    if query:
        upstream_url = f"{upstream_url}?{query}"

    extra_hdrs, extra_cookies, default_deny_cookies, allowed_cookies = (
        collect_backend_sensitive_metadata(auth_backend)
    )
    fwd_headers = strip_hop_by_hop_headers(
        request.headers,
        is_request=True,
        extra_sensitive_headers=extra_hdrs,
        extra_sensitive_cookies=extra_cookies,
        default_deny_cookies=default_deny_cookies,
        allowed_cookies=allowed_cookies,
    )
    fwd_headers["X-Forwarded-Prefix"] = f"/{target.key}"
    fwd_headers["X-Forwarded-Proto"] = request.url.scheme
    safe_host = validate_safe_host(request.headers.get("host"))
    if safe_host:
        fwd_headers["X-Forwarded-Host"] = safe_host

    owns_transport = transport is None
    active_transport = transport or httpx.AsyncHTTPTransport(trust_env=False)

    upstream_req = httpx.Request(
        method=request.method,
        url=upstream_url,
        headers=fwd_headers,
        content=body,
        extensions={"timeout": {"connect": 3.0, "read": 30.0, "write": 30.0, "pool": 5.0}},
    )

    try:
        upstream_resp = await active_transport.handle_async_request(upstream_req)
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout, OSError) as exc:
        logger.debug("Proxy upstream offline for tool=%s: %s", target.key, exc)
        if owns_transport:
            await active_transport.aclose()
        accept = (request.headers.get("accept") or "").lower()
        if "application/json" in accept and "text/html" not in accept:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "code": "upstream_unavailable",
                        "message": f"{target.label} is not running yet",
                        "details": {"tool": target.key},
                    },
                    "request_id": request_id,
                },
            )
        return HTMLResponse(
            content=render_offline_html(target),
            status_code=503,
        )
    except httpx.HTTPError as exc:
        logger.warning("Proxy upstream HTTP error for tool=%s: %s", target.key, exc)
        if owns_transport:
            await active_transport.aclose()
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "code": "upstream_bad_gateway",
                    "message": f"Upstream proxy error for {target.label}",
                    "details": {"tool": target.key},
                },
                "request_id": request_id,
            },
        )

    # Re-verify tunnel binding immediately after dial before exposing any upstream response!
    if verify_binding is not None and not verify_binding():
        await upstream_resp.aclose()
        if owns_transport:
            await active_transport.aclose()
        return JSONResponse(
            status_code=409,
            content={
                "error": {
                    "code": "tunnel_rebound",
                    "message": "Active GPU tunnel changed while contacting upstream service",
                    "details": {"tool": target.key},
                },
                "request_id": request_id,
            },
        )

    # Validate & rewrite upstream 3xx redirects so external hosts are blocked and loopback redirects stay relative.
    rewritten_location: str | None = None
    if 300 <= upstream_resp.status_code < 400:
        location = upstream_resp.headers.get("location", "")
        if location:
            rewritten = normalize_upstream_redirect(location, target, request_subpath=sanitized)
            if rewritten is None:
                await upstream_resp.aclose()
                if owns_transport:
                    await active_transport.aclose()
                return JSONResponse(
                    status_code=502,
                    content={
                        "error": {
                            "code": "upstream_redirect_blocked",
                            "message": "Upstream attempted redirect outside allowlisted loopback service",
                            "details": {"tool": target.key},
                        },
                        "request_id": request_id,
                    },
                )
            rewritten_location = rewritten

    # Build filtered response headers (handling multi-value Set-Cookie isolation & security headers cleanly).
    blocked_cookie_names = {SESSION_COOKIE_NAME} | set(extra_cookies)
    resp_headers = strip_hop_by_hop_headers(upstream_resp.headers, is_request=False)
    for k in list(resp_headers.keys()):
        if k.lower() in {"set-cookie", "location"}:
            resp_headers.pop(k, None)
    if rewritten_location is not None:
        resp_headers["Location"] = rewritten_location

    # Defense-in-depth isolation headers for proxied tool responses
    resp_headers.setdefault("X-Content-Type-Options", "nosniff")
    resp_headers.setdefault("Referrer-Policy", "same-origin")
    resp_headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    if "content-security-policy" not in {k.lower() for k in resp_headers}:
        resp_headers["Content-Security-Policy"] = "frame-ancestors 'self'"

    sanitized_set_cookies: list[str] = []
    for raw_cookie in upstream_resp.headers.get_list("set-cookie"):
        safe_cookie = sanitize_upstream_set_cookie(
            raw_cookie,
            target=target,
            blocked_cookie_names=blocked_cookie_names,
        )
        if safe_cookie is not None:
            sanitized_set_cookies.append(safe_cookie)

    async def _raw_body_stream():
        try:
            if upstream_resp.is_stream_consumed:
                if upstream_resp.content:
                    yield upstream_resp.content
            else:
                async for chunk in upstream_resp.aiter_raw():
                    yield chunk
        finally:
            await upstream_resp.aclose()
            if owns_transport:
                await active_transport.aclose()

    response = StreamingResponse(
        _raw_body_stream(),
        status_code=upstream_resp.status_code,
        headers=resp_headers,
        media_type=upstream_resp.headers.get("content-type"),
    )
    for cookie_hdr in sanitized_set_cookies:
        response.headers.append("set-cookie", cookie_hdr)
    return response
