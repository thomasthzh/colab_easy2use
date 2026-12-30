from __future__ import annotations

import asyncio
import contextlib
import html
import logging
import os
import posixpath
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import parse_qsl, unquote, urlencode, urlparse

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
        "x-api-key",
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

SENSITIVE_REQUEST_HEADER_PREFIXES: tuple[str, ...] = (
    "x-forwarded-",
    "x-auth-request-",
    "x-webui-",
)

_SAFE_HOST_RE = re.compile(r"^(?:\[[0-9a-fA-F:]+\]|[A-Za-z0-9.-]+)(?::\d{1,5})?$")
DEFAULT_MAX_PROXY_BODY_BYTES = 50 * 1024 * 1024  # 50 MiB
_STREAM_BODY_THRESHOLD_BYTES = 1024 * 1024  # 1 MiB
_PORTAL_ISOLATED_COOKIES: frozenset[str] = frozenset({"colab_theme", "colab_lang"})
_PROXY_POOL_LIMITS = httpx.Limits(
    max_connections=32,
    max_keepalive_connections=12,
    keepalive_expiry=30.0,
)
_LOCAL_PROXY_POOL_LIMITS = httpx.Limits(
    max_connections=128,
    max_keepalive_connections=32,
    keepalive_expiry=30.0,
)
_SSE_STREAM_PATH_SUFFIXES: tuple[str, ...] = (
    "/events",
    "/events/stream",
    "/stream",
    "/queue/data",
    "/v1/chat/completions",
)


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


class ProxyTransportManager:
    """Per-(session_id, generation) isolated AsyncHTTPTransport pool manager (zero cross-session keepalive reuse)."""

    def __init__(self) -> None:
        self._transports: dict[tuple[str, int], httpx.AsyncHTTPTransport] = {}
        self._local_transport: httpx.AsyncHTTPTransport | None = None
        self._closing_tasks: set[asyncio.Task[Any]] = set()

    def _schedule_close(self, transport: httpx.AsyncHTTPTransport) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(transport.aclose())
        self._closing_tasks.add(task)
        task.add_done_callback(self._closing_tasks.discard)

    def get_local_transport(self) -> httpx.AsyncHTTPTransport:
        if self._local_transport is None:
            self._local_transport = httpx.AsyncHTTPTransport(
                trust_env=False,
                limits=_LOCAL_PROXY_POOL_LIMITS,
            )
        return self._local_transport

    def get_transport(self, session_id: str | None, generation: int = 0) -> httpx.AsyncHTTPTransport:
        if not session_id:
            return self.get_local_transport()
        key = (str(session_id), int(generation))
        transport = self._transports.get(key)
        if transport is None:
            # Close any stale generations for this session_id lazily on transition
            stale_keys = [k for k in self._transports if k[0] == str(session_id) and k[1] != int(generation)]
            for sk in stale_keys:
                old = self._transports.pop(sk, None)
                if old is not None:
                    self._schedule_close(old)
            transport = httpx.AsyncHTTPTransport(
                trust_env=False,
                limits=_PROXY_POOL_LIMITS,
            )
            self._transports[key] = transport
        return transport

    async def close_session(self, session_id: str) -> None:
        keys = [k for k in list(self._transports.keys()) if k[0] == str(session_id)]
        for k in keys:
            t = self._transports.pop(k, None)
            if t is not None:
                with contextlib.suppress(Exception):
                    await t.aclose()

    async def close_for_binding(self, binding: Any) -> None:
        sid = getattr(binding, "session_id", None)
        gen = getattr(binding, "generation", None)
        if sid is None:
            return
        if isinstance(gen, int):
            t = self._transports.pop((str(sid), gen), None)
            if t is not None:
                with contextlib.suppress(Exception):
                    await t.aclose()
        else:
            await self.close_session(str(sid))

    async def close_all(self) -> None:
        transports = list(self._transports.values())
        self._transports.clear()
        if self._local_transport is not None:
            transports.append(self._local_transport)
            self._local_transport = None
        for t in transports:
            with contextlib.suppress(Exception):
                await t.aclose()
        if self._closing_tasks:
            pending = list(self._closing_tasks)
            await asyncio.gather(*pending, return_exceptions=True)
            self._closing_tasks.clear()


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
            preserve_prefix=True,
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


def inject_marimo_ui_prefs_query(
    query: str,
    cookies: Mapping[str, str],
    *,
    include_nested_query_params: bool = False,
) -> str:
    """Resolve Cookie > outer Query > nested `query_params` > Default for Marimo 0.26.1.

    Allows FastAPI to keep portal cookies strictly stripped from the forwarded `Cookie` header
    while propagating unified Cookie-first theme & language into BOTH outer query params and
    Marimo's nested URL-encoded `query_params` WebSocket field.
    """
    outer_kept: list[tuple[str, str]] = []
    q_map: dict[str, str] = {}
    existing_nested: list[str] = []
    for k, v in parse_qsl(query or "", keep_blank_values=True):
        if k in {"ui_theme", "ui_lang"}:
            q_map.setdefault(k, v)
        elif k == "query_params":
            existing_nested.append(v)
        else:
            outer_kept.append((k, v))

    n_map: dict[str, str] = {}
    inner_kept: list[tuple[str, str]] = []
    for raw_nested in existing_nested:
        for ik, iv in parse_qsl(raw_nested, keep_blank_values=True):
            if ik in {"ui_theme", "ui_lang"}:
                n_map.setdefault(ik, iv)
            else:
                inner_kept.append((ik, iv))

    c_theme = str(cookies.get("colab_theme") or "").strip().lower()
    q_theme = str(q_map.get("ui_theme") or "").strip().lower()
    n_theme = str(n_map.get("ui_theme") or "").strip().lower()
    if c_theme in {"light", "dark"}:
        eff_theme = c_theme
    elif q_theme in {"light", "dark"}:
        eff_theme = q_theme
    elif n_theme in {"light", "dark"}:
        eff_theme = n_theme
    else:
        eff_theme = "light"

    c_lang = str(cookies.get("colab_lang") or "").strip().lower()
    q_lang = str(q_map.get("ui_lang") or "").strip().lower()
    n_lang = str(n_map.get("ui_lang") or "").strip().lower()
    if c_lang.startswith("zh"):
        eff_lang = "zh"
    elif c_lang.startswith("en"):
        eff_lang = "en"
    elif q_lang.startswith("zh"):
        eff_lang = "zh"
    elif q_lang.startswith("en"):
        eff_lang = "en"
    elif n_lang.startswith("zh"):
        eff_lang = "zh"
    elif n_lang.startswith("en"):
        eff_lang = "en"
    else:
        eff_lang = "en"

    outer_kept.append(("ui_theme", eff_theme))
    outer_kept.append(("ui_lang", eff_lang))
    if include_nested_query_params or existing_nested:
        inner_kept.append(("ui_theme", eff_theme))
        inner_kept.append(("ui_lang", eff_lang))
        outer_kept.append(("query_params", urlencode(inner_kept, doseq=False)))
    return urlencode(outer_kept, doseq=False)


_MARIMO_PREF_ENTRY_PATHS: frozenset[str] = frozenset(
    {
        "/marimo",
        "/marimo/",
        "/marimo/lora",
        "/marimo/lora/",
        "/marimo/diffusion",
        "/marimo/diffusion/",
    }
)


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


def _is_blocked_cookie_name(cookie_name: str, blocked_cookies: set[str]) -> bool:
    lower_name = cookie_name.lower()
    if cookie_name in blocked_cookies or lower_name in {b.lower() for b in blocked_cookies}:
        return True
    if (
        lower_name.startswith("__host-")
        or lower_name.startswith("__secure-")
        or lower_name.startswith("colab_easy2use")
        or lower_name.startswith("colab_tool_sid_")
    ):
        return True
    return False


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

    blocked_cookies = {SESSION_COOKIE_NAME} | set(_PORTAL_ISOLATED_COOKIES) | {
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
        if is_request and any(lower.startswith(prefix) for prefix in SENSITIVE_REQUEST_HEADER_PREFIXES):
            continue
        if is_request and lower == "cookie":
            filtered_cookies: list[str] = []
            for part in value.split(";"):
                stripped = part.strip()
                if not stripped:
                    continue
                cookie_name = stripped.split("=", 1)[0].strip()
                if _is_blocked_cookie_name(cookie_name, blocked_cookies):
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
    if _is_blocked_cookie_name(name, blocked_cookie_names):
        return None

    kept_attrs: list[str] = [parts[0]]
    has_samesite = False
    for attr in parts[1:]:
        attr_lower = attr.lower()
        if attr_lower.startswith("domain=") or attr_lower.startswith("path="):
            continue
        if attr_lower.startswith("samesite="):
            has_samesite = True
        kept_attrs.append(attr)

    kept_attrs.append(f"Path=/{target.key}")
    if not has_samesite:
        kept_attrs.append("SameSite=Lax")
    return "; ".join(kept_attrs)


def _enforce_frame_ancestors_csp(existing_csp: str | None) -> str:
    """Force `frame-ancestors 'self'` in CSP regardless of upstream header."""
    if not existing_csp or not existing_csp.strip():
        return "frame-ancestors 'self'"
    directives = [d.strip() for d in existing_csp.split(";") if d.strip()]
    kept = [d for d in directives if not d.lower().startswith("frame-ancestors")]
    kept.append("frame-ancestors 'self'")
    return "; ".join(kept)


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
    """Validate and rewrite allowed upstream redirects into safe gateway-relative paths."""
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


def render_offline_html(
    target: ProxyTarget,
    detail: str = "",
    *,
    theme: str = "light",
    lang: str = "en",
    status_code: int = 503,
) -> str:
    """Render Swiss Lab bilingual 503/504/502 HTML without leaking internal ports/commands (FE-P1-08 / AR-P0-04)."""
    _ = detail  # Intentionally omitted from public HTML (BE-02)
    safe_label = html.escape(target.label)
    safe_key = html.escape(target.key)
    is_dark = str(theme).strip().lower() == "dark"
    is_zh = str(lang).strip().lower().startswith("zh")
    bg = "#090A0B" if is_dark else "#F5F5F3"
    fg = "#F2F4F7" if is_dark else "#090A0B"
    card_bg = "#111214" if is_dark else "#FFFFFF"
    border = "#2E3138" if is_dark else "#D6D8DD"
    muted = "#8D94A1" if is_dark else "#525866"
    btn_bg = "#F2F4F7" if is_dark else "#090A0B"
    btn_fg = "#090A0B" if is_dark else "#F5F5F3"

    if status_code == 504:
        badge_txt = "504 · 响应超时" if is_zh else "504 · Upstream Timeout"
        heading = f"{safe_label} 响应超时" if is_zh else f"{safe_label} timed out"
        hint = (
            "上游服务在超时窗口内未返回首字节，请稍后重试或检查任务日志。"
            if is_zh
            else "The upstream tool did not respond before the timeout window elapsed. Retry or check tool logs."
        )
        code_line = f"tool={safe_key} · upstream timeout"
    elif status_code == 502:
        badge_txt = "502 · 网关错误" if is_zh else "502 · Bad Gateway"
        heading = f"{safe_label} 上游协议异常" if is_zh else f"{safe_label} returned an invalid response"
        hint = (
            "上游工具连接意外断开或返回了无效响应，请刷新重试。"
            if is_zh
            else "The upstream tool closed unexpectedly or returned an invalid protocol response."
        )
        code_line = f"tool={safe_key} · upstream bad gateway"
    else:
        badge_txt = "503 · 服务未就绪" if is_zh else "503 · Upstream Offline"
        heading = f"{safe_label} 尚未就绪" if is_zh else f"{safe_label} is not running yet"
        if target.requires_gpu:
            hint = (
                "请先在控制台启动 GPU 会话，并在工具台部署并开启该工具。"
                if is_zh
                else "Start a GPU session in the Cockpit and launch this tool from the Tool Launchpad."
            )
        else:
            hint = (
                "本地 0-CU Marimo 实验室服务当前未就绪，请稍后重试或返回工具台检查连接。"
                if is_zh
                else "The local 0-CU Marimo lab service is currently offline. Return to Tool Launchpad to check connection status."
            )
        code_line = f"tool={safe_key} · upstream offline"

    open_cta = "打开工具台" if is_zh else "Open Tool Launchpad"
    retry_cta = "重试" if is_zh else "Retry"
    title_suffix = "未就绪" if is_zh else "Offline"

    return f"""<!DOCTYPE html>
<html lang="{'zh-CN' if is_zh else 'en'}" data-theme="{'dark' if is_dark else 'light'}">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="theme-color" id="lab-theme-color" content="{bg}" />
  <link rel="icon" type="image/png" sizes="32x32" href="/favicon-32.png" />
  <link rel="icon" type="image/svg+xml" href="/favicon.svg" />
  <title>{safe_label} — {title_suffix} | colab_easy2use</title>
  <style>
    :root {{ color-scheme: {'dark' if is_dark else 'light'}; }}
    body {{
      margin: 0; font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: {bg}; color: {fg}; min-height: 100vh;
      display: flex; align-items: center; justify-content: center; padding: 24px;
    }}
    .card {{
      max-width: 520px; width: 100%; background: {card_bg}; border: 1px solid {border};
      border-radius: 12px; padding: 28px;
    }}
    .badge {{
      display: inline-block; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11px; font-weight: 600; letter-spacing: .04em;
      text-transform: uppercase; padding: 4px 10px; border-radius: 999px;
      background: rgba(194, 65, 12, 0.12); color: {'#F97316' if is_dark else '#C2410C'};
      border: 1px solid rgba(194, 65, 12, 0.35);
    }}
    h1 {{ margin: 14px 0 8px; font-size: 20px; color: {fg}; }}
    p {{ margin: 0 0 14px; line-height: 1.6; color: {muted}; font-size: 14px; }}
    code {{
      display: block; background: {bg}; border: 1px solid {border}; border-radius: 8px;
      padding: 10px 12px; font-size: 12px; color: {muted}; margin-bottom: 18px; word-break: break-word;
    }}
    .actions {{ display: flex; gap: 10px; flex-wrap: wrap; }}
    a, button {{
      cursor: pointer; text-decoration: none; font-size: 14px; font-weight: 600;
      padding: 10px 16px; border-radius: 8px; border: 1px solid transparent; min-height: 44px;
      display: inline-flex; align-items: center; justify-content: center;
    }}
    .primary {{ background: {btn_bg}; color: {btn_fg}; }}
    .secondary {{ background: transparent; color: {fg}; border-color: {border}; }}
  </style>
</head>
<body>
  <main class="card">
    <span class="badge">{badge_txt}</span>
    <h1>{heading}</h1>
    <p>{html.escape(hint)}</p>
    <code>{code_line}</code>
    <div class="actions">
      <a class="primary" href="/tools">{open_cta}</a>
      <button class="secondary" onclick="window.location.reload()">{retry_cta}</button>
    </div>
  </main>
</body>
</html>"""


def _resolve_proxy_timeouts(
    target: ProxyTarget,
    request: Request,
    upstream_path: str,
    cfg: Any | None,
) -> tuple[dict[str, float | None], float | None]:
    """Resolve per-tool httpx timeouts + optional first-byte deadline for explicit SSE routes (BP-OPS-MAJ-03)."""
    connect_s = float(getattr(cfg, "proxy_connect_timeout_s", 3.0) or 3.0)
    pool_s = float(getattr(cfg, "proxy_pool_timeout_s", 10.0) or 10.0)
    write_s = float(getattr(cfg, "proxy_write_timeout_s", 120.0) or 120.0)
    default_read_s = float(getattr(cfg, "proxy_read_timeout_s", 120.0) or 120.0)
    inf_read_s = float(getattr(cfg, "proxy_inference_read_timeout_s", 300.0) or 300.0)
    llama_read_s = float(getattr(cfg, "proxy_llama_read_timeout_s", 600.0) or 600.0)

    accept = (request.headers.get("accept") or "").lower()
    lower_path = (upstream_path or "").lower().rstrip("/")
    is_explicit_sse = "text/event-stream" in accept or any(
        lower_path.endswith(suffix) for suffix in _SSE_STREAM_PATH_SUFFIXES
    )

    if target.key == "llama":
        base_read_s = llama_read_s
    elif target.key in {"comfy", "webui"}:
        base_read_s = inf_read_s
    else:
        base_read_s = default_read_s

    if is_explicit_sse:
        return (
            {"connect": connect_s, "read": None, "write": write_s, "pool": pool_s},
            min(base_read_s, 60.0),
        )
    return (
        {"connect": connect_s, "read": base_read_s, "write": write_s, "pool": pool_s},
        None,
    )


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


async def _bounded_body_iter(request: Request, max_bytes: int):
    """Stream large/chunked request bodies without buffering >256 KiB in RAM."""
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise _BodyTooLargeError()
        yield chunk


async def proxy_http_request(
    request: Request,
    target: ProxyTarget,
    subpath: str,
    *,
    transport: httpx.AsyncHTTPTransport | None = None,
    auth_backend: Any | None = None,
    verify_binding: Callable[[], bool] | None = None,
    on_activity: Callable[[str], None] | None = None,
    sanitized_subpath: str | None = None,
    request_id: str = "",
) -> Response:
    """Forward an HTTP request via per-(session_id, generation) stateless loopback transport (BP-OPS-MAJ-03)."""
    if sanitized_subpath is not None:
        sanitized = sanitized_subpath
    else:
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
    content_length_hdr = request.headers.get("content-length")
    parsed_cl: int | None = None
    if content_length_hdr:
        try:
            parsed_cl = int(content_length_hdr)
        except ValueError:
            parsed_cl = None
    if parsed_cl is not None and parsed_cl > max_bytes:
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

    use_streaming_body = (
        request.method.upper() not in {"GET", "HEAD", "DELETE", "OPTIONS"}
        and (parsed_cl is None or parsed_cl > _STREAM_BODY_THRESHOLD_BYTES)
    )
    body_content: Any
    if use_streaming_body:
        body_content = _bounded_body_iter(request, max_bytes)
    else:
        try:
            body_content = await _read_bounded_request_body(request, max_bytes)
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
    if target.key == "marimo" and upstream_path in _MARIMO_PREF_ENTRY_PATHS:
        query = inject_marimo_ui_prefs_query(query, request.cookies)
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
    from ..auth.middleware import _request_effective_scheme

    app_state_obj = getattr(getattr(getattr(request, "app", None), "state", None), "app_state", None)
    cfg = getattr(app_state_obj, "config", None)
    trusted_proxies = getattr(cfg, "trusted_proxies", ("127.0.0.1/32", "::1/128"))
    fwd_headers["X-Forwarded-Prefix"] = f"/{target.key}"
    fwd_headers["X-Forwarded-Proto"] = _request_effective_scheme(request, trusted_proxies)
    safe_host = validate_safe_host(request.headers.get("host"))
    if safe_host:
        fwd_headers["X-Forwarded-Host"] = safe_host

    owns_transport = transport is None
    active_transport = transport or httpx.AsyncHTTPTransport(
        trust_env=False,
        limits=_PROXY_POOL_LIMITS,
    )

    timeout_ext, sse_first_byte_s = _resolve_proxy_timeouts(target, request, upstream_path, cfg)
    upstream_req = httpx.Request(
        method=request.method,
        url=upstream_url,
        headers=fwd_headers,
        content=body_content,
        extensions={"timeout": timeout_ext},
    )

    theme_cookie = (request.cookies.get("colab_theme") or "").strip().lower()
    theme = "dark" if theme_cookie == "dark" else "light"
    lang_cookie = (request.cookies.get("colab_lang") or "en").strip().lower()
    accept = (request.headers.get("accept") or "").lower()
    prefers_json = "application/json" in accept and "text/html" not in accept

    try:
        coro = active_transport.handle_async_request(upstream_req)
        if sse_first_byte_s is not None:
            upstream_resp = await asyncio.wait_for(coro, timeout=sse_first_byte_s)
        else:
            upstream_resp = await coro
    except _BodyTooLargeError:
        if owns_transport:
            await active_transport.aclose()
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
    except (httpx.ReadTimeout, httpx.WriteTimeout, asyncio.TimeoutError) as exc:
        # BP-OPS-MAJ-03: Pre-header ReadTimeout/WriteTimeout -> 504 with NO Retry-After header!
        logger.warning("Proxy upstream timeout for tool=%s err=%s", target.key, type(exc).__name__)
        if owns_transport:
            await active_transport.aclose()
        if prefers_json:
            return JSONResponse(
                status_code=504,
                content={
                    "error": {
                        "code": "upstream_timeout",
                        "message": f"{target.label} timed out before sending response headers",
                        "details": {"tool": target.key},
                    },
                    "request_id": request_id,
                },
            )
        return HTMLResponse(
            content=render_offline_html(target, theme=theme, lang=lang_cookie, status_code=504),
            status_code=504,
        )
    except httpx.PoolTimeout as exc:
        logger.warning("Proxy upstream pool busy for tool=%s: %s", target.key, type(exc).__name__)
        if owns_transport:
            await active_transport.aclose()
        busy_headers = {"Retry-After": "2", "X-Colab-Upstream-State": "busy"}
        if prefers_json:
            return JSONResponse(
                status_code=503,
                headers=busy_headers,
                content={
                    "error": {
                        "code": "upstream_pool_busy",
                        "message": f"{target.label} connection pool is temporarily busy",
                        "details": {"tool": target.key},
                    },
                    "request_id": request_id,
                },
            )
        return HTMLResponse(
            content=render_offline_html(target, theme=theme, lang=lang_cookie, status_code=503),
            status_code=503,
            headers=busy_headers,
        )
    except (httpx.ConnectError, httpx.ConnectTimeout, OSError) as exc:
        logger.debug("Proxy upstream offline for tool=%s: %s", target.key, type(exc).__name__)
        if owns_transport:
            await active_transport.aclose()
        offline_headers = {
            "Retry-After": "3",
            "X-Colab-Upstream-State": "offline",
        }
        if prefers_json:
            return JSONResponse(
                status_code=503,
                headers=offline_headers,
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
            content=render_offline_html(target, theme=theme, lang=lang_cookie, status_code=503),
            status_code=503,
            headers=offline_headers,
        )
    except httpx.HTTPError as exc:
        logger.warning("Proxy upstream protocol error for tool=%s: %s", target.key, type(exc).__name__)
        if owns_transport:
            await active_transport.aclose()
        if prefers_json:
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
        return HTMLResponse(
            content=render_offline_html(target, theme=theme, lang=lang_cookie, status_code=502),
            status_code=502,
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

    blocked_cookie_names = {SESSION_COOKIE_NAME} | set(_PORTAL_ISOLATED_COOKIES) | set(extra_cookies)
    resp_headers = strip_hop_by_hop_headers(upstream_resp.headers, is_request=False)
    existing_csp: str | None = None
    for k in list(resp_headers.keys()):
        kl = k.lower()
        if kl in {
            "set-cookie",
            "location",
            "x-content-type-options",
            "referrer-policy",
            "cross-origin-opener-policy",
        }:
            resp_headers.pop(k, None)
        elif kl == "content-security-policy":
            existing_csp = resp_headers.pop(k, None)
    if rewritten_location is not None:
        resp_headers["Location"] = rewritten_location

    # Force security isolation headers on EVERY proxied response (cannot be weakened by upstream)
    resp_headers["X-Content-Type-Options"] = "nosniff"
    resp_headers["Referrer-Policy"] = "same-origin"
    resp_headers["Cross-Origin-Opener-Policy"] = "same-origin"
    resp_headers["Content-Security-Policy"] = _enforce_frame_ancestors_csp(existing_csp)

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
        last_act_mono = 0.0
        try:
            if upstream_resp.is_stream_consumed:
                if upstream_resp.content:
                    if on_activity is not None:
                        with contextlib.suppress(Exception):
                            on_activity(f"proxy:{target.key}")
                    yield upstream_resp.content
            else:
                async for chunk in upstream_resp.aiter_raw():
                    if chunk and on_activity is not None:
                        now_m = time.monotonic()
                        if (now_m - last_act_mono) >= 2.0:
                            last_act_mono = now_m
                            with contextlib.suppress(Exception):
                                on_activity(f"proxy:{target.key}")
                    yield chunk
        except (httpx.HTTPError, OSError) as exc:
            # BP-OPS-MAJ-03: Post-header error — log sanitized cause, terminate stream, never re-send status code
            logger.warning(
                "Proxy response stream interrupted for tool=%s err=%s",
                target.key,
                type(exc).__name__,
            )
        finally:
            with contextlib.suppress(Exception):
                await upstream_resp.aclose()
            if owns_transport:
                with contextlib.suppress(Exception):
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
