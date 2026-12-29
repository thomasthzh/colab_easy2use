"""Read-only Marimo 0.26.1 Dual-Lab ASGI Launcher with Outer Origin, Auth, Cookie & Healthz Middleware.

Security & Operational Contract (Blueprint C-05 / BP-OPS-BLK-05):
- Uses `marimo.create_asgi_app(include_code=False)` (SessionMode.RUN) with EXPLICIT static mounts ONLY:
    - `/marimo/lora`      -> `notebooks/01_lora_and_gpu_lab.py`
    - `/marimo/diffusion` -> `notebooks/02_diffusion_and_quant_lab.py`
- Zero `marimo edit`, zero dynamic directory scanning, zero wildcard `allow_origins=("*",)` exposure.
- Outer pure-ASGI `MarimoLabSecurityMiddleware` enforces:
    1. Strict `Origin` allowlist on HTTP and WebSocket upgrades (never wildcard `*` or `null`).
    2. Optional internal access token auth (`COLAB_MARIMO_INTERNAL_TOKEN`).
    3. Cookie scrubbing (`allowed_proxy_cookies=()` strips all auth/session cookies before Marimo).
    4. Defense-in-depth blocking of edit/code/file-write endpoints & dot-segment traversal.
    5. Clean bilingual Swiss Lab `/marimo/` index page linking both labs & returning to Workbench.
    6. Dynamic `/marimo/healthz` JSON reflecting real on-disk + syntax + mount readiness of both notebooks.
- Preserves full `/marimo/{lora,diffusion}` prefix across HTTP and WebSocket (`/marimo/{lora,diffusion}/ws`).
"""

from __future__ import annotations

import ast
import hmac
import html
import json
import os
import posixpath
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Mapping
from urllib.parse import parse_qs, parse_qsl, urlencode, urlparse

def _load_lab_version() -> str:
    try:
        from colab_easy2use import __version__

        if isinstance(__version__, str) and __version__.strip():
            return __version__.strip()
    except ImportError:
        pass
    import tomllib

    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    return str(data["project"]["version"]).strip()


MARIMO_LAB_VERSION: str = _load_lab_version()
NOTEBOOKS_DIR: Path = Path(__file__).resolve().parent
LORA_NOTEBOOK: Path = NOTEBOOKS_DIR / "01_lora_and_gpu_lab.py"
DIFFUSION_NOTEBOOK: Path = NOTEBOOKS_DIR / "02_diffusion_and_quant_lab.py"

ASGIApp = Callable[
    [dict[str, Any], Callable[[], Awaitable[dict[str, Any]]], Callable[[dict[str, Any]], Awaitable[None]]],
    Awaitable[None],
]

_FORBIDDEN_EDIT_SUBPATHS: tuple[str, ...] = (
    "/api/kernel/save",
    "/api/kernel/read_code",
    "/api/kernel/rename",
    "/api/kernel/copy",
    "/api/kernel/code_mode",
    "/api/files/",
    "/api/home/",
    "/api/ai/",
    "/api/packages/",
)

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})

# Syntax validation cache keyed by resolved path -> (mtime_ns, size, valid_bool)
_SYNTAX_CACHE: dict[str, tuple[int, int, bool]] = {}


def normalize_origin(raw: str | None) -> str | None:
    """Normalize an HTTP(S) Origin to `scheme://host[:port]` (default ports omitted). Rejects `*` and `null`."""
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned or cleaned == "*" or cleaned.lower() == "null":
        return None
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        return None
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment or parsed.username or parsed.password:
        return None
    host = parsed.hostname.lower()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = parsed.port
    except ValueError:
        return None
    default_port = 443 if scheme == "https" else 80
    if port is None or port == default_port:
        return f"{scheme}://{host}"
    return f"{scheme}://{host}:{port}"


def build_allowed_origins(
    explicit_origins: Iterable[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    marimo_port: int | None = None,
    workbench_port: int | None = None,
) -> frozenset[str]:
    """Build normalized Origin allowlist from explicit args or env (never returns `*`)."""
    out: set[str] = set()
    if explicit_origins is not None:
        for raw in explicit_origins:
            norm = normalize_origin(raw)
            if norm:
                out.add(norm)
        return frozenset(out)

    src = env if env is not None else os.environ
    for key in ("COLAB_MARIMO_ALLOWED_ORIGINS", "COLAB_PUBLIC_ORIGIN", "COLAB_CORS_ORIGINS"):
        raw_val = src.get(key, "")
        for part in raw_val.split(","):
            norm = normalize_origin(part)
            if norm:
                out.add(norm)

    eff_marimo_port = marimo_port
    if eff_marimo_port is None:
        try:
            eff_marimo_port = int(src.get("COLAB_MARIMO_PORT", "18781"))
        except ValueError:
            eff_marimo_port = 18781
    eff_wb_port = workbench_port
    if eff_wb_port is None:
        try:
            eff_wb_port = int(src.get("COLAB_PORT", "18780"))
        except ValueError:
            eff_wb_port = 18780

    for port in (eff_marimo_port, eff_wb_port):
        if 1 <= port <= 65535:
            out.add(f"http://127.0.0.1:{port}")
            out.add(f"http://localhost:{port}")
            out.add(f"http://[::1]:{port}")

    return frozenset(out)


def _check_single_notebook(path: Path, mounted: bool) -> str:
    """Return real readiness state ('ready', 'missing', or 'error') for a notebook file."""
    if not mounted:
        return "missing"
    try:
        st = path.stat()
    except OSError:
        return "missing"
    if not path.is_file() or path.suffix.lower() != ".py":
        return "missing"
    cache_key = str(path.resolve())
    cached = _SYNTAX_CACHE.get(cache_key)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return "ready" if cached[2] else "error"
    try:
        src = path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(path))
        ok = "marimo.App" in src
    except Exception:
        ok = False
    _SYNTAX_CACHE[cache_key] = (st.st_mtime_ns, st.st_size, ok)
    return "ready" if ok else "error"


def check_notebook_readiness(
    notebooks: Mapping[str, Path],
    mounted_keys: Iterable[str] = ("lora", "diffusion"),
    *,
    version: str = MARIMO_LAB_VERSION,
) -> dict[str, Any]:
    """Dynamically verify that both required Marimo lab notebooks exist, parse cleanly, and are mounted."""
    mounted_set = frozenset(mounted_keys)
    nb_status: dict[str, str] = {}
    for key in ("lora", "diffusion"):
        nb_path = notebooks.get(key)
        if nb_path is None:
            nb_status[key] = "missing"
        else:
            nb_status[key] = _check_single_notebook(Path(nb_path), key in mounted_set)

    all_ready = all(nb_status.get(k) == "ready" for k in ("lora", "diffusion"))
    return {
        "ok": all_ready,
        "status": "ok" if all_ready else "degraded",
        "mode": "run",
        "include_code": False,
        "version": version,
        "notebooks": nb_status,
    }


def _header_get(headers: list[tuple[bytes, bytes]], name: bytes) -> str | None:
    target = name.lower()
    for k, v in headers:
        if k.lower() == target:
            return v.decode("latin-1", errors="replace").strip()
    return None


def _resolve_ui_prefs(
    headers: list[tuple[bytes, bytes]],
    query_string: bytes,
) -> tuple[str, str]:
    """Resolve effective (theme, lang) using unified Cookie > outer Query > nested `query_params` > Default."""
    qs = parse_qs(query_string.decode("utf-8", errors="replace"))
    nested_raw = (qs.get("query_params") or [""])[0] or ""
    nested_qs = parse_qs(nested_raw) if nested_raw else {}
    cookies = _parse_cookies(_header_get(headers, b"cookie"))

    c_theme = (cookies.get("colab_theme") or "").strip().lower()
    q_theme = ((qs.get("ui_theme") or [""])[0] or "").strip().lower()
    n_theme = ((nested_qs.get("ui_theme") or [""])[0] or "").strip().lower()
    if c_theme in {"light", "dark"}:
        theme = c_theme
    elif q_theme in {"light", "dark"}:
        theme = q_theme
    elif n_theme in {"light", "dark"}:
        theme = n_theme
    else:
        theme = "light"

    c_lang = (cookies.get("colab_lang") or "").strip().lower()
    q_lang = ((qs.get("ui_lang") or [""])[0] or "").strip().lower()
    n_lang = ((nested_qs.get("ui_lang") or [""])[0] or "").strip().lower()
    if c_lang.startswith("zh"):
        lang = "zh"
    elif c_lang.startswith("en"):
        lang = "en"
    elif q_lang.startswith("zh"):
        lang = "zh"
    elif q_lang.startswith("en"):
        lang = "en"
    elif n_lang.startswith("zh"):
        lang = "zh"
    elif n_lang.startswith("en"):
        lang = "en"
    else:
        lang = "en"
    return theme, lang


def _inject_ui_prefs_query(
    query_string: bytes,
    theme: str,
    lang: str,
    *,
    include_nested_query_params: bool = False,
) -> bytes:
    """Replace/inject canonical `ui_theme`/`ui_lang` in outer query AND Marimo 0.26.1 nested `query_params`.

    Marimo's `ws_session_connector._extract_query_params()` reads notebook `mo.query_params()` exclusively
    from the URL-encoded `query_params` parameter on the WebSocket scope.
    """
    outer_kept: list[tuple[str, str]] = []
    existing_nested: list[str] = []
    for k, v in parse_qsl(query_string.decode("utf-8", errors="replace"), keep_blank_values=True):
        if k in {"ui_theme", "ui_lang"}:
            continue
        if k == "query_params":
            existing_nested.append(v)
            continue
        outer_kept.append((k, v))

    outer_kept.append(("ui_theme", theme))
    outer_kept.append(("ui_lang", lang))

    if include_nested_query_params or existing_nested:
        inner_kept: list[tuple[str, str]] = []
        for raw_nested in existing_nested:
            for ik, iv in parse_qsl(raw_nested, keep_blank_values=True):
                if ik not in {"ui_theme", "ui_lang"}:
                    inner_kept.append((ik, iv))
        inner_kept.append(("ui_theme", theme))
        inner_kept.append(("ui_lang", lang))
        outer_kept.append(("query_params", urlencode(inner_kept, doseq=False)))

    return urlencode(outer_kept, doseq=False).encode("utf-8")


def _parse_cookies(cookie_header: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not cookie_header:
        return out
    for part in cookie_header.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            k_clean = k.strip()
            if k_clean:
                out[k_clean] = v.strip()
    return out


def _filter_cookie_header(
    headers: list[tuple[bytes, bytes]],
    allowed_cookie_names: frozenset[str],
) -> list[tuple[bytes, bytes]]:
    """Strip all cookies except those explicitly allowlisted (`allowed_proxy_cookies=()` strips all)."""
    filtered: list[tuple[bytes, bytes]] = []
    for k, v in headers:
        if k.lower() != b"cookie":
            filtered.append((k, v))
            continue
        if not allowed_cookie_names:
            continue
        raw = v.decode("latin-1", errors="replace")
        kept: list[str] = []
        for part in raw.split(";"):
            if "=" not in part:
                continue
            ck, cv = part.split("=", 1)
            if ck.strip() in allowed_cookie_names:
                kept.append(f"{ck.strip()}={cv.strip()}")
        if kept:
            filtered.append((k, "; ".join(kept).encode("latin-1")))
    return filtered


def render_marimo_index_html(*, theme: str = "light", lang: str = "en") -> str:
    """Render clean Swiss Lab dual-lab portal index at /marimo/ with PNG-first favicons & single theme-color."""
    is_dark = theme == "dark"
    is_zh = lang == "zh"
    bg = "#090A0B" if is_dark else "#F5F5F3"
    surface = "#111214" if is_dark else "#FFFFFF"
    ink = "#F4F4F5" if is_dark else "#18181B"
    muted = "#A1A1AA" if is_dark else "#52525B"
    border = "#2E3138" if is_dark else "#D4D4D8"
    accent = "#F97316" if is_dark else "#B53808"
    badge_bg = "#14532D" if is_dark else "#DCFCE7"
    badge_ink = "#86EFAC" if is_dark else "#137333"
    theme_hex = "#090A0B" if is_dark else "#F5F5F3"
    q_suffix = f"?ui_theme={'dark' if is_dark else 'light'}&ui_lang={'zh' if is_zh else 'en'}"

    title = "0-CU Marimo 交互实验室 — colab_easy2use" if is_zh else "0-CU Marimo Interactive Labs — colab_easy2use"
    heading = "0-CU 交互式 AI 原理实验室" if is_zh else "0-CU Interactive AI Labs"
    subtitle = (
        "只读 RUN 模式双实验室，零云端算力消耗，与工作台数学引擎保持严格同源一致。"
        if is_zh
        else "Read-only RUN-mode dual labs running locally at 0 CU with single-source-of-truth workbench math."
    )
    back_label = "返回工作台" if is_zh else "Back to Workbench"
    tools_label = "工具面板" if is_zh else "Tools"
    lora_title = "LoRA 与 GPU 显存实验室" if is_zh else "LoRA & GPU VRAM Lab"
    lora_desc = (
        "异构 LoRA / rsLoRA 精确参数双求和、7 模块选择、GiB 校准显存拆解与 5-GPU 硬件门控。"
        if is_zh
        else "Exact heterogeneous LoRA / rsLoRA parameter math, 7-module selection, GiB-calibrated VRAM breakdown, and 5-GPU hardware gating."
    )
    diff_title = "扩散调度与量化实验室" if is_zh else "Diffusion & Quantization Lab"
    diff_desc = (
        "VP Log-SNR 曲线、SDXL / FLUX / Wan2.1 视频显存与耗时报价、以及 1% 离群值 INT8 vs NF4 对比。"
        if is_zh
        else "VP log-SNR schedule curves, SDXL / FLUX / Wan2.1 video VRAM-gated quoting, and 1% outlier INT8 vs block-64 NF4 analysis."
    )
    open_cta = "进入实验室 →" if is_zh else "Open Lab →"

    return f"""<!DOCTYPE html>
<html lang="{'zh-CN' if is_zh else 'en'}" data-theme="{'dark' if is_dark else 'light'}">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <link rel="icon" type="image/png" sizes="32x32" href="/favicon-32.png" />
  <link rel="icon" type="image/svg+xml" href="/favicon.svg" />
  <meta name="theme-color" id="lab-theme-color" content="{theme_hex}" />
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 24px 16px; min-height: 100vh;
      background: {bg}; color: {ink};
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.5;
    }}
    .wrap {{ max-width: 920px; margin: 0 auto; }}
    .nav {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 24px; flex-wrap: wrap; }}
    .nav-links {{ display: flex; gap: 10px; align-items: center; }}
    .btn-link {{
      display: inline-flex; align-items: center; padding: 7px 14px; border-radius: 8px;
      border: 1px solid {border}; background: {surface}; color: {ink};
      text-decoration: none; font-size: 13px; font-weight: 600;
    }}
    .btn-link:hover {{ border-color: {accent}; }}
    .pill {{
      display: inline-block; padding: 3px 10px; border-radius: 999px;
      background: {badge_bg}; color: {badge_ink}; font-size: 12px; font-weight: 700;
    }}
    h1 {{ margin: 0 0 8px; font-size: 24px; letter-spacing: -0.02em; }}
    .sub {{ margin: 0 0 24px; color: {muted}; font-size: 14px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }}
    .card {{
      display: flex; flex-direction: column; justify-content: space-between;
      padding: 20px; border-radius: 12px; border: 1px solid {border}; background: {surface};
      text-decoration: none; color: inherit;
    }}
    .card:hover {{ border-color: {accent}; }}
    .card h2 {{ margin: 0 0 8px; font-size: 18px; }}
    .card p {{ margin: 0 0 16px; color: {muted}; font-size: 14px; }}
    .cta {{ color: {accent}; font-weight: 700; font-size: 14px; }}
  </style>
</head>
<body>
  <main class="wrap">
    <nav class="nav" aria-label="Workbench navigation">
      <div class="nav-links">
        <a class="btn-link" href="/">← {html.escape(back_label)}</a>
        <a class="btn-link" href="/tools">{html.escape(tools_label)}</a>
      </div>
      <span class="pill">0 CU · READ-ONLY RUN MODE</span>
    </nav>
    <h1>{html.escape(heading)}</h1>
    <p class="sub">{html.escape(subtitle)}</p>
    <section class="grid">
      <a class="card" href="/marimo/lora/{q_suffix}">
        <div>
          <h2>{html.escape(lora_title)}</h2>
          <p>{html.escape(lora_desc)}</p>
        </div>
        <span class="cta">{html.escape(open_cta)}</span>
      </a>
      <a class="card" href="/marimo/diffusion/{q_suffix}">
        <div>
          <h2>{html.escape(diff_title)}</h2>
          <p>{html.escape(diff_desc)}</p>
        </div>
        <span class="cta">{html.escape(open_cta)}</span>
      </a>
    </section>
  </main>
</body>
</html>
"""


async def _send_http_response(
    send: Callable[[dict[str, Any]], Awaitable[None]],
    status: int,
    body: bytes,
    content_type: str,
    *,
    head_only: bool = False,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", content_type.encode("ascii")),
        (b"content-length", str(len(body)).encode("ascii")),
        (b"cache-control", b"no-store"),
        (b"x-content-type-options", b"nosniff"),
        (b"referrer-policy", b"same-origin"),
        (b"x-frame-options", b"SAMEORIGIN"),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": b"" if head_only else body})


async def _reject_ws(
    send: Callable[[dict[str, Any]], Awaitable[None]],
    code: int = 4403,
    reason: str = "Forbidden",
) -> None:
    await send({"type": "websocket.close", "code": code, "reason": reason})


class MarimoLabSecurityMiddleware:
    """Outer pure-ASGI security & healthz wrapper around Marimo's RUN-mode ASGI app."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        notebooks: Mapping[str, Path] | None = None,
        mounted_keys: Iterable[str] = ("lora", "diffusion"),
        allowed_origins: Iterable[str] | None = None,
        access_token: str | None = None,
        allowed_proxy_cookies: Iterable[str] = (),
        require_ws_origin: bool = True,
        version: str = MARIMO_LAB_VERSION,
    ) -> None:
        self.app = app
        self.notebooks: dict[str, Path] = (
            {str(k): Path(v) for k, v in notebooks.items()}
            if notebooks is not None
            else {"lora": LORA_NOTEBOOK, "diffusion": DIFFUSION_NOTEBOOK}
        )
        self.mounted_keys: frozenset[str] = frozenset(mounted_keys)
        self.allowed_origins: frozenset[str] = build_allowed_origins(allowed_origins)
        self.access_token: str | None = (
            access_token.strip()
            if isinstance(access_token, str) and access_token.strip()
            else (os.environ.get("COLAB_MARIMO_INTERNAL_TOKEN") or "").strip() or None
        )
        self.allowed_proxy_cookies: frozenset[str] = frozenset(
            c.strip() for c in allowed_proxy_cookies if c and c.strip()
        )
        self.require_ws_origin: bool = bool(require_ws_origin)
        self.version: str = version

    def _is_origin_allowed(self, origin_header: str | None, scope: dict[str, Any]) -> bool:
        if origin_header is None:
            return scope.get("type") != "websocket" or not self.require_ws_origin
        norm = normalize_origin(origin_header)
        if norm is None:
            return False
        if norm in self.allowed_origins:
            return True
        # Also allow exact same-origin match against request Host for non-explicit loopback setups.
        headers = list(scope.get("headers") or [])
        host_hdr = _header_get(headers, b"host")
        if host_hdr:
            scheme = "https" if scope.get("scheme") in {"https", "wss"} else "http"
            host_origin = normalize_origin(f"{scheme}://{host_hdr}")
            if host_origin and norm == host_origin:
                parsed_host = urlparse(host_origin).hostname or ""
                if parsed_host in _LOOPBACK_HOSTS:
                    return True
        return False

    def _is_token_authorized(self, headers: list[tuple[bytes, bytes]]) -> bool:
        if not self.access_token:
            return True
        presented = _header_get(headers, b"x-colab-marimo-token")
        if not presented:
            auth_hdr = _header_get(headers, b"authorization") or ""
            if auth_hdr.lower().startswith("bearer "):
                presented = auth_hdr[7:].strip()
        if not presented:
            return False
        return hmac.compare_digest(presented.encode("utf-8"), self.access_token.encode("utf-8"))

    @staticmethod
    def _is_loopback_client(scope: dict[str, Any]) -> bool:
        client = scope.get("client")
        if not client or not isinstance(client, (tuple, list)):
            return False
        host = str(client[0] or "").strip().lower()
        return host in _LOOPBACK_HOSTS

    @staticmethod
    def _has_unsafe_path(raw_path: str) -> bool:
        if "\\" in raw_path or "\x00" in raw_path:
            return True
        segments = raw_path.split("/")
        if any(seg in {"..", "."} for seg in segments):
            return True
        return False

    @staticmethod
    def _is_forbidden_edit_path(norm_path: str) -> bool:
        low = norm_path.lower()
        return any(marker in low for marker in _FORBIDDEN_EDIT_SUBPATHS)

    @staticmethod
    def _is_allowed_lab_mount(norm_path: str) -> bool:
        return (
            norm_path == "/marimo/lora"
            or norm_path.startswith("/marimo/lora/")
            or norm_path == "/marimo/diffusion"
            or norm_path.startswith("/marimo/diffusion/")
        )

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        scope_type = scope.get("type")
        if scope_type == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope_type not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        raw_path = str(scope.get("path") or "/")
        headers = list(scope.get("headers") or [])
        method = str(scope.get("method") or "GET").upper() if scope_type == "http" else "WS"
        head_only = method == "HEAD"

        if self._has_unsafe_path(raw_path):
            if scope_type == "websocket":
                await _reject_ws(send, code=4404, reason="Not found")
            else:
                await _send_http_response(
                    send,
                    404,
                    json.dumps({"error": "not_found"}).encode("utf-8"),
                    "application/json; charset=utf-8",
                    head_only=head_only,
                )
            return

        norm_path = posixpath.normpath(raw_path)
        if raw_path.endswith("/") and norm_path != "/":
            norm_path += "/"

        # 1. Dynamic /marimo/healthz (reflects real on-disk + syntax + mount readiness)
        if scope_type == "http" and norm_path in {"/marimo/healthz", "/marimo/healthz/"}:
            if method not in {"GET", "HEAD"}:
                await _send_http_response(
                    send,
                    405,
                    json.dumps({"error": "method_not_allowed"}).encode("utf-8"),
                    "application/json; charset=utf-8",
                    head_only=head_only,
                )
                return
            origin_hdr = _header_get(headers, b"origin")
            if origin_hdr is not None and not self._is_origin_allowed(origin_hdr, scope):
                await _send_http_response(
                    send,
                    403,
                    json.dumps({"error": "origin_not_allowed"}).encode("utf-8"),
                    "application/json; charset=utf-8",
                    head_only=head_only,
                )
                return
            if not self._is_loopback_client(scope) and not self._is_token_authorized(headers):
                await _send_http_response(
                    send,
                    403,
                    json.dumps({"error": "forbidden"}).encode("utf-8"),
                    "application/json; charset=utf-8",
                    head_only=head_only,
                )
                return
            report = check_notebook_readiness(
                self.notebooks, self.mounted_keys, version=self.version
            )
            status_code = 200 if report["ok"] else 503
            await _send_http_response(
                send,
                status_code,
                json.dumps(report, separators=(",", ":")).encode("utf-8"),
                "application/json; charset=utf-8",
                head_only=head_only,
            )
            return

        # 2. Strict Origin validation on HTTP (when Origin header is present) & ALL WebSockets
        origin_hdr = _header_get(headers, b"origin")
        if not self._is_origin_allowed(origin_hdr, scope):
            if scope_type == "websocket":
                await _reject_ws(send, code=4403, reason="Origin not allowed")
            else:
                await _send_http_response(
                    send,
                    403,
                    json.dumps({"error": "origin_not_allowed"}).encode("utf-8"),
                    "application/json; charset=utf-8",
                    head_only=head_only,
                )
            return

        # 3. Optional internal access token auth
        if not self._is_token_authorized(headers):
            if scope_type == "websocket":
                await _reject_ws(send, code=4403, reason="Unauthorized")
            else:
                await _send_http_response(
                    send,
                    403,
                    json.dumps({"error": "forbidden"}).encode("utf-8"),
                    "application/json; charset=utf-8",
                    head_only=head_only,
                )
            return

        # 4. Bilingual Swiss Lab /marimo/ index page
        if scope_type == "http" and norm_path in {"/marimo", "/marimo/"}:
            if method not in {"GET", "HEAD"}:
                await _send_http_response(
                    send,
                    405,
                    json.dumps({"error": "method_not_allowed"}).encode("utf-8"),
                    "application/json; charset=utf-8",
                    head_only=head_only,
                )
                return
            theme, lang = _resolve_ui_prefs(headers, scope.get("query_string") or b"")
            page = render_marimo_index_html(theme=theme, lang=lang).encode("utf-8")
            await _send_http_response(
                send,
                200,
                page,
                "text/html; charset=utf-8",
                head_only=head_only,
            )
            return

        # 5. Reject any non-mounted path or edit/source API path (defense-in-depth over RUN mode)
        if not self._is_allowed_lab_mount(norm_path):
            if scope_type == "websocket":
                await _reject_ws(send, code=4404, reason="Not found")
            else:
                await _send_http_response(
                    send,
                    404,
                    json.dumps({"error": "not_found"}).encode("utf-8"),
                    "application/json; charset=utf-8",
                    head_only=head_only,
                )
            return

        if self._is_forbidden_edit_path(norm_path):
            if scope_type == "websocket":
                await _reject_ws(send, code=4403, reason="Read-only run mode")
            else:
                await _send_http_response(
                    send,
                    403,
                    json.dumps({"error": "readonly_run_mode"}).encode("utf-8"),
                    "application/json; charset=utf-8",
                    head_only=head_only,
                )
            return

        # 6. Resolve Cookie-first UI prefs before scrubbing cookies (`allowed_proxy_cookies=()`),
        #    inject canonical `ui_theme`/`ui_lang` into forwarded query string (HTTP + WebSocket),
        #    and forward full `/marimo/{lora,diffusion}` prefix intact.
        eff_theme, eff_lang = _resolve_ui_prefs(headers, scope.get("query_string") or b"")
        scrubbed_headers = _filter_cookie_header(headers, self.allowed_proxy_cookies)
        forwarded_scope = dict(scope)
        forwarded_scope["headers"] = scrubbed_headers
        forwarded_scope["query_string"] = _inject_ui_prefs_query(
            scope.get("query_string") or b"",
            eff_theme,
            eff_lang,
            include_nested_query_params=(scope_type == "websocket"),
        )

        if scope_type == "websocket":
            await self.app(forwarded_scope, receive, send)
            return

        async def _send_with_security_headers(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                resp_headers = list(message.get("headers") or [])
                existing = {k.lower() for k, _ in resp_headers}
                if b"x-content-type-options" not in existing:
                    resp_headers.append((b"x-content-type-options", b"nosniff"))
                if b"referrer-policy" not in existing:
                    resp_headers.append((b"referrer-policy", b"same-origin"))
                if b"x-frame-options" not in existing:
                    resp_headers.append((b"x-frame-options", b"SAMEORIGIN"))
                message = {**message, "headers": resp_headers}
            await send(message)

        await self.app(forwarded_scope, receive, _send_with_security_headers)


def create_marimo_asgi_app(
    *,
    lora_notebook: str | Path | None = None,
    diffusion_notebook: str | Path | None = None,
    allowed_origins: Iterable[str] | None = None,
    access_token: str | None = None,
    allowed_proxy_cookies: Iterable[str] = (),
    require_ws_origin: bool = True,
    marimo_module: Any | None = None,
) -> MarimoLabSecurityMiddleware:
    """Build the hardened read-only Marimo dual-lab ASGI application.

    Mounts `/marimo/lora` and `/marimo/diffusion` via `marimo.create_asgi_app(include_code=False)`
    and wraps `.build()` in `MarimoLabSecurityMiddleware`.
    """
    lora_path = Path(lora_notebook) if lora_notebook is not None else LORA_NOTEBOOK
    diffusion_path = Path(diffusion_notebook) if diffusion_notebook is not None else DIFFUSION_NOTEBOOK

    mod = marimo_module
    if mod is None:
        import marimo as mod  # type: ignore[no-redef]

    builder = mod.create_asgi_app(include_code=False)
    mounted: list[str] = []
    if lora_path.is_file():
        builder = builder.with_app(path="/marimo/lora", root=str(lora_path))
        mounted.append("lora")
    if diffusion_path.is_file():
        builder = builder.with_app(path="/marimo/diffusion", root=str(diffusion_path))
        mounted.append("diffusion")

    inner_app = builder.build()
    return MarimoLabSecurityMiddleware(
        inner_app,
        notebooks={"lora": lora_path, "diffusion": diffusion_path},
        mounted_keys=mounted,
        allowed_origins=allowed_origins,
        access_token=access_token,
        allowed_proxy_cookies=allowed_proxy_cookies,
        require_ws_origin=require_ws_origin,
    )


def main() -> None:
    """Run the read-only Marimo dual-lab ASGI service on loopback via Uvicorn."""
    import uvicorn

    host = (os.environ.get("COLAB_MARIMO_HOST") or "127.0.0.1").strip() or "127.0.0.1"
    try:
        port = int(os.environ.get("COLAB_MARIMO_PORT", "18781"))
    except ValueError:
        port = 18781
    keep_alive_s = int(os.environ.get("COLAB_UVICORN_KEEP_ALIVE_S", "75"))
    graceful_s = int(os.environ.get("COLAB_UVICORN_GRACEFUL_SHUTDOWN_S", "2"))

    asgi_app = create_marimo_asgi_app()
    uvicorn.run(
        asgi_app,
        host=host,
        port=port,
        proxy_headers=False,
        timeout_keep_alive=keep_alive_s,
        timeout_graceful_shutdown=graceful_s,
        ws_ping_interval=20.0,
        ws_ping_timeout=20.0,
        access_log=False,
    )


if __name__ == "__main__":
    main()
