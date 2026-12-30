from __future__ import annotations

import asyncio
import inspect
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlparse

from fastapi import APIRouter, Request, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from ..auth.base import Principal
from ..auth.middleware import authenticate_websocket, make_error_response
from .health import _is_trusted_proxy_peer
from ..proxy.http import (
    ProxyTarget,
    ProxyTransportManager,
    build_proxy_allowlist,
    proxy_http_request,
    render_offline_html,
    sanitize_proxy_subpath,
)
from ..proxy.websocket import (
    _effective_ws_http_scheme,
    is_allowed_ws_origin,
    proxy_websocket_connection,
)

router = APIRouter(tags=["proxy"])

HTTP_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]
_SAFE_SESSION_COOKIE_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_HTTP_ACTIVITY_COALESCE_S: float = 2.0  # <= 0.5 writes/s/session
_last_http_activity: dict[str, float] = {}


@dataclass(frozen=True)
class TunnelBinding:
    """Immutable snapshot of the exact tunnel `(session_id, owner, generation, tool_ports)` authorized for proxy access."""

    session_id: str
    session_owner: str
    tunnel_owner: str | None
    generation: int | None
    tool_ports: dict[str, int] | None = None


def _get_target(
    app_state: object,
    tool: str,
    *,
    binding: TunnelBinding | None = None,
) -> ProxyTarget | None:
    config = getattr(app_state, "config", None)
    ports = dict(getattr(config, "proxy_ports", None) or {}) if config is not None else {}
    if binding is not None and binding.tool_ports and tool in binding.tool_ports:
        ports[tool] = int(binding.tool_ports[tool])
    allowlist = build_proxy_allowlist(ports)
    return allowlist.get(tool)


def _configured_tool_proxy_origin() -> str | None:
    raw = os.environ.get("COLAB_TOOL_PROXY_ORIGIN", "").strip().rstrip("/")
    if not raw:
        return None
    parsed = urlparse(raw)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
    return None


def _check_isolated_tool_origin(request: Request, tool: str, subpath: str) -> RedirectResponse | None:
    """When COLAB_TOOL_PROXY_ORIGIN is set, redirect GET tool requests to the dedicated tool origin."""
    tool_origin = _configured_tool_proxy_origin()
    if not tool_origin:
        return None
    parsed = urlparse(tool_origin)
    req_host = (request.headers.get("host") or "").strip().lower()
    if req_host == parsed.netloc:
        return None
    if request.method == "GET":
        suffix = f"/{subpath.lstrip('/')}" if subpath else "/"
        qs = f"?{request.url.query}" if request.url.query else ""
        return RedirectResponse(url=f"{tool_origin}/{tool}{suffix}{qs}", status_code=307)
    return None


def _get_tunnel_snapshot(tunnels: Any, session_id: str | None = None) -> dict[str, Any]:
    if hasattr(tunnels, "get_binding_snapshot") and callable(tunnels.get_binding_snapshot):
        try:
            return dict(tunnels.get_binding_snapshot(session_id=session_id))
        except TypeError:
            return dict(tunnels.get_binding_snapshot())
    st = tunnels.get_status()
    gen = st.get("generation") if isinstance(st.get("generation"), int) else getattr(tunnels, "generation", None)
    return {
        "alive": bool(st.get("alive")),
        "session_id": getattr(tunnels, "active_session_id", None) or st.get("session_id"),
        "owner": getattr(tunnels, "active_owner", None) or st.get("owner"),
        "generation": gen if isinstance(gen, int) else None,
        "ports": dict(st.get("ports") or {}),
        "tool_ports": dict(st.get("tool_ports") or {}),
    }


async def resolve_tunnel_binding(
    app_state: Any,
    principal: Principal | None,
    *,
    session_id: str | None = None,
) -> tuple[TunnelBinding | None, bool]:
    """Resolve and authorize the exact `(session_id, owner, generation)` tunnel binding via MultiSlotTunnelRegistry.

    Returns `(binding_or_none, authorized_bool)`.
    - Supports multi-owner concurrent tunnels by resolving the caller's own active binding first.
    - Non-admins NEVER access another owner's tunnel (`(None, False)` -> 403).
    - Admins with no active tunnel return `(None, True)` so friendly 503 offline HTML renders.
    """
    tunnels = getattr(app_state, "tunnels", None)
    repos = getattr(app_state, "repos", None)
    auth_mode = getattr(getattr(app_state, "config", None), "auth_mode", None)
    is_admin = (principal is None and auth_mode == "none") or (
        principal is not None and principal.is_admin()
    )

    if tunnels is None or repos is None:
        return None, is_admin

    if not is_admin and principal is None:
        return None, False

    resolved_sid: str | None = None
    tunnel_owner: str | None = None
    tunnel_gen: int | None = None
    tool_ports: dict[str, int] | None = None

    get_binding_fn = getattr(tunnels, "get_binding", None)
    resolve_binding_fn = getattr(tunnels, "resolve_binding", None)
    if session_id is not None and callable(get_binding_fn):
        tb = get_binding_fn(session_id)
        if tb is None:
            return None, is_admin
        resolved_sid = str(tb.session_id)
        tunnel_owner = str(tb.owner)
        tunnel_gen = int(tb.generation)
        tool_ports = {str(k): int(v) for k, v in dict(tb.tool_ports).items()}
    elif session_id is None and not is_admin and principal is not None and callable(resolve_binding_fn):
        # Multi-owner proxy resolution: bind directly to caller's own active tunnel slot first
        # so newer fleet slots from other owners never shadow earlier owners!
        tb = resolve_binding_fn(owner=principal.id, is_admin=False)
        if tb is not None:
            resolved_sid = str(tb.session_id)
            tunnel_owner = str(tb.owner)
            tunnel_gen = int(tb.generation)
            tool_ports = {str(k): int(v) for k, v in dict(tb.tool_ports).items()}
        else:
            snap = _get_tunnel_snapshot(tunnels, session_id=None)
            if snap.get("alive") and snap.get("owner") not in (None, principal.id):
                return None, False
            # No active tunnel for any owner -> 503 tunnel_not_ready (distinct from 403 forbidden)
            return None, True
    else:
        snap = _get_tunnel_snapshot(tunnels, session_id=session_id)
        if not snap.get("alive"):
            return None, is_admin
        raw_sid = snap.get("session_id")
        if not raw_sid:
            return None, is_admin
        resolved_sid = str(raw_sid)
        tunnel_owner = str(snap["owner"]) if snap.get("owner") is not None else None
        tunnel_gen = snap.get("generation") if isinstance(snap.get("generation"), int) else None
        raw_tp = snap.get("tool_ports")
        if isinstance(raw_tp, dict) and raw_tp:
            tool_ports = {str(k): int(v) for k, v in raw_tp.items()}

    sess = await repos.sessions.get(str(resolved_sid))
    if sess is None or sess.get("status") != "RUNNING" or sess.get("external_unmanaged"):
        return None, is_admin

    sess_owner = str(sess.get("owner") or "")
    if not is_admin:
        assert principal is not None
        if sess_owner != principal.id:
            return None, False

    return TunnelBinding(
        session_id=str(resolved_sid),
        session_owner=sess_owner,
        tunnel_owner=tunnel_owner,
        generation=tunnel_gen,
        tool_ports=tool_ports,
    ), True


# Backward-compatible alias for existing imports/tests
_capture_authorized_tunnel_binding = resolve_tunnel_binding


def _make_tunnel_binding_verifier(
    app_state: Any,
    binding: TunnelBinding | None,
) -> Callable[[], bool] | None:
    """Return a synchronous check confirming ALL THREE fields `(session_id, owner, generation)` still match."""
    if binding is None:
        return None
    tunnels = getattr(app_state, "tunnels", None)
    if tunnels is None:
        return None

    def _still_bound() -> bool:
        get_binding_fn = getattr(tunnels, "get_binding", None)
        if callable(get_binding_fn):
            tb = get_binding_fn(binding.session_id)
            if tb is None:
                return False
            if str(tb.session_id) != binding.session_id:
                return False
            if binding.tunnel_owner is not None and str(tb.owner) != binding.tunnel_owner:
                return False
            if binding.generation is not None and int(tb.generation) != binding.generation:
                return False
            return True

        cur = _get_tunnel_snapshot(tunnels, session_id=binding.session_id)
        if not cur.get("alive"):
            return False
        if str(cur.get("session_id") or "") != binding.session_id:
            return False
        cur_owner = str(cur["owner"]) if cur.get("owner") is not None else None
        if cur_owner != binding.tunnel_owner:
            return False
        if binding.generation is not None:
            cur_gen = cur.get("generation")
            if not isinstance(cur_gen, int) or cur_gen != binding.generation:
                return False
        return True

    return _still_bound


def _record_proxy_activity(app_state: object, tool: str, session_id: str | None = None) -> None:
    """Coalesce proxy activity updates to <= 0.5 writes/s/session so idle watchdog never gets flooded."""
    key = session_id or "_default"
    now_mono = time.monotonic()
    if (now_mono - _last_http_activity.get(key, 0.0)) < _HTTP_ACTIVITY_COALESCE_S:
        return
    _last_http_activity[key] = now_mono

    watchdog = getattr(app_state, "watchdog", None)
    if watchdog is None:
        return
    fn = getattr(watchdog, "record_activity", None)
    if not callable(fn):
        return
    if inspect.iscoroutinefunction(fn):
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(fn(session_id=session_id, source=f"proxy:{tool}"))
        except RuntimeError:
            pass
    else:
        try:
            fn(session_id=session_id, source=f"proxy:{tool}")
        except TypeError:
            try:
                fn(source=f"proxy:{tool}")
            except Exception:
                pass
        except Exception:
            pass


def _resolve_request_transport(request: Request, binding: TunnelBinding | None) -> Any:
    explicit = getattr(request.app.state, "proxy_transport", None)
    if explicit is not None:
        return explicit
    mgr = getattr(request.app.state, "proxy_transport_manager", None)
    if isinstance(mgr, ProxyTransportManager):
        if binding is not None:
            return mgr.get_transport(binding.session_id, int(binding.generation or 0))
        return mgr.get_local_transport()
    return None


def _is_secure_cookie_request(
    request: Request,
    trusted_proxies: tuple[str, ...],
) -> bool:
    is_prod = os.environ.get("COLAB_ENV", "").strip().lower() in {"prod", "production"}
    allow_insecure = os.environ.get("COLAB_ALLOW_INSECURE_COOKIES", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if is_prod and not allow_insecure:
        return True
    cookie_secure_env = os.environ.get("COLAB_COOKIE_SECURE", "").strip().lower()
    if cookie_secure_env in {"1", "true", "yes", "on"}:
        return True
    if cookie_secure_env in {"0", "false", "no", "off"}:
        return False
    if request.url.scheme == "https":
        return True
    if _is_trusted_proxy_peer(request, trusted_proxies):
        xfp = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        if xfp == "https":
            return True
    return False


async def _handle_http_proxy(tool: str, subpath: str, request: Request):
    app_state = request.app.state.app_state
    request_id = getattr(request.state, "request_id", "") or ""
    base_target = _get_target(app_state, tool)
    if base_target is None:
        return make_error_response(
            status_code=404,
            code="unknown_proxy_tool",
            message=f"Proxy tool {tool!r} is not in the allowlist",
            request_id=request_id,
            details={"tool": tool},
        )

    tool_origin = _configured_tool_proxy_origin()
    if tool_origin:
        parsed_origin = urlparse(tool_origin)
        req_host = (request.headers.get("host") or "").strip().lower()
        if req_host != parsed_origin.netloc:
            redirect_resp = _check_isolated_tool_origin(request, tool, subpath)
            if redirect_resp is not None:
                return redirect_resp
            return make_error_response(
                status_code=403,
                code="tool_origin_required",
                message="Proxied tools must be accessed via the configured COLAB_TOOL_PROXY_ORIGIN",
                request_id=request_id,
            )

    if tool == "marimo" and subpath == "" and request.url.path == "/marimo":
        qs = f"?{request.url.query}" if request.url.query else ""
        return RedirectResponse(url=f"/marimo/{qs}", status_code=307)

    # Validate proxy subpath ONCE before tunnel binding check (avoids double sanitize_proxy_subpath, BE-P2-05).
    try:
        sanitized = sanitize_proxy_subpath(subpath, raw_path=request.scope.get("raw_path"))
    except ValueError as exc:
        return make_error_response(
            status_code=400,
            code="invalid_proxy_path",
            message=str(exc),
            request_id=request_id,
            details={"tool": base_target.key},
        )

    verify_binding: Callable[[], bool] | None = None
    bound_session_id: str | None = None
    binding: TunnelBinding | None = None
    target = base_target
    set_tool_session_cookie = False
    clear_stale_cookie = False
    cookie_name = f"colab_tool_sid_{tool}"
    trusted_proxies = getattr(app_state.config, "trusted_proxies", ("127.0.0.1/32", "::1/128"))

    if base_target.requires_gpu:
        principal = getattr(request.state, "principal", None)
        resolved_principal = principal if isinstance(principal, Principal) else None
        explicit_qs_session_id = request.query_params.get("session_id")
        explicit_hdr_session_id = request.headers.get("x-colab-session-id")
        cookie_sid = request.cookies.get(cookie_name)
        req_session_id = explicit_qs_session_id or explicit_hdr_session_id or cookie_sid
        binding, allowed = await resolve_tunnel_binding(
            app_state,
            resolved_principal,
            session_id=req_session_id,
        )
        if (
            binding is None
            and not explicit_qs_session_id
            and not explicit_hdr_session_id
            and cookie_sid
        ):
            tunnels = getattr(app_state, "tunnels", None)
            repos = getattr(app_state, "repos", None)
            get_binding_fn = getattr(tunnels, "get_binding", None) if tunnels is not None else None
            if callable(get_binding_fn) and get_binding_fn(cookie_sid) is None:
                auth_mode = getattr(getattr(app_state, "config", None), "auth_mode", None)
                is_admin = (resolved_principal is None and auth_mode == "none") or (
                    resolved_principal is not None and resolved_principal.is_admin()
                )
                can_clear_stale = False
                if is_admin:
                    can_clear_stale = True
                elif resolved_principal is not None and repos is not None:
                    stale_sess = await repos.sessions.get(cookie_sid)
                    if stale_sess is not None:
                        stale_owner = str(stale_sess.get("owner") or "")
                        if (
                            stale_owner == resolved_principal.id
                            and stale_sess.get("status") != "RUNNING"
                        ):
                            can_clear_stale = True
                if can_clear_stale:
                    clear_stale_cookie = True
                    binding, allowed = await resolve_tunnel_binding(
                        app_state,
                        resolved_principal,
                        session_id=None,
                    )

        def _apply_cookie_ops(resp: Any) -> Any:
            if clear_stale_cookie and hasattr(resp, "delete_cookie"):
                is_sec = _is_secure_cookie_request(request, trusted_proxies)
                resp.delete_cookie(
                    key=cookie_name,
                    path=f"/{tool}",
                    httponly=True,
                    samesite="lax",
                    secure=is_sec,
                )
            return resp

        if not allowed:
            return _apply_cookie_ops(
                make_error_response(
                    status_code=403,
                    code="forbidden",
                    message="You do not own the active GPU tunnel session serving this tool",
                    request_id=request_id,
                )
            )
        # BE-02 (P0-03): NEVER fall back to static loopback ports when requires_gpu==True and binding is None (even for admin)!
        if binding is None:
            accept = (request.headers.get("accept") or "").lower()
            headers = {
                "Retry-After": "3",
                "X-Colab-Upstream-State": "tunnel_not_ready",
            }
            if request_id:
                headers["X-Request-ID"] = request_id
            if "application/json" in accept and "text/html" not in accept:
                return _apply_cookie_ops(
                    JSONResponse(
                        status_code=503,
                        headers=headers,
                        content={
                            "error": {
                                "code": "tunnel_not_ready",
                                "message": f"No active GPU tunnel is bound for {base_target.label}",
                                "details": {"tool": base_target.key},
                            },
                            "request_id": request_id,
                        },
                    )
                )
            theme_cookie = (request.cookies.get("colab_theme") or "").strip().lower()
            theme = "dark" if theme_cookie == "dark" else "light"
            lang_cookie = (request.cookies.get("colab_lang") or "en").strip().lower()
            return _apply_cookie_ops(
                HTMLResponse(
                    content=render_offline_html(base_target, theme=theme, lang=lang_cookie, status_code=503),
                    status_code=503,
                    headers=headers,
                )
            )
        if explicit_qs_session_id and _SAFE_SESSION_COOKIE_RE.match(binding.session_id):
            set_tool_session_cookie = True
        verify_binding = _make_tunnel_binding_verifier(app_state, binding)
        bound_session_id = binding.session_id
        target = _get_target(app_state, tool, binding=binding) or base_target
        _record_proxy_activity(app_state, tool, session_id=bound_session_id)

    on_activity_cb: Callable[[str], None] | None = None
    if bound_session_id is not None:
        sid_captured = bound_session_id

        def _on_http_stream_activity(_src: str) -> None:
            _record_proxy_activity(app_state, tool, session_id=sid_captured)

        on_activity_cb = _on_http_stream_activity

    transport = _resolve_request_transport(request, binding)
    response = await proxy_http_request(
        request,
        target,
        subpath,
        transport=transport,
        auth_backend=getattr(app_state, "auth_backend", None),
        verify_binding=verify_binding,
        on_activity=on_activity_cb,
        sanitized_subpath=sanitized,
        request_id=request_id,
    )
    if set_tool_session_cookie and binding is not None and hasattr(response, "set_cookie"):
        is_secure = _is_secure_cookie_request(request, trusted_proxies)
        response.set_cookie(
            key=cookie_name,
            value=binding.session_id,
            httponly=True,
            samesite="lax",
            path=f"/{tool}",
            secure=is_secure,
        )
    elif clear_stale_cookie and hasattr(response, "delete_cookie"):
        is_secure = _is_secure_cookie_request(request, trusted_proxies)
        response.delete_cookie(
            key=cookie_name,
            path=f"/{tool}",
            httponly=True,
            samesite="lax",
            secure=is_secure,
        )
    return response


async def _handle_ws_proxy(tool: str, subpath: str, websocket: WebSocket) -> None:
    app_state = websocket.app.state.app_state
    auth_backend = app_state.auth_backend
    base_target = _get_target(app_state, tool)
    if base_target is None:
        await websocket.close(code=4404, reason="Unknown proxy tool")
        return

    tool_origin = _configured_tool_proxy_origin()
    if tool_origin:
        parsed_origin = urlparse(tool_origin)
        req_host = (websocket.headers.get("host") or "").strip().lower()
        if req_host != parsed_origin.netloc:
            await websocket.close(code=4403, reason="Tool origin required")
            return

    verify_binding: Callable[[], bool] | None = None
    bound_session_id: str | None = None
    target = base_target
    principal: Principal | None = None

    allowed_origins = list(getattr(app_state.config, "cors_origins", ()) or ())
    public_origin = getattr(app_state.config, "public_origin", None)
    if public_origin and public_origin not in allowed_origins:
        allowed_origins.append(public_origin)
    trusted_proxies = getattr(app_state.config, "trusted_proxies", ("127.0.0.1/32", "::1/128"))

    if base_target.requires_gpu:
        principal = await authenticate_websocket(websocket, auth_backend)
        if principal is None:
            return
        # Validate WebSocket Origin BEFORE tunnel binding check so untrusted origins always get 4403!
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
        req_session_id = (
            websocket.query_params.get("session_id")
            or websocket.cookies.get(f"colab_tool_sid_{tool}")
        )
        binding, allowed = await resolve_tunnel_binding(
            app_state,
            principal,
            session_id=req_session_id,
        )
        if not allowed:
            await websocket.close(code=4403, reason="Forbidden")
            return
        if binding is None:
            await websocket.close(code=1013, reason="Tunnel not ready")
            return
        verify_binding = _make_tunnel_binding_verifier(app_state, binding)
        bound_session_id = binding.session_id
        target = _get_target(app_state, tool, binding=binding) or base_target

    on_activity = (
        (lambda src: _record_proxy_activity(app_state, tool, session_id=bound_session_id))
        if base_target.requires_gpu
        else None
    )
    await proxy_websocket_connection(
        websocket,
        target,
        subpath,
        auth_backend,
        principal=principal,
        allowed_origins=allowed_origins,
        trusted_proxies=trusted_proxies,
        verify_binding=verify_binding,
        on_activity=on_activity,
        connections=getattr(app_state, "connections", None),
    )


for _tool_key in ("marimo", "llama", "comfy", "webui", "files", "tb"):

    def _register_tool_routes(tool_name: str) -> None:
        @router.api_route(f"/{tool_name}", methods=HTTP_METHODS, include_in_schema=False)
        async def _proxy_root(request: Request) -> object:
            return await _handle_http_proxy(tool_name, "", request)

        @router.api_route(f"/{tool_name}/{{subpath:path}}", methods=HTTP_METHODS, include_in_schema=False)
        async def _proxy_sub(subpath: str, request: Request) -> object:
            return await _handle_http_proxy(tool_name, subpath, request)

        @router.websocket(f"/{tool_name}")
        async def _ws_root(websocket: WebSocket) -> None:
            await _handle_ws_proxy(tool_name, "", websocket)

        @router.websocket(f"/{tool_name}/{{subpath:path}}")
        async def _ws_sub(subpath: str, websocket: WebSocket) -> None:
            await _handle_ws_proxy(tool_name, subpath, websocket)

    _register_tool_routes(_tool_key)
