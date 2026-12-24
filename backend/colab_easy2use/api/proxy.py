from __future__ import annotations

import asyncio
import inspect
import os
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlparse

from fastapi import APIRouter, Request, WebSocket
from fastapi.responses import RedirectResponse

from ..auth.base import Principal
from ..auth.middleware import authenticate_websocket, make_error_response
from ..proxy.http import ProxyTarget, build_proxy_allowlist, proxy_http_request
from ..proxy.websocket import proxy_websocket_connection

router = APIRouter(tags=["proxy"])

HTTP_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]


@dataclass(frozen=True)
class TunnelBinding:
    """Immutable snapshot of the exact tunnel `(session_id, owner, generation)` authorized for proxy access."""

    session_id: str
    session_owner: str
    tunnel_owner: str | None
    generation: int | None


def _get_target(app_state: object, tool: str) -> ProxyTarget | None:
    config = getattr(app_state, "config", None)
    ports = getattr(config, "proxy_ports", None) if config is not None else None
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


def _get_tunnel_snapshot(tunnels: Any) -> dict[str, Any]:
    if hasattr(tunnels, "get_binding_snapshot") and callable(tunnels.get_binding_snapshot):
        return dict(tunnels.get_binding_snapshot())
    st = tunnels.get_status()
    gen = st.get("generation") if isinstance(st.get("generation"), int) else getattr(tunnels, "generation", None)
    return {
        "alive": bool(st.get("alive")),
        "session_id": getattr(tunnels, "active_session_id", None) or st.get("session_id"),
        "owner": getattr(tunnels, "active_owner", None) or st.get("owner"),
        "generation": gen if isinstance(gen, int) else None,
        "ports": dict(st.get("ports") or {}),
    }


async def _capture_authorized_tunnel_binding(
    app_state: Any,
    principal: Principal | None,
) -> tuple[TunnelBinding | None, bool]:
    """Capture and authorize the EXACT active tunnel `(session_id, owner, generation)` via get_binding_snapshot().

    Returns `(binding_or_none, authorized_bool)`.
    For admins when no tunnel is alive, returns `(None, True)` so friendly 503 offline HTML renders.
    For non-admins, requires an alive tunnel bound to an explicit `session_id` owned by `principal.id`.
    """
    tunnels = getattr(app_state, "tunnels", None)
    repos = getattr(app_state, "repos", None)
    is_admin = principal is None or principal.is_admin()

    if tunnels is None or repos is None:
        return None, is_admin

    snap = _get_tunnel_snapshot(tunnels)
    if not snap.get("alive"):
        return None, is_admin

    tunnel_session_id = snap.get("session_id")
    if not tunnel_session_id:
        return None, is_admin

    tunnel_owner = str(snap["owner"]) if snap.get("owner") is not None else None
    tunnel_gen = snap.get("generation") if isinstance(snap.get("generation"), int) else None

    sess = await repos.sessions.get(str(tunnel_session_id))
    if sess is None or sess.get("status") != "RUNNING" or sess.get("external_unmanaged"):
        return None, is_admin

    sess_owner = str(sess.get("owner") or "")
    if not is_admin:
        assert principal is not None
        if sess_owner != principal.id:
            return None, False

    return TunnelBinding(
        session_id=str(tunnel_session_id),
        session_owner=sess_owner,
        tunnel_owner=tunnel_owner,
        generation=tunnel_gen,
    ), True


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
        cur = _get_tunnel_snapshot(tunnels)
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


async def _handle_http_proxy(tool: str, subpath: str, request: Request):
    app_state = request.app.state.app_state
    request_id = getattr(request.state, "request_id", "") or ""
    target = _get_target(app_state, tool)
    if target is None:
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

    verify_binding: Callable[[], bool] | None = None
    bound_session_id: str | None = None
    if target.requires_gpu:
        principal = getattr(request.state, "principal", None)
        resolved_principal = principal if isinstance(principal, Principal) else None
        binding, allowed = await _capture_authorized_tunnel_binding(app_state, resolved_principal)
        if not allowed:
            return make_error_response(
                status_code=403,
                code="forbidden",
                message="You do not own the active GPU tunnel session serving this tool",
                request_id=request_id,
            )
        verify_binding = _make_tunnel_binding_verifier(app_state, binding)
        bound_session_id = binding.session_id if binding is not None else None
        _record_proxy_activity(app_state, tool, session_id=bound_session_id)

    transport = getattr(request.app.state, "proxy_transport", None)
    return await proxy_http_request(
        request,
        target,
        subpath,
        transport=transport,
        auth_backend=getattr(app_state, "auth_backend", None),
        verify_binding=verify_binding,
        request_id=request_id,
    )


async def _handle_ws_proxy(tool: str, subpath: str, websocket: WebSocket) -> None:
    app_state = websocket.app.state.app_state
    auth_backend = app_state.auth_backend
    target = _get_target(app_state, tool)
    if target is None:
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
    if target.requires_gpu:
        principal = await authenticate_websocket(websocket, auth_backend)
        if principal is None:
            return
        binding, allowed = await _capture_authorized_tunnel_binding(app_state, principal)
        if not allowed:
            await websocket.close(code=4403, reason="Forbidden")
            return
        verify_binding = _make_tunnel_binding_verifier(app_state, binding)
        bound_session_id = binding.session_id if binding is not None else None

    on_activity = (
        (lambda src: _record_proxy_activity(app_state, tool, session_id=bound_session_id))
        if target.requires_gpu
        else None
    )
    allowed_origins = getattr(app_state.config, "cors_origins", ()) or ()
    trusted_proxies = getattr(app_state.config, "trusted_proxies", ("127.0.0.1/32", "::1/128"))
    await proxy_websocket_connection(
        websocket,
        target,
        subpath,
        auth_backend,
        allowed_origins=allowed_origins,
        trusted_proxies=trusted_proxies,
        verify_binding=verify_binding,
        on_activity=on_activity,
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
