"""Interactive Web Terminal WebSocket endpoint and SSH / VS Code Remote-SSH connection metadata API."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import re
import shlex
import shutil
from typing import Any
from urllib.parse import urlparse

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from ..auth.base import Principal
from ..auth.middleware import authenticate_websocket, make_error_response
from ..proxy.websocket import _effective_ws_http_scheme, is_allowed_ws_origin
from ..services.terminal import (
    MAX_INPUT_BYTES,
    MAX_TERMINALS_PER_SESSION,
    TerminalLimitError,
    TerminalSession,
    TerminalSessionManager,
    clamp_terminal_size,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["terminal"])

_SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_BASTION_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,127}$")
_SAFE_REMOTE_URL_RE = re.compile(r"^[A-Za-z0-9._:/-]+$")
_SAFE_ENV_VAL_RE = re.compile(r"^[A-Za-z0-9._:/=-]{1,256}$")
_SAFE_REMOTE_ENV_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:/=-]+$")
_SAFE_LOCAL_CLI_BIN_RE = re.compile(r"^[A-Za-z0-9._/\\][A-Za-z0-9._:/\\-]{0,255}$")
_SAFE_REMOTE_CLI_BIN_RE = re.compile(r"^[A-Za-z0-9._/][A-Za-z0-9._:/-]{0,255}$")
_WATCHER_INTERVAL_S: float = 2.0


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "") or ""


def _principal(request: Request) -> Principal | None:
    p = getattr(request.state, "principal", None)
    return p if isinstance(p, Principal) else None


def _is_admin(principal: Principal | None, state: Any) -> bool:
    if principal is None:
        return getattr(getattr(state, "config", None), "auth_mode", None) == "none"
    return principal.is_admin()


def _can_access(principal: Principal | None, owner: str | None, state: Any) -> bool:
    if _is_admin(principal, state):
        return True
    if principal is None:
        return False
    return (owner or "") == principal.id


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        with contextlib.suppress(BaseException):
            task.exception()


def _record_terminal_activity(app_state: Any, session_id: str) -> None:
    watchdog = getattr(app_state, "watchdog", None)
    if watchdog is None:
        return
    fn = getattr(watchdog, "record_activity", None)
    if not callable(fn):
        return
    if inspect.iscoroutinefunction(fn):
        with contextlib.suppress(RuntimeError):
            task = asyncio.get_running_loop().create_task(
                fn(session_id=session_id, source="terminal:ws")
            )
            task.add_done_callback(_consume_task_exception)
    else:
        with contextlib.suppress(Exception):
            fn(session_id=session_id, source="terminal:ws")


def _safe_proxy_url(raw: str | None) -> str | None:
    """Return proxy URL only if it contains NO embedded credentials and NO unsafe chars."""
    if not raw or not isinstance(raw, str):
        return None
    val = raw.strip()
    if not val or any(ord(ch) < 32 or ord(ch) == 127 for ch in val):
        return None
    if not _SAFE_REMOTE_URL_RE.match(val):
        return None
    parsed = urlparse(val)
    if parsed.scheme.lower() not in {"http", "https", "socks5", "socks5h"}:
        return None
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return None
    if not parsed.hostname:
        return None
    return val


def _validate_cli_bin(raw: str, *, allow_backslash: bool) -> str | None:
    """Return stripped CLI binary path only if free of control chars, %, whitespace, and shell metachars."""
    if not isinstance(raw, str):
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() or ch == "%" for ch in raw):
        return None
    val = raw.strip()
    if not val:
        return None
    pattern = _SAFE_LOCAL_CLI_BIN_RE if allow_backslash else _SAFE_REMOTE_CLI_BIN_RE
    if not pattern.match(val):
        return None
    return val


def _build_non_secret_env_prefix(cfg: Any, *, for_remote_shell: bool = False) -> str:
    """Prepend ONLY non-secret env vars (HTTP_PROXY/HTTPS_PROXY/PYTHON_KEYRING_BACKEND) if configured."""
    parts: list[str] = []
    http_proxy = _safe_proxy_url(getattr(cfg, "http_proxy", None))
    https_proxy = _safe_proxy_url(getattr(cfg, "https_proxy", None))
    keyring_backend = getattr(cfg, "keyring_backend", None)

    candidates: list[tuple[str, str]] = []
    if http_proxy:
        candidates.append(("HTTP_PROXY", http_proxy))
    if https_proxy:
        candidates.append(("HTTPS_PROXY", https_proxy))
    if isinstance(keyring_backend, str):
        kb = keyring_backend.strip()
        if kb and _SAFE_ENV_VAL_RE.match(kb):
            candidates.append(("PYTHON_KEYRING_BACKEND", kb))

    for key, val in candidates:
        if for_remote_shell:
            token = f"{key}={val}"
            if _SAFE_REMOTE_ENV_TOKEN_RE.match(token):
                parts.append(token)
        else:
            parts.append(f"{key}={shlex.quote(val)}")

    if not parts:
        return ""
    return f"env {' '.join(parts)} "


@router.websocket("/sessions/{session_id}/terminal/ws")
async def session_terminal_ws(websocket: WebSocket, session_id: str) -> None:
    app_state = websocket.app.state.app_state
    auth_backend = app_state.auth_backend

    principal = await authenticate_websocket(websocket, auth_backend)
    if principal is None:
        return

    allowed_origins = list(getattr(app_state.config, "cors_origins", ()) or ())
    public_origin = getattr(app_state.config, "public_origin", None)
    if public_origin and public_origin not in allowed_origins:
        allowed_origins.append(public_origin)
    trusted_proxies = getattr(app_state.config, "trusted_proxies", ("127.0.0.1/32", "::1/128"))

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

    session = await app_state.repos.sessions.get(session_id)
    if session is None:
        await websocket.close(code=4404, reason="Session not found")
        return

    if not _can_access(principal, session.get("owner"), app_state):
        await websocket.close(code=4403, reason="Forbidden")
        return

    if session.get("status") != "RUNNING" or session.get("external_unmanaged"):
        await websocket.close(code=4409, reason="Session is not running or unmanaged")
        return

    init_cols, init_rows = clamp_terminal_size(
        websocket.query_params.get("cols", 120),
        websocket.query_params.get("rows", 32),
    )

    manager: TerminalSessionManager | None = getattr(app_state, "terminal_manager", None)
    if manager is None:
        await websocket.close(code=4500, reason="Terminal manager unavailable")
        return

    max_per_session = int(getattr(manager, "max_per_session", MAX_TERMINALS_PER_SESSION))
    if manager.active_count(session_id) >= max_per_session:
        await websocket.close(
            code=4429,
            reason=f"Maximum concurrent terminals ({max_per_session}) reached"[:120],
        )
        return

    provider = app_state.provider
    term: TerminalSession | None = None
    connections = getattr(app_state, "connections", None)
    conn_handle_id: int | None = None
    send_lock = asyncio.Lock()
    output_task: asyncio.Task[None] | None = None
    watcher_task: asyncio.Task[None] | None = None

    async def _safe_send_json(payload: dict[str, Any]) -> bool:
        async with send_lock:
            try:
                await websocket.send_json(payload)
                return True
            except Exception:
                return False

    try:
        await websocket.accept()
        if connections is not None and hasattr(connections, "register_ws"):
            conn_handle_id = connections.register_ws(
                principal.id,
                websocket,
                jti=getattr(principal, "session_jti", None),
            )

        try:
            term = await manager.open(session, provider, cols=init_cols, rows=init_rows)
        except TerminalLimitError as exc:
            await _safe_send_json(
                {
                    "type": "status",
                    "state": "error",
                    "reason": "terminal_limit_reached",
                }
            )
            with contextlib.suppress(Exception):
                await websocket.close(code=4429, reason=str(exc)[:120])
            return
        except (RuntimeError, OSError) as exc:
            await _safe_send_json(
                {
                    "type": "status",
                    "state": "error",
                    "reason": "terminal_open_failed",
                }
            )
            with contextlib.suppress(Exception):
                await websocket.close(code=4500, reason=str(exc)[:120] or "Failed to open terminal")
            return

        await _safe_send_json(
            {
                "type": "status",
                "state": "connected",
                "session_id": session_id,
                "session_name": str(session.get("name") or session_id),
                "cwd": term.cwd,
                "mock": bool(getattr(provider, "is_mock", False)),
            }
        )

        async def _on_output(chunk: str) -> None:
            ok = await _safe_send_json({"type": "output", "data": chunk})
            if not ok and term is not None:
                await term.close()

        async def _watch_session() -> None:
            while term is not None and not term.closed:
                await asyncio.sleep(_WATCHER_INTERVAL_S)
                if term.closed:
                    break
                try:
                    cur_sess = await app_state.repos.sessions.get(session_id)
                except Exception as exc:
                    logger.warning(
                        "Terminal watcher failed to query session %s: %s",
                        session_id,
                        type(exc).__name__,
                    )
                    continue
                if (
                    cur_sess is None
                    or cur_sess.get("status") != "RUNNING"
                    or cur_sess.get("external_unmanaged")
                ):
                    await _safe_send_json(
                        {
                            "type": "status",
                            "state": "disconnected",
                            "reason": "session_not_running",
                        }
                    )
                    with contextlib.suppress(Exception):
                        await websocket.close(code=4409, reason="Session stopped")
                    await term.close()
                    return

                active_fn = getattr(auth_backend, "is_principal_active", None)
                if callable(active_fn):
                    try:
                        res = active_fn(principal, None)
                        is_active = await res if inspect.isawaitable(res) else bool(res)
                    except Exception:
                        is_active = False
                    if not is_active:
                        with contextlib.suppress(Exception):
                            await websocket.close(code=4401, reason="Session revoked")
                        await term.close()
                        return

        async def _recv_client() -> None:
            while not term.closed:
                try:
                    raw_msg = await websocket.receive_text()
                except WebSocketDisconnect:
                    break
                except Exception:
                    break

                if len(raw_msg.encode("utf-8", errors="replace")) > MAX_INPUT_BYTES + 1024:
                    await _safe_send_json(
                        {
                            "type": "status",
                            "state": "error",
                            "reason": "input_too_large",
                        }
                    )
                    continue

                try:
                    frame = json.loads(raw_msg)
                except (json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(frame, dict):
                    continue

                msg_type = str(frame.get("type") or "").strip().lower()
                if msg_type == "ping":
                    await _safe_send_json({"type": "pong"})
                elif msg_type == "resize":
                    cols, rows = clamp_terminal_size(frame.get("cols"), frame.get("rows"))
                    await term.resize(cols, rows)
                elif msg_type == "input":
                    data = frame.get("data")
                    if not isinstance(data, str) or not data:
                        continue
                    if len(data.encode("utf-8", errors="replace")) > MAX_INPUT_BYTES:
                        await _safe_send_json(
                            {
                                "type": "status",
                                "state": "error",
                                "reason": "input_too_large",
                            }
                        )
                        continue
                    _record_terminal_activity(app_state, session_id)
                    await term.write(data)
                    if term.closed:
                        break

        output_task = asyncio.create_task(term.read_loop(_on_output), name=f"term-out-{term.terminal_id}")
        watcher_task = asyncio.create_task(_watch_session(), name=f"term-watch-{term.terminal_id}")
        recv_task = asyncio.create_task(_recv_client(), name=f"term-in-{term.terminal_id}")

        done, _pending = await asyncio.wait(
            {recv_task, output_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if recv_task in done and term.closed and not output_task.done():
            with contextlib.suppress(asyncio.TimeoutError, asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(output_task), timeout=1.5)
        if output_task.done() and not watcher_task.done():
            await _safe_send_json({"type": "status", "state": "closed", "reason": "eof"})
            with contextlib.suppress(Exception):
                await websocket.close(code=1000, reason="Terminal closed")
        if not recv_task.done():
            recv_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await recv_task
    finally:
        for task in (watcher_task, output_task):
            if task is not None and not task.done():
                task.cancel()
        pending = [t for t in (watcher_task, output_task) if t is not None]
        if pending:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.gather(*pending, return_exceptions=True)

        if term is not None:
            with contextlib.suppress(Exception):
                await term.close()
            manager.release(session_id, term.terminal_id)

        if conn_handle_id is not None and connections is not None:
            connections.unregister(conn_handle_id)


@router.get("/sessions/{session_id}/ssh-info")
async def get_session_ssh_info(session_id: str, request: Request) -> Any:
    state = request.app.state.app_state
    request_id = _request_id(request)
    principal = _principal(request)

    if state.config.auth_mode != "none" and principal is None:
        return make_error_response(
            status_code=401,
            code="unauthenticated",
            message="Authentication required",
            request_id=request_id,
        )

    session = await state.repos.sessions.get(session_id)
    if session is None:
        return make_error_response(
            status_code=404,
            code="not_found",
            message=f"Session '{session_id}' not found",
            request_id=request_id,
        )

    if not _can_access(principal, session.get("owner"), state):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to access this session",
            request_id=request_id,
        )

    if session.get("status") != "RUNNING" or session.get("external_unmanaged"):
        return make_error_response(
            status_code=409,
            code="session_not_running",
            message="Session must be RUNNING and managed to retrieve SSH connection info",
            request_id=request_id,
            details={"status": session.get("status")},
        )

    session_name = str(session.get("name") or "").strip()
    if not _SESSION_NAME_RE.match(session_name):
        return make_error_response(
            status_code=400,
            code="invalid_session_name",
            message="Session name contains invalid characters for SSH configuration",
            request_id=request_id,
        )

    cfg = state.config
    raw_cli_cfg = getattr(cfg, "colab_cli_bin", None)
    if raw_cli_cfg is None or (isinstance(raw_cli_cfg, str) and not raw_cli_cfg.strip() and not any(ch in raw_cli_cfg for ch in ("\r", "\n"))):
        raw_cli_bin: str | None = "colab"
    else:
        raw_cli_bin = _validate_cli_bin(str(raw_cli_cfg), allow_backslash=True)
    if raw_cli_bin is None:
        return make_error_response(
            status_code=400,
            code="invalid_cli_bin",
            message="Configured colab_cli_bin contains disallowed characters",
            request_id=request_id,
        )
    cli_bin = _validate_cli_bin(shutil.which(raw_cli_bin) or raw_cli_bin, allow_backslash=True)
    if cli_bin is None:
        return make_error_response(
            status_code=400,
            code="invalid_cli_bin",
            message="Resolved colab_cli_bin contains disallowed characters",
            request_id=request_id,
        )
    env_prefix = _build_non_secret_env_prefix(cfg, for_remote_shell=False)
    proxy_command_local = (
        f"{env_prefix}{shlex.quote(cli_bin)} ssh --proxy-mode --colab-internal-mode cmd -s {shlex.quote(session_name)}"
    )

    raw_bastion = getattr(cfg, "ssh_bastion_host", None)
    bastion_host: str | None = None
    if isinstance(raw_bastion, str) and raw_bastion.strip():
        candidate = raw_bastion.strip()
        if not _BASTION_HOST_RE.match(candidate):
            return make_error_response(
                status_code=400,
                code="invalid_bastion_host",
                message="Configured ssh_bastion_host failed strict validation",
                request_id=request_id,
            )
        bastion_host = candidate

    raw_remote_cli = getattr(cfg, "ssh_remote_cli_bin", None)
    if raw_remote_cli is None or (isinstance(raw_remote_cli, str) and not raw_remote_cli.strip() and not any(ch in raw_remote_cli for ch in ("\r", "\n"))):
        remote_cli_bin: str | None = "colab"
    else:
        remote_cli_bin = _validate_cli_bin(str(raw_remote_cli), allow_backslash=False)
    if remote_cli_bin is None:
        return make_error_response(
            status_code=400,
            code="invalid_cli_bin",
            message="Configured ssh_remote_cli_bin contains disallowed characters",
            request_id=request_id,
        )
    remote_env_prefix = _build_non_secret_env_prefix(cfg, for_remote_shell=True)
    proxy_command_bastion: str | None = None
    if bastion_host is not None:
        remote_cmd = (
            f"{remote_env_prefix}{shlex.quote(remote_cli_bin)} ssh --proxy-mode --colab-internal-mode cmd -s {shlex.quote(session_name)}"
        )
        proxy_command_bastion = (
            f"ssh -T -o BatchMode=yes {shlex.quote(bastion_host)} {shlex.quote(remote_cmd)}"
        )

    host_alias = f"colab-{session_name.lower()}"
    active_proxy_cmd = proxy_command_bastion if proxy_command_bastion is not None else proxy_command_local

    ssh_command = (
        "ssh -o StrictHostKeyChecking=accept-new "
        "-o ServerAliveInterval=15 "
        "-o ServerAliveCountMax=3 "
        f"-o ProxyCommand={shlex.quote(active_proxy_cmd)} "
        f"root@{host_alias}"
    )

    ssh_config_snippet = "\n".join(
        [
            f"Host {host_alias}",
            "    User root",
            "    StrictHostKeyChecking accept-new",
            "    ServerAliveInterval 15",
            "    ServerAliveCountMax 3",
            f"    ProxyCommand {active_proxy_cmd}",
        ]
    )

    vscode_uri = f"vscode://vscode-remote/ssh-remote+{host_alias}/content"

    return JSONResponse(
        content={
            "session_id": session_id,
            "session_name": session_name,
            "accelerator": str(session.get("accelerator") or ""),
            "host_alias": host_alias,
            "bastion_host": bastion_host,
            "bastion_configured": bastion_host is not None,
            "ssh_command": ssh_command,
            "ssh_config_snippet": ssh_config_snippet,
            "proxy_command_local": proxy_command_local,
            "proxy_command_bastion": proxy_command_bastion,
            "vscode_uri": vscode_uri,
        },
        headers={"Cache-Control": "no-store"},
    )
