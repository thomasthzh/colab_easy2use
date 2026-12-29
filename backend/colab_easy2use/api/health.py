from __future__ import annotations

import contextlib
import html
import inspect
import logging
import os
import time
from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse

from .. import __version__
from ..auth.authz import revoke_current_session, serialize_auth_user
from ..auth.base import AuthForbiddenError, Principal, is_safe_relative_path
from ..auth.forward_auth import _extract_ip, _parse_trusted_proxies
from ..auth.middleware import make_error_response
from ..auth.token import TokenAuthBackend
from .quotas import build_personal_quota_summary
from .schemas import LoginRequest

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health", "auth"])


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "") or ""


def _is_trusted_proxy_peer(request: Request, trusted_proxies: tuple[str, ...]) -> bool:
    peer_host = request.client.host if request.client else None
    addr = _extract_ip(peer_host)
    if addr is None:
        return False
    try:
        networks = _parse_trusted_proxies(trusted_proxies)
    except ValueError:
        return False
    return any(addr.version == net.version and addr in net for net in networks)


_PROXY_FORWARDING_HEADERS: tuple[str, ...] = (
    "x-forwarded-for",
    "x-real-ip",
    "forwarded",
    "x-forwarded-host",
    "x-forwarded-proto",
    "via",
    "cf-connecting-ip",
    "true-client-ip",
)


def _is_loopback_peer(request: Request) -> bool:
    if any(request.headers.get(h) for h in _PROXY_FORWARDING_HEADERS):
        return False
    peer_host = request.client.host if request.client else None
    addr = _extract_ip(peer_host)
    return bool(addr is not None and addr.is_loopback)


def _force_secure_cookie() -> bool:
    is_prod = os.environ.get("COLAB_ENV", "").strip().lower() in {"prod", "production"}
    allow_insecure = os.environ.get("COLAB_ALLOW_INSECURE_COOKIES", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if is_prod and not allow_insecure:
        return True
    raw = os.environ.get("COLAB_COOKIE_SECURE", "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    return False


def _is_https_request(request: Request, trusted_proxies: tuple[str, ...]) -> bool:
    if _force_secure_cookie():
        return True
    if request.url.scheme == "https":
        return True
    if _is_trusted_proxy_peer(request, trusted_proxies):
        forwarded_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        if forwarded_proto == "https":
            return True
    return False


async def _build_ready_response(request: Request, *, public_redacted: bool) -> Any:
    state = request.app.state.app_state
    db_ok = False
    try:
        if state.db is not None:
            row = await state.db.fetchone("SELECT 1 FROM sqlite_schema LIMIT 1")
            db_ok = row is not None
    except Exception:
        db_ok = False

    principal: Principal | None = getattr(request.state, "principal", None)
    is_admin_or_none_auth = (
        state.config.auth_mode == "none"
        or (isinstance(principal, Principal) and principal.is_admin())
    )

    if public_redacted and not is_admin_or_none_auth:
        body: dict[str, Any] = {
            "ok": db_ok,
            "status": "ready" if db_ok else "unavailable",
        }
        return JSONResponse(status_code=200 if db_ok else 503, content=body)

    provider = getattr(state, "provider", None)
    provider_name = getattr(provider, "name", "mock" if state.config.mock_mode else "cli")
    is_mock = bool(getattr(provider, "is_mock", state.config.mock_mode))
    body = {
        "ok": db_ok,
        "status": "ready" if db_ok else "unavailable",
        "db": db_ok,
        "provider": provider_name,
        "mock": is_mock,
        "auth_mode": state.config.auth_mode,
        "instance_id": getattr(state, "instance_id", ""),
        "deployment_role": getattr(state.config, "deployment_role", "active"),
    }
    return JSONResponse(status_code=200 if db_ok else 503, content=body)


# ---------------------------------------------------------------------------
# Three Canonical Health Probes (/health/live, /health/ready, /health/protection)
# Plus /api/v1/health/* aliases for backward compatibility
# ---------------------------------------------------------------------------


@router.get("/health/live")
@router.get("/api/v1/health/live")
async def health_live(request: Request) -> dict[str, Any]:
    """<20ms zero-I/O liveness probe. Strictly minimal `{"ok": true}` for anonymous callers."""
    principal: Principal | None = getattr(request.state, "principal", None)
    if isinstance(principal, Principal) and principal.is_admin():
        return {"ok": True, "version": __version__}
    return {"ok": True}


@router.get("/health/ready")
async def health_ready_public(request: Request) -> Any:
    """Readiness probe (200/503) — public redacted `{ok, status}` when unauthenticated."""
    return await _build_ready_response(request, public_redacted=True)


@router.get("/api/v1/health/ready")
async def health_ready(request: Request) -> Any:
    """Authenticated API readiness probe — redacted for non-admin callers."""
    return await _build_ready_response(request, public_redacted=True)


@router.get("/health/protection")
@router.get("/api/v1/health/protection")
async def health_protection(request: Request) -> Any:
    """Local/admin-only CU protection plane health probe (P2-02)."""
    state = request.app.state.app_state
    principal: Principal | None = getattr(request.state, "principal", None)
    if state.config.auth_mode != "none":
        is_admin = isinstance(principal, Principal) and principal.is_admin()
        # Authenticated non-admins are ALWAYS denied even from loopback; only admins or
        # unauthenticated direct loopback probes (Docker/systemd healthchecks) are allowed.
        if (principal is not None and not is_admin) or not (is_admin or _is_loopback_peer(request)):
            return make_error_response(
                status_code=403,
                code="forbidden",
                message="Protection health probe requires administrator role or direct loopback access",
                request_id=_request_id(request),
            )

    watchdog = getattr(state, "watchdog", None)
    last_hb = getattr(watchdog, "last_heartbeat_mono", None) or getattr(watchdog, "_last_tick_mono", None)
    hb_age_ms: float | None = None
    if isinstance(last_hb, (int, float)) and last_hb > 0:
        hb_age_ms = round(max(0.0, (time.monotonic() - float(last_hb)) * 1000.0), 2)

    cleanup_rows = await state.repos.sessions.list_cleanup_pending(
        provider_scope=state.config.provider_scope
    )
    cleanup_count = len(cleanup_rows)

    db_obj = getattr(state, "db", None)
    p95_fn = getattr(db_obj, "get_write_wait_p95_ms", None)
    lock_p95_ms = p95_fn() if callable(p95_fn) else getattr(db_obj, "last_write_wait_ms", None)
    controller_lock = getattr(state, "controller_lock", None)
    controller_epoch = (
        getattr(controller_lock, "controller_epoch", getattr(controller_lock, "epoch", None))
        if controller_lock is not None
        else None
    )
    deployment_role = getattr(state.config, "deployment_role", "active")
    stop_all_active = bool(getattr(state.sessions, "_stop_all_in_progress", False))
    lock_state_fn = getattr(state.sessions, "get_emergency_lock_state", None)
    emergency_locked = False
    if callable(lock_state_fn):
        with contextlib.suppress(Exception):
            emergency_locked = bool((await lock_state_fn()).get("emergency_stop_locked", False))

    if watchdog is not None and hasattr(watchdog, "get_protection_status"):
        prot = watchdog.get_protection_status(
            deployment_role=deployment_role,
            stop_all_in_progress=stop_all_active,
            emergency_stop_locked=emergency_locked,
        )
    elif deployment_role == "preview":
        prot = {
            "ok": True,
            "accept_paid_starts": False,
            "reason": "preview_mode",
            "loops": {},
        }
    else:
        # AL-P1-06: Active mode with missing watchdog MUST fail closed (503, accept_paid_starts=False)
        prot = {
            "ok": False,
            "accept_paid_starts": False,
            "reason": "watchdog_unavailable",
            "loops": {},
        }

    backup_coord = getattr(state, "backup_coordinator", None)
    backup_barrier_ms = getattr(backup_coord, "last_backup_barrier_ms", None)
    last_backup_ts = getattr(backup_coord, "last_backup_completed_at_ms", None)
    backup_snapshot_age_ms = (
        max(0, int(time.time() * 1000) - int(last_backup_ts))
        if isinstance(last_backup_ts, int) and last_backup_ts > 0
        else None
    )

    body = {
        "ok": bool(prot["ok"]),
        "accept_paid_starts": bool(prot["accept_paid_starts"]),
        "deployment_role": deployment_role,
        "reason": prot.get("reason"),
        "loops": prot.get("loops", {}),
        "watchdog_heartbeat_age_ms": hb_age_ms,
        "watchdog_heartbeat_age_s": round(hb_age_ms / 1000.0, 3) if hb_age_ms is not None else None,
        "cleanup_backlog": cleanup_count,
        "cleanup_pending_count": cleanup_count,
        "write_lock_wait_p95_ms": lock_p95_ms,
        "write_lock_latency_ms": lock_p95_ms,
        "last_write_exec_ms": getattr(db_obj, "last_write_exec_ms", None),
        "begin_immediate_wait_ms": getattr(db_obj, "last_begin_immediate_wait_ms", None),
        "wal_size_bytes": getattr(db_obj, "wal_size_bytes", 0),
        "wal_pending_pages": getattr(db_obj, "wal_pending_pages", 0),
        "sqlite_busy_total": getattr(db_obj, "sqlite_busy_total", 0),
        "backup_barrier_ms": backup_barrier_ms,
        "backup_snapshot_age_ms": backup_snapshot_age_ms,
        "controller_epoch": controller_epoch,
    }
    status_code = 200 if prot["ok"] else 503
    return JSONResponse(status_code=status_code, content=body)


# ---------------------------------------------------------------------------
# Auth Endpoints (PII-Minimal AuthUser + Unified LogoutResult)
# ---------------------------------------------------------------------------


@router.get("/api/v1/auth/me")
async def auth_me(request: Request, response: Response) -> Any:
    state = request.app.state.app_state
    backend = state.auth_backend
    principal: Principal | None = getattr(request.state, "principal", None)
    response.headers["Cache-Control"] = "no-store"
    if principal is None:
        raw_login = getattr(backend, "login_url", None)
        return make_error_response(
            status_code=401,
            code="unauthenticated",
            message="Authentication required",
            request_id=_request_id(request),
            details={
                "auth_mode": getattr(backend, "mode", state.config.auth_mode),
                "login_url": raw_login if is_safe_relative_path(raw_login) else None,
            },
        )

    pending_admin_count: int | None = None
    if principal.is_admin():
        badge_fn = getattr(backend, "get_admin_badge_count", None)
        if callable(badge_fn):
            try:
                res = badge_fn(principal)
                pending_admin_count = int(await res if inspect.isawaitable(res) else res)
            except Exception:
                pending_admin_count = None

    quota_summary = await build_personal_quota_summary(state, principal.id, principal=principal)
    quota_profile = await state.repos.user_quotas.get_profile(principal.id)
    if quota_profile is None:
        quota_profile = principal.quota_profile

    return serialize_auth_user(
        principal,
        backend,
        request=request,
        quota_summary=quota_summary,
        quota_profile=quota_profile,
        pending_admin_count=pending_admin_count,
        expose_account_balance=bool(getattr(state.config, "expose_account_balance_to_users", False)),
    )


@router.post("/api/v1/auth/login")
async def auth_login(payload: LoginRequest, request: Request, response: Response) -> Any:
    state = request.app.state.app_state
    backend = state.auth_backend
    if not isinstance(backend, TokenAuthBackend):
        return make_error_response(
            status_code=400,
            code="login_not_supported",
            message=f"Token login is only available in 'token' auth mode (current: {state.config.auth_mode})",
            request_id=_request_id(request),
        )

    if not backend.verify_token(payload.token):
        raw_login = getattr(backend, "login_url", None)
        return make_error_response(
            status_code=401,
            code="invalid_credentials",
            message="Invalid access token",
            request_id=_request_id(request),
            details={
                "auth_mode": getattr(backend, "mode", state.config.auth_mode),
                "login_url": raw_login if is_safe_relative_path(raw_login) else None,
            },
        )

    await backend.refresh_recovery_epoch()
    secure = _is_https_request(request, state.config.trusted_proxies)
    backend.set_session_cookie(response, secure=secure)
    return {"authenticated": True}


@router.post("/api/v1/auth/logout")
async def auth_logout(request: Request, response: Response) -> Any:
    """Unified server-side logout revoking ONLY current JTI & closing JTI connections (P0-03 / P2-03A)."""
    state = request.app.state.app_state
    backend = state.auth_backend
    response.headers["Cache-Control"] = "no-store"
    principal = getattr(request.state, "principal", None)
    if principal is None:
        auth_http = getattr(backend, "authenticate_http", None)
        if callable(auth_http):
            try:
                cand = auth_http(request)
                resolved = await cand if inspect.isawaitable(cand) else cand
                if isinstance(resolved, Principal):
                    is_active = True
                    active_fn = getattr(backend, "is_principal_active", None)
                    if callable(active_fn):
                        active_res = active_fn(resolved, request)
                        is_active = bool(
                            await active_res if inspect.isawaitable(active_res) else active_res
                        )
                    if is_active:
                        principal = resolved
                        request.state.principal = resolved
            except AuthForbiddenError:
                pass
            except Exception as exc:
                logger.warning(
                    "Logout best-effort principal resolution failed (%s): %s",
                    type(exc).__name__,
                    exc or repr(exc),
                )
    try:
        result = await revoke_current_session(
            backend,
            request,
            response,
            connections=getattr(state, "connections", None),
            principal=principal,
        )
    except Exception:
        logger.exception("Auth backend logout failed")
        return make_error_response(
            status_code=500,
            code="logout_failed",
            message="Unable to terminate session cleanly",
            request_id=_request_id(request),
        )
    out = result.to_dict() if hasattr(result, "to_dict") else dict(result)
    if not out.get("ok", False) or not out.get("session_revoked", False):
        return make_error_response(
            status_code=500,
            code="logout_revocation_failed",
            message="Server could not confirm session revocation",
            request_id=_request_id(request),
            details={"session_revoked": False},
        )
    login_url = getattr(backend, "login_url", None)
    if login_url and is_safe_relative_path(login_url) and not out.get("login_url"):
        out["login_url"] = login_url
    return out


@router.api_route("/auth/login", methods=["GET", "HEAD"], response_class=HTMLResponse, include_in_schema=False)
async def token_login_page(request: Request) -> HTMLResponse:
    """Minimal self-contained precision-instrument token login page for interactive browsers."""
    state = request.app.state.app_state
    mode = html.escape(state.config.auth_mode)
    return HTMLResponse(
        content=f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Sign In — colab_easy2use</title>
  <link rel="stylesheet" href="/assets/design-tokens.css" />
  <link rel="stylesheet" href="/assets/lab-primitives.css" />
  <style>
    body {{
      margin: 0; font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg-canvas, #090A0B); color: var(--text-primary, #F2F4F7); min-height: 100vh;
      display: flex; align-items: center; justify-content: center; padding: 24px;
    }}
    .card {{
      width: 100%; max-width: 400px; background: var(--bg-surface, #111214);
      border: 1px solid var(--border-default, #2E3138); border-radius: 12px; padding: 28px;
    }}
    h1 {{ margin: 0 0 8px; font-size: 20px; color: var(--text-primary, #F2F4F7); }}
    p {{ margin: 0 0 18px; font-size: 14px; color: var(--text-muted, #8D94A1); }}
    input {{
      width: 100%; box-sizing: border-box; padding: 11px 14px; border-radius: 8px;
      border: 1px solid var(--border-control, #818894); background: var(--bg-canvas, #090A0B);
      color: var(--text-primary, #F2F4F7); font-size: 16px; margin-bottom: 12px;
    }}
    button {{
      width: 100%; padding: 11px 16px; border-radius: 8px; border: 0;
      background: var(--cta-bg, #F2F4F7); color: var(--cta-fg, #090A0B);
      font-weight: 600; font-size: 14px; cursor: pointer; min-height: 44px;
    }}
    .err {{ color: var(--sig-danger, #EF4444); font-size: 13px; min-height: 18px; margin-top: 10px; }}
  </style>
</head>
<body>
  <main class="card">
    <h1>colab_easy2use</h1>
    <p>Authentication mode: <code>{mode}</code>. Enter your access token to continue.</p>
    <form id="login-form">
      <input id="token" type="password" placeholder="COLAB_AUTH_TOKEN" autocomplete="current-password" required />
      <button type="submit">Sign In</button>
      <div id="err" class="err"></div>
    </form>
  </main>
  <script>
    document.getElementById('login-form').addEventListener('submit', async (e) => {{
      e.preventDefault();
      const errEl = document.getElementById('err');
      errEl.textContent = '';
      const token = document.getElementById('token').value.trim();
      const res = await fetch('/api/v1/auth/login', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ token }})
      }});
      if (res.ok) {{
        window.location.href = '/';
      }} else {{
        const data = await res.json().catch(() => ({{}}));
        errEl.textContent = (data.error && data.error.message) || 'Authentication failed';
      }}
    }});
  </script>
</body>
</html>"""
    )
