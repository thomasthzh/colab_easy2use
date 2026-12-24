from __future__ import annotations

import html
import inspect
import logging
import os
from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.responses import HTMLResponse

from .. import __version__
from ..auth.base import Principal
from ..auth.forward_auth import _extract_ip, _parse_trusted_proxies
from ..auth.middleware import make_error_response
from ..auth.token import TokenAuthBackend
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


@router.get("/api/v1/health/live")
async def health_live() -> dict[str, Any]:
    return {"ok": True, "version": __version__}


@router.get("/api/v1/health/ready")
async def health_ready(request: Request) -> dict[str, Any]:
    state = request.app.state.app_state
    db_ok = False
    try:
        if state.db is not None:
            row = await state.db.fetchone("SELECT 1 AS ok")
            db_ok = row is not None
    except Exception:
        db_ok = False

    provider = getattr(state, "provider", None)
    provider_name = getattr(provider, "name", "mock" if state.config.mock_mode else "cli")
    is_mock = bool(getattr(provider, "is_mock", state.config.mock_mode))
    return {
        "ok": db_ok,
        "db": db_ok,
        "provider": provider_name,
        "mock": is_mock,
        "auth_mode": state.config.auth_mode,
        "instance_id": getattr(state, "instance_id", ""),
    }


@router.get("/api/v1/auth/me")
async def auth_me(request: Request) -> dict[str, Any]:
    state = request.app.state.app_state
    backend = state.auth_backend
    principal: Principal | None = getattr(request.state, "principal", None)
    if principal is None:
        return make_error_response(
            status_code=401,
            code="unauthenticated",
            message="Authentication required",
            request_id=_request_id(request),
            details={
                "auth_mode": getattr(backend, "mode", state.config.auth_mode),
                "login_url": getattr(backend, "login_url", None),
            },
        )  # type: ignore[return-value]
    return principal.to_dict(
        mode=getattr(backend, "mode", state.config.auth_mode),
        can_logout=bool(getattr(backend, "can_logout", False)),
        login_url=getattr(backend, "login_url", None),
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
        return make_error_response(
            status_code=401,
            code="invalid_credentials",
            message="Invalid access token",
            request_id=_request_id(request),
            details={
                "auth_mode": getattr(backend, "mode", state.config.auth_mode),
                "login_url": getattr(backend, "login_url", None),
            },
        )

    secure = _is_https_request(request, state.config.trusted_proxies)
    backend.set_session_cookie(response, secure=secure)
    return {"authenticated": True}


@router.post("/api/v1/auth/logout")
async def auth_logout(request: Request, response: Response) -> Any:
    state = request.app.state.app_state
    backend = state.auth_backend
    logout_fn = getattr(backend, "logout", None)
    try:
        if callable(logout_fn):
            result = logout_fn(request, response)
            if inspect.isawaitable(result):
                await result
        elif isinstance(backend, TokenAuthBackend):
            backend.clear_session_cookie(response)
    except Exception:
        logger.exception("Auth backend logout failed")
        return make_error_response(
            status_code=500,
            code="logout_failed",
            message="Unable to terminate session cleanly",
            request_id=_request_id(request),
        )
    return {"ok": True}


@router.get("/auth/login", response_class=HTMLResponse, include_in_schema=False)
async def token_login_page(request: Request) -> HTMLResponse:
    """Minimal self-contained token login page for interactive browsers in token mode."""
    state = request.app.state.app_state
    mode = html.escape(state.config.auth_mode)
    return HTMLResponse(
        content=f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Sign In — colab_easy2use</title>
  <style>
    body {{
      margin: 0; font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #0b1020; color: #e2e8f0; min-height: 100vh;
      display: flex; align-items: center; justify-content: center; padding: 24px;
    }}
    .card {{
      width: 100%; max-width: 400px; background: #131b31; border: 1px solid #243252;
      border-radius: 16px; padding: 28px; box-shadow: 0 20px 50px rgba(0,0,0,0.4);
    }}
    h1 {{ margin: 0 0 8px; font-size: 20px; color: #f8fafc; }}
    p {{ margin: 0 0 18px; font-size: 14px; color: #94a3b8; }}
    input {{
      width: 100%; box-sizing: border-box; padding: 11px 14px; border-radius: 10px;
      border: 1px solid #334155; background: #0b1020; color: #f8fafc; font-size: 14px;
      margin-bottom: 12px;
    }}
    button {{
      width: 100%; padding: 11px 16px; border-radius: 10px; border: 0;
      background: #3b82f6; color: #fff; font-weight: 600; font-size: 14px; cursor: pointer;
    }}
    .err {{ color: #f87171; font-size: 13px; min-height: 18px; margin-top: 10px; }}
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
