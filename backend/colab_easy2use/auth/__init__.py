from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI

from .base import AuthBackend, AuthForbiddenError, Principal
from .forward_auth import ForwardAuthBackend
from .middleware import (
    AuthMiddleware,
    CORE_PUBLIC_PATHS,
    ToolOriginIsolationMiddleware,
    authenticate_websocket,
    is_public_path,
    make_error_response,
)
from .none import NoneAuthBackend
from .plugin import load_auth_plugin
from .token import SESSION_COOKIE_NAME, TokenAuthBackend


def build_auth_backend(settings: Any, app: FastAPI, state: Any) -> AuthBackend:
    """Factory creating the configured AuthBackend from Settings."""
    mode = str(getattr(settings, "auth_mode", "none") or "none").strip().lower()
    if mode == "none":
        return NoneAuthBackend()
    if mode == "token":
        token = str(getattr(settings, "auth_token", "") or "")
        return TokenAuthBackend(token=token)
    if mode == "forward_auth":
        header = str(getattr(settings, "forward_auth_header", "X-Forwarded-User") or "X-Forwarded-User")
        trusted = getattr(settings, "trusted_proxies", ("127.0.0.1/32", "::1/128"))
        admin_users = getattr(
            settings,
            "forward_auth_admin_users",
            os.environ.get("COLAB_FORWARD_AUTH_ADMIN_USERS", ""),
        )
        return ForwardAuthBackend(
            header_name=header,
            trusted_proxies=trusted,
            admin_users=admin_users,
        )
    if mode == "plugin":
        spec = str(getattr(settings, "auth_plugin", "") or "")
        return load_auth_plugin(spec, app, state)
    raise ValueError(f"Unsupported COLAB_AUTH_MODE: {mode!r}. Expected none|token|forward_auth|plugin")


__all__ = [
    "AuthBackend",
    "AuthForbiddenError",
    "AuthMiddleware",
    "CORE_PUBLIC_PATHS",
    "ForwardAuthBackend",
    "NoneAuthBackend",
    "Principal",
    "SESSION_COOKIE_NAME",
    "TokenAuthBackend",
    "ToolOriginIsolationMiddleware",
    "authenticate_websocket",
    "build_auth_backend",
    "is_public_path",
    "load_auth_plugin",
    "make_error_response",
]
