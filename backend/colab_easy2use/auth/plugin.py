from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import logging
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from .base import AUTH_PLUGIN_API_VERSION, AuthBackend

logger = logging.getLogger(__name__)

_RESERVED_PUBLIC_PREFIXES: tuple[str, ...] = (
    "/api",
    "/marimo",
    "/llama",
    "/comfy",
    "/webui",
    "/files",
    "/tb",
)


def _is_async_callable(obj: Any) -> bool:
    if obj is None or not callable(obj):
        return False
    if inspect.iscoroutinefunction(obj):
        return True
    call_attr = getattr(obj, "__call__", None)
    return inspect.iscoroutinefunction(call_attr)


def _is_file_spec(target: str) -> bool:
    if target.endswith(".py"):
        return True
    if os.path.sep in target or "/" in target or "\\" in target:
        return True
    return Path(target).is_file()


def _load_module_from_file(file_path: str) -> Any:
    resolved = Path(file_path).expanduser().resolve()
    if not resolved.is_file():
        raise RuntimeError(f"Auth plugin file not found: {resolved}")
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
    module_name = f"colab_easy2use_auth_plugin_{resolved.stem}_{digest}"
    spec = importlib.util.spec_from_file_location(module_name, str(resolved))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to build module spec for auth plugin: {resolved}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_plugin_public_paths(raw_paths: Any, *, plugin_spec: str) -> tuple[str, ...]:
    """Validate plugin-declared public_paths so malformed/overbroad entries fail closed at startup."""
    if raw_paths is None:
        return ()
    if not isinstance(raw_paths, tuple):
        raise RuntimeError(
            f"Auth plugin {plugin_spec!r} public_paths must be a tuple[str, ...], "
            f"got {type(raw_paths).__name__}"
        )

    validated: list[str] = []
    for entry in raw_paths:
        if not isinstance(entry, str) or not entry:
            raise RuntimeError(
                f"Auth plugin {plugin_spec!r} public_paths entries must be non-empty strings"
            )
        if not entry.startswith("/"):
            raise RuntimeError(
                f"Auth plugin {plugin_spec!r} public_paths entry {entry!r} must be an absolute path starting with '/'"
            )
        if any(ch in entry for ch in ("\r", "\n", "\x00", " ", "\t", "\\", "?", "#")):
            raise RuntimeError(
                f"Auth plugin {plugin_spec!r} public_paths entry {entry!r} contains forbidden characters"
            )
        if "//" in entry or ".." in entry.split("/"):
            raise RuntimeError(
                f"Auth plugin {plugin_spec!r} public_paths entry {entry!r} contains traversal or empty segments"
            )
        if "*" in entry:
            raise RuntimeError(
                f"Auth plugin {plugin_spec!r} public_paths entry {entry!r} must not use wildcards; "
                "declare explicit paths or a trailing-slash non-root prefix (e.g. '/auth/sso/')"
            )
        if entry == "/":
            raise RuntimeError(
                f"Auth plugin {plugin_spec!r} public_paths must not declare unrestricted root '/'"
            )

        normalized = entry.rstrip("/")
        for reserved in _RESERVED_PUBLIC_PREFIXES:
            if normalized == reserved or normalized.startswith(reserved + "/"):
                raise RuntimeError(
                    f"Auth plugin {plugin_spec!r} public_paths entry {entry!r} overlaps "
                    f"reserved protected namespace {reserved!r}"
                )
        validated.append(entry)

    return tuple(validated)


def _validate_string_tuple(raw: Any, *, attr_name: str, plugin_spec: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, tuple) or not all(isinstance(x, str) and x.strip() for x in raw):
        raise RuntimeError(
            f"Auth plugin {plugin_spec!r} {attr_name} must be a tuple of non-empty strings"
        )
    return tuple(x.strip().lower() for x in raw)


def _is_strict_plugin_version_enforced(state: Any) -> bool:
    cfg = getattr(state, "config", None)
    if cfg is not None:
        if getattr(cfg, "is_production", False) or not getattr(cfg, "mock_mode", True):
            return True
        return False
    env_name = os.environ.get("COLAB_ENV", "").strip().lower()
    mock_raw = os.environ.get("COLAB_MOCK_MODE", "").strip().lower()
    if env_name in {"prod", "production"}:
        return True
    if mock_raw in {"0", "false", "no", "off"}:
        return True
    return False


def load_auth_plugin(plugin_spec: str, app: FastAPI, state: Any) -> AuthBackend:
    """Dynamically load COLAB_AUTH_PLUGIN (`pkg.mod:register_auth` or `/abs/path.py:register_auth`).

    Enforces `authenticate_http`, `authenticate_ws`, strict `public_paths`, and
    `plugin_api_version == "2.0"` fail-closed checks.
    """
    cleaned = (plugin_spec or "").strip()
    if not cleaned:
        raise RuntimeError("COLAB_AUTH_PLUGIN must be set when COLAB_AUTH_MODE=plugin")
    if ":" not in cleaned:
        raise RuntimeError(
            "COLAB_AUTH_PLUGIN must have the format 'module.path:register_auth' "
            "or '/abs/path/to/plugin.py:register_auth'"
        )

    target, attr_name = cleaned.rsplit(":", 1)
    target = target.strip()
    attr_name = attr_name.strip()
    if not target or not attr_name:
        raise RuntimeError(f"Invalid COLAB_AUTH_PLUGIN specification: {plugin_spec!r}")

    try:
        if _is_file_spec(target):
            module = _load_module_from_file(target)
        else:
            module = importlib.import_module(target)
    except Exception as exc:
        raise RuntimeError(f"Failed to import auth plugin {target!r}: {exc}") from exc

    factory = getattr(module, attr_name, None)
    if factory is None or not callable(factory):
        raise RuntimeError(f"Auth plugin callable {attr_name!r} not found in {target!r}")

    try:
        backend = factory(app, state)
    except Exception as exc:
        raise RuntimeError(f"Auth plugin {cleaned!r} raised during registration: {exc}") from exc

    if backend is None:
        raise RuntimeError(f"Auth plugin {cleaned!r} returned None instead of an AuthBackend")

    auth_http = getattr(backend, "authenticate_http", None)
    auth_ws = getattr(backend, "authenticate_ws", None)
    if not _is_async_callable(auth_http) or not _is_async_callable(auth_ws):
        raise RuntimeError(
            f"Auth plugin {cleaned!r} must return an object implementing async "
            "authenticate_http(request) and async authenticate_ws(websocket)"
        )

    # Enforce plugin_api_version == "2.0" fail-closed on mismatch or in production/non-mock deployments.
    declared_ver = getattr(backend, "plugin_api_version", None)
    if declared_ver is not None:
        if str(declared_ver).strip() != AUTH_PLUGIN_API_VERSION:
            raise RuntimeError(
                f"Auth plugin {cleaned!r} declared incompatible plugin_api_version={declared_ver!r}; "
                f"expected {AUTH_PLUGIN_API_VERSION!r}"
            )
    else:
        if _is_strict_plugin_version_enforced(state):
            raise RuntimeError(
                f"Auth plugin {cleaned!r} must declare plugin_api_version = {AUTH_PLUGIN_API_VERSION!r} "
                "(fail-closed in non-mock/production mode)"
            )
        logger.warning(
            "Auth plugin %r omitted plugin_api_version; applying v2 safe defaults in mock mode",
            cleaned,
        )
        try:
            setattr(backend, "plugin_api_version", AUTH_PLUGIN_API_VERSION)
            setattr(backend, "_legacy_v1_mock_plugin", True)
        except Exception:
            pass

    if hasattr(backend, "public_paths"):
        validated_paths = validate_plugin_public_paths(
            getattr(backend, "public_paths"), plugin_spec=cleaned
        )
        try:
            setattr(backend, "public_paths", validated_paths)
        except Exception:
            pass
    else:
        setattr(backend, "public_paths", ())

    if hasattr(backend, "csrf_exempt_paths"):
        validated_csrf_exempt = validate_plugin_public_paths(
            getattr(backend, "csrf_exempt_paths"), plugin_spec=cleaned
        )
        try:
            setattr(backend, "csrf_exempt_paths", validated_csrf_exempt)
        except Exception:
            pass
    else:
        try:
            setattr(backend, "csrf_exempt_paths", ())
        except Exception:
            pass

    if hasattr(backend, "sensitive_headers"):
        _validate_string_tuple(
            getattr(backend, "sensitive_headers"), attr_name="sensitive_headers", plugin_spec=cleaned
        )
    if hasattr(backend, "sensitive_cookies"):
        _validate_string_tuple(
            getattr(backend, "sensitive_cookies"), attr_name="sensitive_cookies", plugin_spec=cleaned
        )
    if hasattr(backend, "allowed_proxy_cookies"):
        _validate_string_tuple(
            getattr(backend, "allowed_proxy_cookies"),
            attr_name="allowed_proxy_cookies",
            plugin_spec=cleaned,
        )

    if not hasattr(backend, "mode"):
        setattr(backend, "mode", "plugin")
    if not hasattr(backend, "can_logout"):
        setattr(backend, "can_logout", callable(getattr(backend, "logout", None)))
    if not hasattr(backend, "default_deny_cookies"):
        try:
            setattr(backend, "default_deny_cookies", True)
        except Exception:
            pass
    if not hasattr(backend, "login_url"):
        try:
            setattr(backend, "login_url", None)
        except Exception:
            pass

    mount_fn = getattr(backend, "mount_routes", None)
    if callable(mount_fn):
        mount_fn(app)

    return backend
