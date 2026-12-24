from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from .base import AuthBackend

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


def load_auth_plugin(plugin_spec: str, app: FastAPI, state: Any) -> AuthBackend:
    """Dynamically load COLAB_AUTH_PLUGIN (`pkg.mod:register_auth` or `/abs/path.py:register_auth`).

    Validates that the returned backend implements both async `authenticate_http`
    and async `authenticate_ws`, and that `public_paths` is strictly safe.
    Raises RuntimeError on any failure to abort startup.
    """
    cleaned = (plugin_spec or "").strip()
    if not cleaned:
        raise RuntimeError("COLAB_AUTH_PLUGIN must be set when COLAB_AUTH_MODE=plugin")
    if ":" not in cleaned:
        raise RuntimeError(
            "COLAB_AUTH_PLUGIN must have the format 'module.path:register_auth' "
            "or '/abs/path/to/plugin.py:register_auth'"
        )

    # Use rsplit so Windows drive letters (e.g. C:\path\plugin.py:register_auth) work cleanly.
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

    # Validate public_paths strictly so misconfigured plugins cannot fail open!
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

    if hasattr(backend, "sensitive_headers"):
        _validate_string_tuple(
            getattr(backend, "sensitive_headers"), attr_name="sensitive_headers", plugin_spec=cleaned
        )
    if hasattr(backend, "sensitive_cookies"):
        _validate_string_tuple(
            getattr(backend, "sensitive_cookies"), attr_name="sensitive_cookies", plugin_spec=cleaned
        )

    # Ensure standard optional attributes exist with safe defaults
    if not hasattr(backend, "mode"):
        setattr(backend, "mode", "plugin")
    if not hasattr(backend, "can_logout"):
        setattr(backend, "can_logout", callable(getattr(backend, "logout", None)))

    return backend
