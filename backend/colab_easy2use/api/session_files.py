"""Session remote file manager API (/content-jailed list, streamed upload, download, delete)."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import os
import posixpath
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from ..auth.base import Principal
from ..auth.middleware import make_error_response

router = APIRouter(prefix="/api/v1", tags=["session-files"])

MAX_UPLOAD_BYTES: int = 256 * 1024 * 1024  # 256 MiB
_CONTENT_ROOT: str = "/content"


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


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _validate_remote_path(raw: str, *, allow_root: bool = True) -> str:
    """Strictly validate and normalize a remote path jailed within `/content`."""
    if not isinstance(raw, str):
        raise ValueError("Remote path must be a string")
    if "\x00" in raw or _has_control_chars(raw) or "\\" in raw:
        raise ValueError("Remote path contains disallowed control characters or backslashes")

    text = raw.strip()
    if not text:
        if allow_root:
            return _CONTENT_ROOT
        raise ValueError("Remote path must not be empty")

    # Reject explicit '..' segments before normalization so traversal attempts fail closed.
    raw_segments = text.split("/")
    if any(seg == ".." for seg in raw_segments):
        raise ValueError("Parent directory traversal ('..') is not allowed")

    if text.startswith("/"):
        joined = PurePosixPath(text)
    else:
        joined = PurePosixPath(_CONTENT_ROOT) / PurePosixPath(text)

    normalized = posixpath.normpath(str(joined))
    if normalized != _CONTENT_ROOT and not normalized.startswith(_CONTENT_ROOT + "/"):
        raise ValueError("Remote path must reside within /content")
    if normalized == _CONTENT_ROOT and not allow_root:
        raise ValueError("Operation is not permitted on the /content root directory")
    return normalized


def _validate_filename(raw: str | None) -> str:
    """URL-decode once and validate a single safe filename."""
    if not isinstance(raw, str):
        raise ValueError("Filename is required")
    decoded = unquote(raw).strip()
    if not decoded:
        raise ValueError("Filename must not be empty")
    if decoded in (".", ".."):
        raise ValueError("Invalid filename")
    if (
        "/" in decoded
        or "\\" in decoded
        or '"' in decoded
        or ";" in decoded
        or "\x00" in decoded
        or _has_control_chars(decoded)
    ):
        raise ValueError("Filename contains disallowed characters")
    if len(decoded) > 255:
        raise ValueError("Filename exceeds maximum length of 255 characters")
    return decoded


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        with contextlib.suppress(BaseException):
            task.exception()


def _provider_remote_path(safe_path: str, provider: Any) -> str:
    """Align with CliColabProvider Contents API paths (`content/...`) while keeping `/content/...` for mock."""
    if bool(getattr(provider, "is_mock", False)):
        return safe_path
    return safe_path.lstrip("/")


def _record_files_activity(app_state: Any, session_id: str, action: str) -> None:
    watchdog = getattr(app_state, "watchdog", None)
    if watchdog is None:
        return
    fn = getattr(watchdog, "record_activity", None)
    if not callable(fn):
        return
    if inspect.iscoroutinefunction(fn):
        with contextlib.suppress(RuntimeError):
            task = asyncio.get_running_loop().create_task(
                fn(session_id=session_id, source=f"files:{action}")
            )
            task.add_done_callback(_consume_task_exception)
    else:
        with contextlib.suppress(Exception):
            fn(session_id=session_id, source=f"files:{action}")


async def _authorize_running_session(
    request: Request, session_id: str
) -> tuple[dict[str, Any] | None, Any | None]:
    state = request.app.state.app_state
    request_id = _request_id(request)
    principal = _principal(request)

    if state.config.auth_mode != "none" and principal is None:
        return None, make_error_response(
            status_code=401,
            code="unauthenticated",
            message="Authentication required",
            request_id=request_id,
        )

    session = await state.repos.sessions.get(session_id)
    if session is None:
        return None, make_error_response(
            status_code=404,
            code="not_found",
            message=f"Session '{session_id}' not found",
            request_id=request_id,
        )

    if not _can_access(principal, session.get("owner"), state):
        return None, make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to access this session",
            request_id=request_id,
        )

    if session.get("status") != "RUNNING" or session.get("external_unmanaged"):
        return None, make_error_response(
            status_code=409,
            code="session_not_running",
            message="Session must be RUNNING and managed to access remote files",
            request_id=request_id,
            details={"status": session.get("status")},
        )

    return session, None


def _create_private_temp_file(suffix: str = "") -> Path:
    """Create a 0600 temporary file and return its Path."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
        tmp_path = Path(tf.name)
    with contextlib.suppress(OSError):
        os.chmod(tmp_path, 0o600)
    return tmp_path


@router.get("/sessions/{session_id}/files")
async def list_session_files(
    session_id: str,
    request: Request,
    path: str = Query(default="/content"),
) -> Any:
    request_id = _request_id(request)
    session, err = await _authorize_running_session(request, session_id)
    if err is not None:
        return err
    assert session is not None

    try:
        safe_path = _validate_remote_path(path, allow_root=True)
    except ValueError as exc:
        return make_error_response(
            status_code=400,
            code="invalid_path",
            message=str(exc),
            request_id=request_id,
        )

    state = request.app.state.app_state
    provider = state.provider
    list_fn = getattr(provider, "list_files", None)
    if not callable(list_fn):
        return make_error_response(
            status_code=501,
            code="not_supported",
            message="Active provider does not support listing remote files",
            request_id=request_id,
        )

    provider_id = str(session.get("provider_id") or session_id)
    session_name = str(session.get("name") or provider_id)
    items = await list_fn(provider_id, safe_path, name=session_name)
    _record_files_activity(state, session_id, "list")
    return {"path": safe_path, "items": items}


@router.post("/sessions/{session_id}/files/upload")
async def upload_session_file(
    session_id: str,
    request: Request,
    dir: str = Query(default="/content"),
    filename: str | None = Query(default=None),
) -> Any:
    request_id = _request_id(request)
    session, err = await _authorize_running_session(request, session_id)
    if err is not None:
        return err
    assert session is not None

    try:
        safe_dir = _validate_remote_path(dir, allow_root=True)
        raw_name = request.headers.get("x-filename") or filename
        safe_name = _validate_filename(raw_name)
    except ValueError as exc:
        return make_error_response(
            status_code=400,
            code="invalid_path",
            message=str(exc),
            request_id=request_id,
        )

    state = request.app.state.app_state
    provider = state.provider
    upload_fn = getattr(provider, "upload_file", None)
    if not callable(upload_fn):
        return make_error_response(
            status_code=501,
            code="not_supported",
            message="Active provider does not support uploading remote files",
            request_id=request_id,
        )

    remote_path = f"{safe_dir.rstrip('/')}/{safe_name}"
    tmp_path: Path | None = None
    total_bytes = 0
    try:
        tmp_path = _create_private_temp_file(suffix=".upload")
        with tmp_path.open("wb") as fh:
            async for chunk in request.stream():
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    return make_error_response(
                        status_code=413,
                        code="payload_too_large",
                        message=f"Upload exceeds maximum allowed size of {MAX_UPLOAD_BYTES} bytes",
                        request_id=request_id,
                        details={"max_bytes": MAX_UPLOAD_BYTES},
                    )
                fh.write(chunk)

        provider_id = str(session.get("provider_id") or session_id)
        session_name = str(session.get("name") or provider_id)
        await upload_fn(
            provider_id,
            tmp_path,
            _provider_remote_path(remote_path, provider),
            name=session_name,
        )
        _record_files_activity(state, session_id, "upload")
        return {"ok": True, "path": remote_path, "size": total_bytes}
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


@router.get("/sessions/{session_id}/files/download")
async def download_session_file(
    session_id: str,
    request: Request,
    path: str = Query(...),
) -> Any:
    request_id = _request_id(request)
    session, err = await _authorize_running_session(request, session_id)
    if err is not None:
        return err
    assert session is not None

    try:
        safe_path = _validate_remote_path(path, allow_root=False)
        safe_name = _validate_filename(PurePosixPath(safe_path).name)
    except ValueError as exc:
        return make_error_response(
            status_code=400,
            code="invalid_path",
            message=str(exc),
            request_id=request_id,
        )

    state = request.app.state.app_state
    provider = state.provider
    download_fn = getattr(provider, "download_file", None)
    if not callable(download_fn):
        return make_error_response(
            status_code=501,
            code="not_supported",
            message="Active provider does not support downloading remote files",
            request_id=request_id,
        )

    tmp_path = _create_private_temp_file(suffix=".download")
    hand_off_to_response = False
    try:
        provider_id = str(session.get("provider_id") or session_id)
        session_name = str(session.get("name") or provider_id)
        dl_kwargs: dict[str, Any] = {"name": session_name}
        with contextlib.suppress(TypeError, ValueError):
            sig = inspect.signature(download_fn)
            if "read_bytes" in sig.parameters:
                dl_kwargs["read_bytes"] = False
        result = await download_fn(
            provider_id,
            _provider_remote_path(safe_path, provider),
            tmp_path,
            **dl_kwargs,
        )
        if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            if isinstance(result, (bytes, bytearray)) and len(result) > 0:
                if len(result) > MAX_UPLOAD_BYTES:
                    return make_error_response(
                        status_code=413,
                        code="payload_too_large",
                        message=f"File exceeds maximum allowed download size of {MAX_UPLOAD_BYTES} bytes",
                        request_id=request_id,
                    )
                tmp_path.write_bytes(bytes(result))
            elif result is None:
                return make_error_response(
                    status_code=404,
                    code="not_found",
                    message=f"Remote file '{safe_path}' not found",
                    request_id=request_id,
                )

        file_size = tmp_path.stat().st_size
        if file_size > MAX_UPLOAD_BYTES:
            return make_error_response(
                status_code=413,
                code="payload_too_large",
                message=f"File exceeds maximum allowed download size of {MAX_UPLOAD_BYTES} bytes",
                request_id=request_id,
                details={"max_bytes": MAX_UPLOAD_BYTES},
            )

        _record_files_activity(state, session_id, "download")
        hand_off_to_response = True
        return FileResponse(
            tmp_path,
            filename=safe_name,
            media_type="application/octet-stream",
            headers={
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "no-store",
            },
            background=BackgroundTask(os.unlink, str(tmp_path)),
        )
    finally:
        if not hand_off_to_response:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


@router.delete("/sessions/{session_id}/files")
async def delete_session_file(
    session_id: str,
    request: Request,
    path: str = Query(...),
) -> Any:
    request_id = _request_id(request)
    session, err = await _authorize_running_session(request, session_id)
    if err is not None:
        return err
    assert session is not None

    try:
        safe_path = _validate_remote_path(path, allow_root=False)
    except ValueError as exc:
        return make_error_response(
            status_code=400,
            code="invalid_path",
            message=str(exc),
            request_id=request_id,
        )

    state = request.app.state.app_state
    provider = state.provider
    delete_fn = getattr(provider, "delete_file", None)
    if not callable(delete_fn):
        return make_error_response(
            status_code=501,
            code="not_supported",
            message="Active provider does not support deleting remote files",
            request_id=request_id,
        )

    provider_id = str(session.get("provider_id") or session_id)
    session_name = str(session.get("name") or provider_id)
    await delete_fn(provider_id, safe_path, name=session_name)
    _record_files_activity(state, session_id, "delete")
    return {"ok": True, "deleted": safe_path}
