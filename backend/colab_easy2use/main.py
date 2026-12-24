from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .api import ALL_ROUTERS
from .auth import (
    AuthBackend,
    AuthMiddleware,
    ToolOriginIsolationMiddleware,
    build_auth_backend,
    make_error_response,
)
from .config import Settings, load_settings
from .db.repositories import RevisionConflictError
from .providers.base import ColabProvider, ProviderError
from .services.budget import BudgetExceededError
from .state import AppState, create_app_state

logger = logging.getLogger(__name__)

_SPA_FALLBACK_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>colab_easy2use</title>
</head>
<body>
  <div id="root">
    <h1>colab_easy2use API Online</h1>
    <p>Frontend bundle has not been built yet. Run <code>npm run build</code> inside <code>frontend/</code>.</p>
  </div>
</body>
</html>"""


def _req_id(request: Request) -> str:
    return getattr(request.state, "request_id", "") or ""


def _validate_cors_origins(origins: tuple[str, ...] | list[str]) -> list[str]:
    """Reject wildcard or malformed CORS origins when credentials are enabled."""
    validated: list[str] = []
    for raw in origins:
        origin = str(raw).strip()
        if not origin:
            continue
        if origin == "*" or "*" in origin:
            raise ValueError(
                "Wildcard COLAB_CORS_ORIGINS is not permitted when credentials are enabled; "
                "specify explicit origins (e.g. 'https://colab.example.com')."
            )
        parsed = urlparse(origin)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.path not in {"", "/"}:
            raise ValueError(
                f"Invalid COLAB_CORS_ORIGINS entry {origin!r}; expected explicit 'scheme://host[:port]'."
            )
        validated.append(f"{parsed.scheme}://{parsed.netloc}")
    return validated


def _sanitize_validation_errors(raw_errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return safe public validation fields without leaking internal stack or raw values."""
    sanitized: list[dict[str, Any]] = []
    for err in raw_errors:
        sanitized.append(
            {
                "loc": list(err.get("loc") or ()),
                "msg": str(err.get("msg") or "Invalid value"),
                "type": str(err.get("type") or "value_error"),
            }
        )
    return sanitized


_CANONICAL_PROVIDER_MESSAGES: dict[str, str] = {
    "provider_error": "Provider operation failed.",
    "capacity_503": "Requested GPU accelerator is temporarily at capacity.",
    "rate_limit_429": "Provider rate limit reached; please retry shortly.",
    "auth_error": "Provider authentication failed; re-authenticate the Colab CLI.",
    "provider_timeout": "Provider operation timed out; verifying runtime status.",
    "termination_failed": "Provider failed to confirm runtime termination; marked CLEANUP_PENDING.",
}


def _sanitize_public_error_message(
    message: str,
    *,
    code: str = "provider_error",
    fallback: str = "Provider operation failed.",
) -> str:
    """Return a clean public error message without leaking raw CLI stderr/stdout/paths/tokens."""
    if code in _CANONICAL_PROVIDER_MESSAGES:
        return _CANONICAL_PROVIDER_MESSAGES[code]
    text = (message or "").strip()
    if not text:
        return fallback
    first_line = text.splitlines()[0].strip()
    lower = first_line.lower()
    if any(
        tok in lower
        for tok in (
            "traceback",
            "stderr",
            "stdout",
            "exit code",
            "http://",
            "https://",
            "bearer ",
            "authorization:",
            "sk-",
            "ya29.",
            "/home/",
            "/root/",
            "c:\\",
        )
    ):
        return fallback
    return first_line[:240]


def _sanitize_error_details(details: dict[str, Any] | None) -> dict[str, Any]:
    """Strip potentially sensitive raw command output / stack details from public API errors."""
    if not isinstance(details, dict):
        return {}
    blocked_keys = {"stdout", "stderr", "raw_output", "traceback", "command", "token", "secret"}
    return {
        k: v
        for k, v in details.items()
        if str(k).lower() not in blocked_keys
    }


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(BudgetExceededError)
    async def handle_budget_exceeded(request: Request, exc: BudgetExceededError) -> Any:
        return make_error_response(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            request_id=_req_id(request),
            details=_sanitize_error_details(exc.details),
        )

    @app.exception_handler(RevisionConflictError)
    async def handle_revision_conflict(request: Request, exc: RevisionConflictError) -> Any:
        return make_error_response(
            status_code=409,
            code="revision_conflict",
            message=str(exc),
            request_id=_req_id(request),
            details={"expected": exc.expected, "actual": exc.actual},
        )

    @app.exception_handler(ProviderError)
    async def handle_provider_error(request: Request, exc: ProviderError) -> Any:
        return make_error_response(
            status_code=exc.status_code,
            code=exc.code,
            message=_sanitize_public_error_message(exc.message, code=exc.code),
            request_id=_req_id(request),
            details=_sanitize_error_details(exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> Any:
        return make_error_response(
            status_code=422,
            code="validation_error",
            message="Request validation failed",
            request_id=_req_id(request),
            details={"errors": jsonable_encoder(_sanitize_validation_errors(exc.errors()))},
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> Any:
        if isinstance(exc.detail, dict) and "code" in exc.detail:
            code = str(exc.detail["code"])
            message = str(exc.detail.get("message", "HTTP error"))
            details = exc.detail.get("details") or {}
        else:
            code = f"http_{exc.status_code}"
            message = str(exc.detail) if exc.detail else "HTTP error"
            details = {}
        return make_error_response(
            status_code=exc.status_code,
            code=code,
            message=message,
            request_id=_req_id(request),
            details=details,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> Any:
        logger.exception("Unhandled error for %s %s", request.method, request.url.path)
        return make_error_response(
            status_code=500,
            code="internal_error",
            message="Internal server error",
            request_id=_req_id(request),
        )


def _register_spa_routes(app: FastAPI, static_dir: Path) -> None:
    resolved_root = static_dir.resolve()

    def _serve_index() -> Any:
        index_file = resolved_root / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        return HTMLResponse(content=_SPA_FALLBACK_HTML, status_code=200)

    def _safe_static_file(rel_path: str) -> Path | None:
        if not rel_path or ".." in rel_path or "\\" in rel_path or "\x00" in rel_path:
            return None
        try:
            candidate = (resolved_root / rel_path.lstrip("/")).resolve()
        except OSError:
            return None
        if not candidate.is_relative_to(resolved_root):
            return None
        if candidate.is_file():
            return candidate
        return None

    @app.get("/", include_in_schema=False)
    async def spa_root() -> Any:
        return _serve_index()

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str, request: Request) -> Any:
        # NEVER swallow /api/* 404s into SPA index.html!
        if full_path == "api" or full_path.startswith("api/"):
            return make_error_response(
                status_code=404,
                code="not_found",
                message=f"API endpoint '/{full_path}' not found",
                request_id=_req_id(request),
            )

        static_file = _safe_static_file(full_path)
        if static_file is not None:
            return FileResponse(static_file)

        # Explicit SPA routes fall back to index.html; unknown paths return 404 JSON.
        clean_path = full_path.strip("/")
        top_segment = clean_path.split("/", 1)[0] if clean_path else ""
        if clean_path == "" or top_segment in {"tools", "queue", "learn", "analytics"}:
            return _serve_index()

        return make_error_response(
            status_code=404,
            code="not_found",
            message=f"Resource '/{full_path}' not found",
            request_id=_req_id(request),
        )


def create_app(
    config: Settings | None = None,
    *,
    provider: ColabProvider | None = None,
    auth_backend: AuthBackend | None = None,
    start_loops: bool = True,
) -> FastAPI:
    """Build and wire the complete FastAPI application."""
    cfg = config or load_settings()
    validated_cors = _validate_cors_origins(cfg.cors_origins) if cfg.cors_origins else []
    app_state: AppState = create_app_state(cfg, provider=provider, auth_backend=auth_backend)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        # Stateless loopback transport: zero shared cookie jar, trust_env=False (no env proxy hijack).
        fastapi_app.state.proxy_transport = httpx.AsyncHTTPTransport(trust_env=False)
        await app_state.startup(start_loops=start_loops)
        try:
            yield
        finally:
            await app_state.shutdown()
            await fastapi_app.state.proxy_transport.aclose()

    # Disable framework Swagger/ReDoc UIs so zero external CDN scripts/styles can ever be served.
    app = FastAPI(
        title="colab_easy2use",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    # Resolve pluggable auth backend eagerly so misconfigured tokens or broken plugins abort startup!
    resolved_auth = auth_backend or build_auth_backend(cfg, app, app_state)
    app_state.auth_backend = resolved_auth
    app.state.app_state = app_state
    app.state.auth_backend = resolved_auth

    app.add_middleware(AuthMiddleware, auth_backend=resolved_auth)
    if validated_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=validated_cors,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    # Outermost middleware: runs BEFORE CORSMiddleware so even OPTIONS preflights on
    # COLAB_TOOL_PROXY_ORIGIN return 403 proxy_origin_isolated universally!
    app.add_middleware(ToolOriginIsolationMiddleware)

    _register_exception_handlers(app)

    for router in ALL_ROUTERS:
        app.include_router(router)

    _register_spa_routes(app, cfg.static_dir)
    return app
