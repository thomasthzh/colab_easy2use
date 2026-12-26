# External Auth Plugin Guide (`COLAB_AUTH_MODE=plugin`)

`colab_easy2use` ships with built-in `none`, `token`, and `forward_auth` modes, plus a strict **`plugin`** extension point so you can integrate private or organization-specific authentication (OIDC, Passkeys, internal SSO, hardware tokens, custom login pages, etc.) **completely outside** the open-source repository.

---

## 1. How Plugin Loading Works

Set these environment variables before starting `colab-easy2use`:

```bash
export COLAB_AUTH_MODE=plugin
export COLAB_AUTH_PLUGIN="/etc/colab-easy2use/custom_auth.py:register_auth"
export MY_PLUGIN_COOKIE_SECRET="<strong-random-32-byte-secret>"
export MY_PLUGIN_USERS_JSON='{"alice@example.com":"scrypt$<hex-salt>$<hex-dk>"}'
export MY_PLUGIN_ADMIN_USERS="alice@example.com"
```

`COLAB_AUTH_PLUGIN` supports **two** specification formats (split on the rightmost `:`, so Windows paths such as `C:\secure\my_auth_plugin.py:register_auth` work cleanly):

1. **Importable Python module path:** `my_private_pkg.auth:register_auth`
2. **Absolute or relative `.py` file path:** `/etc/colab-easy2use/my_auth_plugin.py:register_auth`

At startup, `colab_easy2use.auth.plugin.load_auth_plugin()` performs the following steps:

1. Imports the module (via `importlib.import_module` or `importlib.util.spec_from_file_location`).
2. Resolves the named factory callable (`register_auth`) and invokes `backend = register_auth(app, state)`.
3. Validates that the returned object is non-`None` and implements **both** async methods:
   - `async def authenticate_http(self, request: Request) -> Principal | None`
   - `async def authenticate_ws(self, websocket: WebSocket) -> Principal | None`
4. Populates safe defaults for optional attributes if omitted (`mode = "plugin"`, `public_paths = ()`, `can_logout = False`).

> **Fail-Closed Startup Guarantee:** If `COLAB_AUTH_PLUGIN` is missing, malformed, unreadable, raises during `register_auth(app, state)`, lacks `plugin_api_version == "2.0"` (in v2 plugins), or returns an object missing either async method, `colab_easy2use` **aborts startup immediately** with `RuntimeError` rather than falling back to `none`.

### v2.0 / v2.1 Plugin Extensions (`AUTH_PLUGIN_API_VERSION = "2.0"`)

v2 auth plugins may additionally implement:
- **`Principal` (PII-minimal)**: `id` (opaque stable principal ID), `display_name`, `roles`, `session_jti`, `access_epoch`, `quota_profile: QuotaProfile | None` (`microCU` integer caps). Never serialize `email` or raw `metadata` in public API responses.
- **`LogoutResult` (Strict Revocation)**: returned by `logout(request, response)` with `ok`, `session_revoked`, `revoked_jti`, safe relative `redirect_url` (single leading `/`), and `federated_supported`. If JTI revocation persistence fails, the endpoint MUST return HTTP `500` (neither backend nor SPA may default a missing `session_revoked` to `true`). Single-device logout revokes ONLY the current `jti` without terminating active GPUs.
- **`is_principal_active(principal)`**: checked on sensitive paths to reject revoked sessions/epochs immediately.
- **`resolve_admin_url(principal)` / `get_admin_badge_count(principal)`**: exposed as `admin_url` strictly when `principal.is_admin()` and path passes `is_safe_relative_path()`.
- **Offline `BackupParticipant` Discovery**: optional offline backup-participant factory discovered by `ops backup --level L2`, `verify-backup`, and `restore` without starting mail, scheduler, or login background services. Coordinates with the persistent restore transaction log (`PREPARED -> ... -> COMMITTED`).
- **Cookie-First Theme/Lang Parity**: standalone plugin portals MUST follow `Cookie (colab_theme / colab_lang) > localStorage > light / zh` and never emit `Set-Cookie` overrides from proxied tools.

---

## 2. `AuthBackend` Contract

Defined in `backend/colab_easy2use/auth/base.py` and enforced by `backend/colab_easy2use/auth/middleware.py`:

```python
from dataclasses import dataclass, field
from typing import Any, Protocol
from fastapi import Request, WebSocket

class AuthForbiddenError(Exception):
    """Raise when identity is verified but access is denied (HTTP 403 / WS 4403)."""
    def __init__(self, message: str = "Access forbidden") -> None: ...

@dataclass(frozen=True)
class Principal:
    id: str
    roles: frozenset[str] = frozenset({"user"})
    auth_mode: AuthMode = "none"
    display_name: str | None = None
    email: str | None = None  # Server-side only; NEVER serialized to SPA DTO
    session_jti: str | None = None
    quota_profile: QuotaProfile | None = None  # Carries monotonic access_epoch & integer uCU caps
    metadata: dict[str, Any] = field(default_factory=dict)  # NEVER auto-serialized to clients

@dataclass(frozen=True)
class LogoutResult:
    ok: bool
    session_revoked: bool
    revoked_jti: str | None = None
    redirect_url: str | None = None
    federated_supported: bool = False

class AuthBackend(Protocol):
    plugin_api_version: str  # MUST be "2.0" for v2 external plugins
    mode: str
    public_paths: tuple[str, ...]
    can_logout: bool

    async def authenticate_http(self, request: Request) -> Principal | None: ...
    async def authenticate_ws(self, websocket: WebSocket) -> Principal | None: ...

    # Optional hooks & metadata supported by middleware, logout endpoint, SPA, and reverse proxy:
    # def unauthenticated_redirect(self, request: Request) -> str | None: ...
    # def logout(self, request: Request, response: Response) -> LogoutResult | None: ...
    # login_url: str | None
    # sensitive_cookies: tuple[str, ...]
    # sensitive_headers: tuple[str, ...]
    # csrf_exempt_paths: tuple[str, ...]
```

### Middleware Semantics

| Mechanism | Behavior |
| :--- | :--- |
| **Core public paths (`CORE_PUBLIC_PATHS`)** | `/api/v1/health/live`, `/health/live`, `/health/ready`, `/api/v1/auth/login`, `/api/v1/auth/logout`, `/auth/login`, `/assets/design-tokens.css`, `/assets/lab-primitives.css`, `/favicon.svg`, and `/favicon-32.png` are always accessible without auth. |
| **Optional-auth paths (`OPTIONAL_AUTH_PATHS`)** | `/health/protection` and `/api/v1/health/protection` parse the Principal when credentials are present without rejecting anonymous callers, then enforce `principal.is_admin() OR direct_loopback` (`403` for external non-admins). |
| **Plugin `public_paths`** | Must be a `tuple[str, ...]` of explicit absolute paths strictly for your login flow (e.g. `("/auth/custom/login", "/auth/custom/callback")`). Malformed entries, unrestricted wildcards, `/api/*`, and reverse-proxy prefixes (`/marimo`, `/llama`, `/comfy`, `/webui`, `/files`, `/tb`) are rejected at startup. |
| **Strict `Principal` enforcement** | `authenticate_http` and `authenticate_ws` MUST return a `Principal` instance (or `None`, or raise `AuthForbiddenError`). Any non-`Principal` return value is rejected fail-closed (`401` / `4401`). |
| **Optional `unauthenticated_redirect(request)`** | If your backend defines `unauthenticated_redirect(self, request: Request) -> str | None` and returns a URL on an unauthenticated HTTP request, middleware responds with `302 Found`. **Always return `None` for `/api/*` and proxied tool paths** so API clients receive structured JSON `401` errors instead of HTML redirects. |
| **Unified `logout(request, response)` hook** | When the SPA invokes `POST /api/v1/auth/logout`, the backend delegates to `auth_backend.logout(request, response)` (if defined) so plugin session cookies are cleared cleanly without custom frontend wiring. |
| **Proxy credential & origin isolation** | Declare `sensitive_cookies` and `sensitive_headers` on your backend (e.g. `sensitive_cookies = ("colab_custom_auth",)`) so the reverse proxy strips your auth material and blocks upstream `Set-Cookie` overwrites. In multi-user deployments, set `COLAB_TOOL_PROXY_ORIGIN` AND configure your external reverse proxy so the tool host routes ONLY tool proxy paths (`/marimo`, `/llama`, `/comfy`, `/webui`, `/files`, `/tb`) and blocks `/api/*` at the edge, while the primary gateway host serves `/api/*` and the SPA. |
| **WebSocket `authenticate_ws`** | Called **before** `websocket.accept()`. Returning `None` emits ASGI close **`4401`** (`Unauthenticated`); raising `AuthForbiddenError` emits **`4403`** (`Forbidden`). *(Note: per ASGI/RFC 6455, Uvicorn translates pre-accept close into an HTTP `403` handshake rejection on the wire.)* |
| **`can_logout`** | Exposed by `GET /api/v1/auth/me` so the UI knows whether to show a Logout action. |

---

## 3. Copy-Paste External Plugin Template

Save this file **outside** the `colab_easy2use` Git repository (for example `/etc/colab-easy2use/custom_auth.py`):

```python
"""Example external authentication plugin for colab_easy2use.

Keep this file and its secrets outside the open-source repository.
Enable with:
    COLAB_AUTH_MODE=plugin
    COLAB_AUTH_PLUGIN=/etc/colab-easy2use/custom_auth.py:register_auth
    MY_PLUGIN_COOKIE_SECRET=<strong-random-32-byte-secret>
    # Format per user: "scrypt$<hex-salt>$<hex-derived-key>" (or use Argon2id in production)
    MY_PLUGIN_USERS_JSON='{"alice@example.com":"scrypt$<hex-salt>$<hex-dk>"}'
    MY_PLUGIN_ADMIN_USERS="alice@example.com"
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from typing import Any, Mapping

from fastapi import FastAPI, Form, Request, Response, WebSocket
from fastapi.responses import HTMLResponse, RedirectResponse
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from colab_easy2use.auth.base import AuthForbiddenError, LogoutResult, Principal

COOKIE_NAME = "colab_custom_auth"
COOKIE_MAX_AGE_S = 7 * 24 * 3600
PROXY_PREFIXES = ("/marimo", "/llama", "/comfy", "/webui", "/files", "/tb")


class ExternalCookieAuthBackend:
    plugin_api_version: str = "2.0"
    mode: str = "plugin"
    public_paths: tuple[str, ...] = (
        "/auth/custom/login",
        "/auth/custom/logout",
    )
    can_logout: bool = True
    login_url: str = "/auth/custom/login"
    sensitive_cookies: tuple[str, ...] = (COOKIE_NAME,)
    sensitive_headers: tuple[str, ...] = ()

    def __init__(
        self,
        secret: str,
        user_hashes: dict[str, str],
        admin_users: set[str],
        secure_cookie: bool,
    ) -> None:
        if len(secret) < 32:
            raise ValueError("MY_PLUGIN_COOKIE_SECRET must be at least 32 characters")
        if not user_hashes:
            raise ValueError("MY_PLUGIN_USERS_JSON must define at least one user -> salted scrypt hash")
        self._serializer = URLSafeTimedSerializer(secret, salt="colab-custom-auth-v1")
        self._user_hashes = user_hashes
        self._admin_users = admin_users
        self._secure_cookie = secure_cookie

    def verify_credentials(self, username: str, secret_input: str) -> str | None:
        """Bind identity to a per-user salted scrypt hash (use Argon2id for high-scale production)."""
        normalized = username.strip().lower()
        stored = self._user_hashes.get(normalized)
        if not stored:
            return None
        parts = stored.split("$")
        if len(parts) != 3 or parts[0] != "scrypt":
            return None
        try:
            salt = bytes.fromhex(parts[1])
            expected_dk = bytes.fromhex(parts[2])
        except ValueError:
            return None
        candidate_dk = hashlib.scrypt(
            secret_input.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=len(expected_dk)
        )
        if not hmac.compare_digest(candidate_dk, expected_dk):
            return None
        return normalized

    def issue_cookie(self, response: Response, user_id: str) -> None:
        token = self._serializer.dumps({"sub": user_id})
        response.set_cookie(
            key=COOKIE_NAME,
            value=token,
            max_age=COOKIE_MAX_AGE_S,
            httponly=True,
            samesite="lax",
            secure=self._secure_cookie,
            path="/",
        )

    def clear_cookie(self, response: Response) -> None:
        response.delete_cookie(key=COOKIE_NAME, path="/", samesite="lax")

    def logout(self, request: Request, response: Response) -> LogoutResult:
        """Invoked automatically by POST /api/v1/auth/logout from the SPA."""
        self.clear_cookie(response)
        return LogoutResult(
            ok=True,
            session_revoked=True,
            redirect_url="/auth/custom/login",
            federated_supported=False,
        )

    def _verify_cookie(self, cookies: Mapping[str, str]) -> Principal | None:
        raw = cookies.get(COOKIE_NAME)
        if not raw:
            return None
        try:
            payload = self._serializer.loads(raw, max_age=COOKIE_MAX_AGE_S)
        except (BadSignature, SignatureExpired):
            return None
        user_id = str(payload.get("sub") or "").strip().lower()
        if not user_id:
            return None
        if user_id not in self._user_hashes:
            raise AuthForbiddenError("Account is not authorized for this workspace")
        roles = frozenset({"admin"}) if user_id in self._admin_users else frozenset({"user"})
        return Principal(
            id=user_id,
            roles=roles,
            metadata={"via": "custom_plugin"},
        )

    async def authenticate_http(self, request: Request) -> Principal | None:
        return self._verify_cookie(request.cookies)

    async def authenticate_ws(self, websocket: WebSocket) -> Principal | None:
        # Runs strictly BEFORE websocket.accept() -> 4401 if None, 4403 if AuthForbiddenError
        return self._verify_cookie(websocket.cookies)

    def unauthenticated_redirect(self, request: Request) -> str | None:
        path = request.url.path
        if path.startswith("/api/") or any(
            path == p or path.startswith(p + "/") for p in PROXY_PREFIXES
        ):
            return None
        accept = (request.headers.get("accept") or "").lower()
        if request.method == "GET" and "text/html" in accept:
            return "/auth/custom/login"
        return None


def register_auth(app: FastAPI, state: Any) -> ExternalCookieAuthBackend:
    """Entry point invoked once during colab_easy2use app construction."""
    secret = os.environ.get("MY_PLUGIN_COOKIE_SECRET", "")
    users_raw = os.environ.get("MY_PLUGIN_USERS_JSON", "")
    if not users_raw:
        raise RuntimeError("MY_PLUGIN_USERS_JSON must be configured")
    parsed_users = json.loads(users_raw)
    if not isinstance(parsed_users, dict) or not parsed_users:
        raise RuntimeError("MY_PLUGIN_USERS_JSON must be a non-empty JSON object mapping user -> salted scrypt hash")
    user_hashes = {str(k).strip().lower(): str(v).strip() for k, v in parsed_users.items()}
    admin_raw = os.environ.get("MY_PLUGIN_ADMIN_USERS", "")
    admin_users = {u.strip().lower() for u in admin_raw.split(",") if u.strip()}
    secure_cookie = os.environ.get("MY_PLUGIN_SECURE_COOKIE", "1") == "1"

    backend = ExternalCookieAuthBackend(
        secret=secret,
        user_hashes=user_hashes,
        admin_users=admin_users,
        secure_cookie=secure_cookie,
    )

    @app.get("/auth/custom/login", response_class=HTMLResponse)
    async def custom_login_page() -> str:
        return (
            "<!doctype html><html><body>"
            "<h1>Workspace Sign-In</h1>"
            "<form method='post' action='/auth/custom/login'>"
            "<input name='username' placeholder='user@example.com' required />"
            "<input name='password' type='password' placeholder='Password' required />"
            "<button type='submit'>Sign In</button>"
            "</form></body></html>"
        )

    @app.post("/auth/custom/login")
    async def custom_login_submit(
        username: str = Form(...),
        password: str = Form(...),
    ) -> Response:
        verified_user = backend.verify_credentials(username, password)
        if verified_user is None:
            return HTMLResponse("Invalid credentials", status_code=401)
        resp = RedirectResponse(url="/", status_code=303)
        backend.issue_cookie(resp, verified_user)
        return resp

    @app.post("/auth/custom/logout")
    async def custom_logout() -> Response:
        resp = RedirectResponse(url="/auth/custom/login", status_code=303)
        backend.clear_cookie(resp)
        return resp

    return backend
```

---

## 4. Running with Docker Compose

Mount your external plugin read-only into the container so private auth code never enters the image or Git history:

```yaml
services:
  colab-easy2use:
    image: colab-easy2use:v2.1
    environment:
      COLAB_AUTH_MODE: "plugin"
      COLAB_AUTH_PLUGIN: "/plugins/custom_auth.py:register_auth"
      COLAB_SESSION_SECRET: "${COLAB_SESSION_SECRET}"
      COLAB_PUBLIC_ORIGIN: "https://colab.example.com"
      MY_PLUGIN_COOKIE_SECRET: "${MY_PLUGIN_COOKIE_SECRET}"
      MY_PLUGIN_USERS_JSON: "${MY_PLUGIN_USERS_JSON}"
    volumes:
      - colab_easy2use_data:/data
      - /etc/colab-easy2use/plugins:/plugins:ro
```

---

## 5. Verification Checklist for Plugin Authors

Before deploying a custom auth plugin to production, verify:

1. **Fail-Closed Protected Routes:** Unauthenticated `GET /api/v1/state` returns `401` with `{ "error": { "code": "unauthenticated", ... }, "request_id": "..." }` (not a `302` redirect).
2. **Pre-Accept WebSocket Protection:** Unauthenticated WebSocket connections to `/llama/...` or `/comfy/...` close with `4401` (or `4403` for forbidden users) before `accept()`.
3. **Minimal `public_paths`:** Never add `/api/*` or `/` to `public_paths`.
4. **Cookie Hardening:** Set `httponly=True`, `samesite="lax"` (or `"strict"`), and `secure=True` behind HTTPS.
5. **Constant-Time Secret Checks:** Always compare tokens/passcodes with `hmac.compare_digest`.
6. **Zero Repo Leakage:** Keep plugin source files and `.env` secrets outside the `colab_easy2use` repository.
7. **250 ms Coordinated L2 Backup Barrier:** External backup participants implementing `acquire_write_barrier(epoch, timeout_ms=250)` must enforce non-null `holder_epoch` ownership, deterministic cancellation cleanup, and zero routine shutdown `PRAGMA wal_checkpoint(TRUNCATE)`.
8. **HTTP `HEAD` Parity & Theme-Color SSR:** Standalone plugin login/admin routes should support both `GET` and `HEAD` (0-byte body on `HEAD`), consume shared `design-tokens.css`/`lab-primitives.css`, pre-fill `<meta name="theme-color" id="lab-theme-color">` from `colab_theme` Cookie (`#F5F5F3` light default / `#090A0B` dark), and support `COLAB_MAIL_DELIVERY_MODE=sink_only|disabled` for offline testing.
