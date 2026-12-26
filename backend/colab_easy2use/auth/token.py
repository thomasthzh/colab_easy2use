from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any, Mapping

from fastapi import FastAPI, Request, Response, WebSocket
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from .base import AUTH_PLUGIN_API_VERSION, LogoutResult, Principal, QuotaProfile
from .forward_auth import _extract_ip, _parse_trusted_proxies

SESSION_COOKIE_NAME = "colab_easy2use_session"
SESSION_MAX_AGE_SECONDS = 7 * 24 * 3600
REVOKED_JTI_TTL_SECONDS = 12 * 3600
_PROXY_PREFIXES = ("/marimo", "/llama", "/comfy", "/webui", "/files", "/tb")


def _cookie_secure_for_request(request: Request | None, trusted_proxies: tuple[str, ...] = ("127.0.0.1/32", "::1/128")) -> bool:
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
    if request is None:
        return False
    if request.url.scheme == "https":
        return True
    peer_host = request.client.host if request.client else None
    addr = _extract_ip(peer_host)
    if addr is not None:
        try:
            networks = _parse_trusted_proxies(trusted_proxies)
            if any(addr.version == net.version and addr in net for net in networks):
                fwd = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
                if fwd == "https":
                    return True
        except ValueError:
            pass
    return False


class TokenAuthBackend:
    """Constant-time bearer token + signed HttpOnly session cookie backend with persisted JTI & recovery_epoch checks."""

    mode: str = "token"
    plugin_api_version: str = AUTH_PLUGIN_API_VERSION
    public_paths: tuple[str, ...] = (
        "/api/v1/auth/login",
        "/api/v1/auth/logout",
        "/auth/login",
    )
    csrf_exempt_paths: tuple[str, ...] = ()
    can_logout: bool = True
    default_deny_cookies: bool = False
    allowed_proxy_cookies: tuple[str, ...] = ()
    login_url: str | None = "/auth/login"
    sensitive_headers: tuple[str, ...] = ("authorization",)
    sensitive_cookies: tuple[str, ...] = (SESSION_COOKIE_NAME,)

    def __init__(self, token: str, *, max_age_seconds: int = SESSION_MAX_AGE_SECONDS) -> None:
        cleaned = (token or "").strip()
        if not cleaned:
            raise ValueError("COLAB_AUTH_TOKEN must be set and non-empty when COLAB_AUTH_MODE=token")
        self._token = cleaned
        self._token_bytes = cleaned.encode("utf-8")
        self._max_age_seconds = max_age_seconds
        signing_key = hashlib.sha256(b"colab-easy2use-signing:" + self._token_bytes).hexdigest()
        self._fingerprint = hashlib.sha256(b"colab-easy2use-fp:" + self._token_bytes).hexdigest()[:24]
        self._serializer = URLSafeTimedSerializer(signing_key, salt="colab-easy2use-session-v1")
        self._revoked_jtis: dict[str, float] = {}
        self._app_state: Any | None = None
        self._recovery_epoch: str = "initial"
        self._last_sync_marker: tuple[int, int] = (-1, -1)

    def _scope_prefix(self) -> str:
        cfg = getattr(self._app_state, "config", None)
        scope = str(getattr(cfg, "provider_scope", "mock") or "mock")
        return f"{scope}::"

    async def _sync_from_db(self, *, force: bool = False) -> None:
        db = getattr(self._app_state, "db", None)
        if db is None or not getattr(db, "is_connected", False):
            return
        marker = (id(getattr(db, "_read_conn", None)), int(getattr(db, "write_version", 0)))
        if not force and marker == self._last_sync_marker:
            return
        prefix = self._scope_prefix()
        try:
            row_re = await db.fetchone(
                "SELECT value_json FROM settings WHERE key = ?",
                (f"{prefix}_recovery_epoch",),
            )
            if row_re is not None and row_re.get("value_json"):
                parsed_re = json.loads(row_re["value_json"])
                if isinstance(parsed_re, dict) and parsed_re.get("recovery_epoch"):
                    self._recovery_epoch = str(parsed_re["recovery_epoch"])
                elif isinstance(parsed_re, str) and parsed_re.strip():
                    self._recovery_epoch = parsed_re.strip()

            row_jti = await db.fetchone(
                "SELECT value_json FROM settings WHERE key = ?",
                (f"{prefix}_revoked_jtis",),
            )
            if row_jti is not None and row_jti.get("value_json"):
                parsed_jtis = json.loads(row_jti["value_json"])
                if isinstance(parsed_jtis, dict):
                    for k, v in parsed_jtis.items():
                        with contextlib.suppress(TypeError, ValueError):
                            ts = float(v)
                            if k not in self._revoked_jtis or ts > self._revoked_jtis[k]:
                                self._revoked_jtis[str(k)] = ts
                    self._prune_revoked_jtis()
            self._last_sync_marker = marker
        except Exception:
            pass

    async def _persist_revoked_jtis(self) -> None:
        self._prune_revoked_jtis()
        db = getattr(self._app_state, "db", None)
        if db is None or not getattr(db, "is_connected", False):
            raise RuntimeError("Revocation persistence database unavailable")
        key = f"{self._scope_prefix()}_revoked_jtis"
        payload = json.dumps(self._revoked_jtis, separators=(",", ":"))
        ts_ms = int(time.time() * 1000)
        async with db.transaction(immediate=True) as conn:
            await conn.execute(
                """
                INSERT INTO settings (key, value_json, revision, updated_at)
                VALUES (?, ?, 1, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    revision = settings.revision + 1,
                    updated_at = excluded.updated_at
                """,
                (key, payload, ts_ms),
            )

    async def refresh_recovery_epoch(self) -> str:
        await self._sync_from_db(force=True)
        return self._recovery_epoch

    def _prune_revoked_jtis(self) -> None:
        cutoff = time.time() - max(REVOKED_JTI_TTL_SECONDS, self._max_age_seconds)
        expired = [jti for jti, ts in self._revoked_jtis.items() if ts < cutoff]
        for jti in expired:
            self._revoked_jtis.pop(jti, None)

    def revoke_jti(self, jti: str | None) -> None:
        if not jti:
            return
        self._prune_revoked_jtis()
        self._revoked_jtis[str(jti)] = time.time()

    def is_jti_revoked(self, jti: str | None) -> bool:
        if not jti:
            return False
        self._prune_revoked_jtis()
        return str(jti) in self._revoked_jtis

    def verify_token(self, candidate: str | None) -> bool:
        if not candidate:
            return False
        return hmac.compare_digest(candidate.encode("utf-8"), self._token_bytes)

    def create_session_cookie_value(
        self,
        principal_id: str = "token-user",
        *,
        jti: str | None = None,
        recovery_epoch: str | None = None,
    ) -> str:
        session_jti = jti or secrets.token_hex(12)
        re_val = recovery_epoch if recovery_epoch is not None else self._recovery_epoch
        return self._serializer.dumps(
            {"sub": principal_id, "fp": self._fingerprint, "jti": session_jti, "re": re_val}
        )

    def _decode_cookie_payload(self, cookie_value: str | None) -> dict[str, Any] | None:
        if not cookie_value:
            return None
        try:
            payload = self._serializer.loads(cookie_value, max_age=self._max_age_seconds)
        except (BadSignature, SignatureExpired):
            return None
        if not isinstance(payload, dict):
            return None
        fp = str(payload.get("fp", ""))
        if not hmac.compare_digest(fp.encode("utf-8"), self._fingerprint.encode("utf-8")):
            return None
        return payload

    def verify_session_cookie(
        self,
        cookie_value: str | None,
        *,
        expected_recovery_epoch: str | None = None,
    ) -> Principal | None:
        payload = self._decode_cookie_payload(cookie_value)
        if payload is None:
            return None
        jti = str(payload.get("jti") or "") or None
        if jti is not None and self.is_jti_revoked(jti):
            return None
        expected_re = expected_recovery_epoch if expected_recovery_epoch is not None else self._recovery_epoch
        token_re = payload.get("re")
        if expected_re:
            if not isinstance(token_re, str) or not hmac.compare_digest(
                token_re.encode("utf-8"), expected_re.encode("utf-8")
            ):
                return None
        sub = str(payload.get("sub") or "token-user")
        return Principal(
            id=sub,
            roles=frozenset({"admin"}),
            auth_mode="token",
            session_jti=jti,
            metadata={"via": "cookie", "re": token_re},
        )

    def set_session_cookie(self, response: Response, *, secure: bool = False) -> None:
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=self.create_session_cookie_value(),
            max_age=self._max_age_seconds,
            httponly=True,
            samesite="lax",
            secure=secure,
            path="/",
        )

    def clear_session_cookie(self, response: Response, *, secure: bool = False) -> None:
        response.delete_cookie(
            key=SESSION_COOKIE_NAME,
            path="/",
            samesite="lax",
            httponly=True,
            secure=secure,
        )

    async def logout(self, request: Request, response: Response) -> LogoutResult:
        """Unified server-side logout: persist revoked cookie JTI so replaying old cookie returns 401 across restarts."""
        cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
        payload = self._decode_cookie_payload(cookie_val)
        revoked_jti: str | None = None
        if payload is not None:
            jti = str(payload.get("jti") or "") or None
            if jti:
                self.revoke_jti(jti)
                try:
                    await self._persist_revoked_jtis()
                except Exception:
                    return LogoutResult(
                        ok=False,
                        session_revoked=False,
                        revoked_jti=None,
                        redirect_url=self.login_url,
                        federated_supported=False,
                    )
                revoked_jti = jti
        cfg = getattr(self._app_state, "config", None)
        trusted = getattr(cfg, "trusted_proxies", ("127.0.0.1/32", "::1/128"))
        secure = _cookie_secure_for_request(request, trusted)
        self.clear_session_cookie(response, secure=secure)
        return LogoutResult(
            ok=True,
            session_revoked=True,
            revoked_jti=revoked_jti,
            redirect_url=self.login_url,
            federated_supported=False,
        )

    def _authenticate_headers_and_cookies(
        self,
        headers: Mapping[str, str],
        cookies: Mapping[str, str],
    ) -> Principal | None:
        auth_header = headers.get("authorization") or headers.get("Authorization") or ""
        if auth_header:
            parts = auth_header.split(" ", 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                if self.verify_token(parts[1].strip()):
                    return Principal(
                        id="token-user",
                        roles=frozenset({"admin"}),
                        auth_mode="token",
                        metadata={"via": "bearer"},
                    )
                return None

        cookie_val = cookies.get(SESSION_COOKIE_NAME)
        if cookie_val:
            return self.verify_session_cookie(cookie_val)
        return None

    async def authenticate_http(self, request: Request) -> Principal | None:
        await self._sync_from_db()
        return self._authenticate_headers_and_cookies(request.headers, request.cookies)

    async def authenticate_ws(self, websocket: WebSocket) -> Principal | None:
        await self._sync_from_db()
        return self._authenticate_headers_and_cookies(websocket.headers, websocket.cookies)

    async def is_principal_active(
        self, principal: Principal, request: Request | None = None
    ) -> bool:
        await self._sync_from_db()
        if principal.session_jti and self.is_jti_revoked(principal.session_jti):
            return False
        if principal.metadata.get("via") == "cookie" and self._recovery_epoch:
            token_re = principal.metadata.get("re")
            if not isinstance(token_re, str) or not hmac.compare_digest(
                token_re.encode("utf-8"), self._recovery_epoch.encode("utf-8")
            ):
                return False
        return True

    def mount_routes(self, app: FastAPI) -> None:
        return None

    def resolve_login_url(self, request: Request) -> str | None:
        return self.login_url

    def resolve_admin_url(self, principal: Principal) -> str | None:
        return None

    def resolve_account_url(self, principal: Principal) -> str | None:
        return None

    async def get_quota_profile(self, principal_id: str) -> QuotaProfile | None:
        return None

    async def get_admin_badge_count(self, principal: Principal) -> int:
        return 0

    async def list_extra_presets(self, principal: Principal) -> list[dict[str, Any]]:
        return []

    async def health_check(self) -> dict[str, Any]:
        return {
            "ok": True,
            "mode": self.mode,
            "revoked_jtis": len(self._revoked_jtis),
            "recovery_epoch": self._recovery_epoch,
        }

    async def startup(self, app_state: Any) -> None:
        self._app_state = app_state
        await self._sync_from_db(force=True)

    async def shutdown(self) -> None:
        return None

    def unauthenticated_redirect(self, request: Request) -> str | None:
        """Redirect interactive HTML browser navigation on SPA paths to /auth/login."""
        path = request.url.path
        if path.startswith("/api/") or any(
            path == prefix or path.startswith(prefix + "/") for prefix in _PROXY_PREFIXES
        ):
            return None
        accept = (request.headers.get("accept") or "").lower()
        if request.method == "GET" and "text/html" in accept:
            return "/auth/login"
        return None
