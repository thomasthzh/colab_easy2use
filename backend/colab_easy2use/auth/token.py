from __future__ import annotations

import hashlib
import hmac
from typing import Mapping

from fastapi import Request, Response, WebSocket
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from .base import Principal

SESSION_COOKIE_NAME = "colab_easy2use_session"
SESSION_MAX_AGE_SECONDS = 7 * 24 * 3600
_PROXY_PREFIXES = ("/marimo", "/llama", "/comfy", "/webui", "/files", "/tb")


class TokenAuthBackend:
    """Constant-time bearer token + signed HttpOnly session cookie auth backend."""

    mode: str = "token"
    public_paths: tuple[str, ...] = (
        "/api/v1/auth/login",
        "/api/v1/auth/logout",
        "/auth/login",
    )
    can_logout: bool = True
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
        # Derive signing key and token fingerprint from the configured token so
        # rotating COLAB_AUTH_TOKEN automatically invalidates existing cookies.
        signing_key = hashlib.sha256(b"colab-easy2use-signing:" + self._token_bytes).hexdigest()
        self._fingerprint = hashlib.sha256(b"colab-easy2use-fp:" + self._token_bytes).hexdigest()[:24]
        self._serializer = URLSafeTimedSerializer(signing_key, salt="colab-easy2use-session-v1")

    def verify_token(self, candidate: str | None) -> bool:
        if not candidate:
            return False
        return hmac.compare_digest(candidate.encode("utf-8"), self._token_bytes)

    def create_session_cookie_value(self, principal_id: str = "token-user") -> str:
        return self._serializer.dumps({"sub": principal_id, "fp": self._fingerprint})

    def verify_session_cookie(self, cookie_value: str | None) -> Principal | None:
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
        sub = str(payload.get("sub") or "token-user")
        return Principal(id=sub, roles=frozenset({"admin"}), metadata={"via": "cookie"})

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

    def clear_session_cookie(self, response: Response) -> None:
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/", samesite="lax")

    async def logout(self, request: Request, response: Response) -> None:
        """Unified AuthBackend logout hook clearing the signed session cookie."""
        self.clear_session_cookie(response)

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
                        metadata={"via": "bearer"},
                    )
                return None

        cookie_val = cookies.get(SESSION_COOKIE_NAME)
        if cookie_val:
            return self.verify_session_cookie(cookie_val)
        return None

    async def authenticate_http(self, request: Request) -> Principal | None:
        return self._authenticate_headers_and_cookies(request.headers, request.cookies)

    async def authenticate_ws(self, websocket: WebSocket) -> Principal | None:
        return self._authenticate_headers_and_cookies(websocket.headers, websocket.cookies)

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
