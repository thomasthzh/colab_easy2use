"""Frozen v2 authentication, principal, quota profile, and policy projection contracts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlparse

from fastapi import FastAPI, Request, Response, WebSocket

MICRO_CU_SCALE: int = 1_000_000  # 1.000000 CU == 1_000_000 microCU
AUTH_PLUGIN_API_VERSION: str = "2.0"

AuthMode = Literal["none", "token", "forward_auth", "plugin"]
PolicySource = Literal["core", "plugin"]
PolicyProjectionOutcome = Literal[
    "apply",
    "idempotent_noop",
    "reject_stale",
    "reject_implicit_unfreeze",
    "reject_hash_mismatch",
    "reject_epoch_regression",
]


def cu_to_micro_cu(value: float | int | Decimal) -> int:
    """Convert CU scalar to integer microCU with exact decimal rounding."""
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    return int((dec * MICRO_CU_SCALE).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def micro_cu_to_cu(value_uc: int) -> float:
    """Convert integer microCU back to floating-point CU for display DTOs."""
    return float(Decimal(int(value_uc)) / Decimal(MICRO_CU_SCALE))


def is_safe_relative_path(url: str | None) -> bool:
    """Validate that a redirect/admin/account URL is a single-origin relative path starting with '/'."""
    if not isinstance(url, str) or not url:
        return False
    if not url.startswith("/") or url.startswith("//"):
        return False
    if any(ch in url for ch in ("\\", "\r", "\n", "\x00")):
        return False
    parsed = urlparse(url)
    return parsed.scheme == "" and parsed.netloc == ""


class AuthForbiddenError(Exception):
    """Raised by an AuthBackend when identity is verified but access is forbidden (403 / WS 4403)."""

    def __init__(self, message: str = "Access forbidden", code: str = "forbidden") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


@dataclass(frozen=True)
class QuotaProfile:
    """Pure compute-entitlement policy (ZERO mutable balance/usage fields)."""

    compute_enabled: bool = False  # Default 0-CU Learner
    plan_name: str = "learner"
    daily_cu_cap_uc: int | None = 0  # None = unlimited (local/admin)
    period_cu_cap_uc: int | None = 0
    session_cu_cap_uc: int | None = 0
    allowed_accelerators: tuple[str, ...] = ()  # Empty tuple = compute blocked
    max_concurrent_sessions: int = 1
    max_idle_minutes: int | None = None
    max_runtime_minutes: int | None = None
    expires_at_ms: int | None = None  # UTC epoch ms; None = no expiry
    access_epoch: int = 1  # Monotonic compute-revocation counter
    source_revision: int = 1  # Strictly monotonic projection version
    policy_payload_hash: str = ""  # Canonical SHA-256 of policy payload

    def normalized_accelerators(self) -> tuple[str, ...]:
        return tuple(sorted({str(acc).strip().upper() for acc in self.allowed_accelerators if str(acc).strip()}))

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "compute_enabled": bool(self.compute_enabled),
            "plan_name": str(self.plan_name),
            "daily_cu_cap_uc": int(self.daily_cu_cap_uc) if self.daily_cu_cap_uc is not None else None,
            "period_cu_cap_uc": int(self.period_cu_cap_uc) if self.period_cu_cap_uc is not None else None,
            "session_cu_cap_uc": int(self.session_cu_cap_uc) if self.session_cu_cap_uc is not None else None,
            "allowed_accelerators": list(self.normalized_accelerators()),
            "max_concurrent_sessions": int(self.max_concurrent_sessions),
            "max_idle_minutes": int(self.max_idle_minutes) if self.max_idle_minutes is not None else None,
            "max_runtime_minutes": int(self.max_runtime_minutes) if self.max_runtime_minutes is not None else None,
            "expires_at_ms": int(self.expires_at_ms) if self.expires_at_ms is not None else None,
            "access_epoch": int(self.access_epoch),
            "source_revision": int(self.source_revision),
        }

    def computed_hash(self) -> str:
        return canonical_policy_payload_hash(self)

    def with_computed_hash(self) -> QuotaProfile:
        return replace(
            self,
            allowed_accelerators=self.normalized_accelerators(),
            policy_payload_hash=canonical_policy_payload_hash(self),
        )


MemberQuotaPolicy = QuotaProfile


def canonical_policy_payload_hash(profile: QuotaProfile) -> str:
    """Compute canonical SHA-256 hex digest for a QuotaProfile policy payload."""
    encoded = json.dumps(
        profile.canonical_payload(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ComputePolicyProjection:
    """Projected core user_quotas record carrying monotonic triplet and OCC revision."""

    owner: str
    profile: QuotaProfile
    revision: int = 1
    policy_source: PolicySource = "core"
    updated_by: str = "system"
    updated_at_ms: int = 0
    unfreeze: bool = False

    @property
    def monotonic_triplet(self) -> tuple[int, int, str]:
        payload_hash = self.profile.policy_payload_hash or canonical_policy_payload_hash(self.profile)
        return (self.profile.source_revision, self.profile.access_epoch, payload_hash)


@dataclass(frozen=True)
class PolicyProjectionDecision:
    """Result of evaluating a (source_revision, access_epoch, policy_payload_hash) projection gate."""

    outcome: PolicyProjectionOutcome
    accepted: bool
    http_status: int
    error_code: str | None = None
    reason: str = ""


def evaluate_policy_projection_transition(
    existing: QuotaProfile | None,
    incoming: QuotaProfile,
    *,
    unfreeze: bool = False,
) -> PolicyProjectionDecision:
    """Enforce the replay-proof monotonic triplet contract for compute_policy_projection.

    Rules:
    - If no existing projection exists, apply incoming policy.
    - If incoming.source_revision < existing.source_revision -> reject 409 stale_policy_projection.
    - If incoming.source_revision == existing.source_revision:
        allow 200 idempotent_noop ONLY when policy_payload_hash, access_epoch, and
        compute_enabled match identically; otherwise reject 409 stale_policy_projection.
    - If existing.compute_enabled is False and incoming.compute_enabled is True:
        require explicit unfreeze=True AND incoming.source_revision > existing.source_revision
        AND incoming.access_epoch > existing.access_epoch; ordinary grants must never implicitly unfreeze.
    - Normal updates require incoming.source_revision > existing.source_revision and
      incoming.access_epoch >= existing.access_epoch.
    """
    incoming_hash = incoming.policy_payload_hash or canonical_policy_payload_hash(incoming)
    if existing is None:
        return PolicyProjectionDecision(
            outcome="apply",
            accepted=True,
            http_status=200,
            reason="initial_projection",
        )

    existing_hash = existing.policy_payload_hash or canonical_policy_payload_hash(existing)

    if incoming.source_revision < existing.source_revision:
        return PolicyProjectionDecision(
            outcome="reject_stale",
            accepted=False,
            http_status=409,
            error_code="stale_policy_projection",
            reason=(
                f"Incoming source_revision {incoming.source_revision} is older than "
                f"existing source_revision {existing.source_revision}"
            ),
        )

    if incoming.source_revision == existing.source_revision:
        if (
            incoming_hash == existing_hash
            and incoming.access_epoch == existing.access_epoch
            and incoming.compute_enabled == existing.compute_enabled
        ):
            return PolicyProjectionDecision(
                outcome="idempotent_noop",
                accepted=True,
                http_status=200,
                reason="idempotent_exact_replay",
            )
        return PolicyProjectionDecision(
            outcome="reject_hash_mismatch",
            accepted=False,
            http_status=409,
            error_code="stale_policy_projection",
            reason="Same source_revision with divergent policy_payload_hash or access_epoch",
        )

    if not existing.compute_enabled and incoming.compute_enabled:
        if not unfreeze or incoming.access_epoch <= existing.access_epoch:
            return PolicyProjectionDecision(
                outcome="reject_implicit_unfreeze",
                accepted=False,
                http_status=409,
                error_code="stale_policy_projection",
                reason=(
                    "Re-enabling compute on a frozen policy requires explicit unfreeze=True "
                    "and strictly higher access_epoch"
                ),
            )
        return PolicyProjectionDecision(
            outcome="apply",
            accepted=True,
            http_status=200,
            reason="explicit_unfreeze",
        )

    if incoming.access_epoch < existing.access_epoch:
        return PolicyProjectionDecision(
            outcome="reject_epoch_regression",
            accepted=False,
            http_status=409,
            error_code="stale_policy_projection",
            reason=(
                f"Incoming access_epoch {incoming.access_epoch} regresses below "
                f"existing access_epoch {existing.access_epoch}"
            ),
        )

    return PolicyProjectionDecision(
        outcome="apply",
        accepted=True,
        http_status=200,
        reason="monotonic_advance",
    )


def build_frozen_quota_profile(
    existing: QuotaProfile | None,
    *,
    plan_name: str = "learner",
) -> QuotaProfile:
    """Produce a frozen QuotaProfile advancing both access_epoch and source_revision."""
    if existing is None:
        frozen = QuotaProfile(
            compute_enabled=False,
            plan_name=plan_name,
            daily_cu_cap_uc=0,
            period_cu_cap_uc=0,
            session_cu_cap_uc=0,
            allowed_accelerators=(),
            max_concurrent_sessions=0,
            access_epoch=2,
            source_revision=2,
        )
    else:
        frozen = replace(
            existing,
            compute_enabled=False,
            access_epoch=existing.access_epoch + 1,
            source_revision=existing.source_revision + 1,
            policy_payload_hash="",
        )
    return frozen.with_computed_hash()


@dataclass(frozen=True)
class Principal:
    """Authenticated identity attached to HTTP requests and WebSocket connections.

    Defaults to least-privilege `user` role; administrative privileges must be
    explicitly granted by the active AuthBackend.
    """

    id: str
    roles: frozenset[str] = frozenset({"user"})
    auth_mode: AuthMode = "none"
    display_name: str | None = None
    email: str | None = None  # Server-side only; NEVER serialized to SPA DTO
    session_jti: str | None = None  # Current cookie/session JTI for targeted WS/SSE close
    quota_profile: QuotaProfile | None = None
    metadata: dict[str, Any] = field(default_factory=dict)  # NEVER auto-serialized to clients

    def is_admin(self) -> bool:
        return "admin" in self.roles or "owner" in self.roles

    def to_dict(
        self,
        mode: str | None = None,
        can_logout: bool = False,
        login_url: str | None = None,
        *,
        admin_url: str | None = None,
        account_url: str | None = None,
        pending_admin_count: int | None = None,
        capabilities: dict[str, bool] | None = None,
        quota: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Minimal-PII client serialization (NEVER exposes email, session_jti, or metadata)."""
        safe_login_url = login_url if is_safe_relative_path(login_url) else None
        payload: dict[str, Any] = {
            "id": self.id,
            "roles": sorted(self.roles),
            "mode": mode if mode is not None else self.auth_mode,
            "can_logout": bool(can_logout),
            "login_url": safe_login_url,
        }
        if self.display_name is not None:
            payload["display_name"] = self.display_name
        if admin_url is not None and self.is_admin() and is_safe_relative_path(admin_url):
            payload["admin_url"] = admin_url
        if account_url is not None and is_safe_relative_path(account_url):
            payload["account_url"] = account_url
        if pending_admin_count is not None and self.is_admin():
            payload["pending_admin_count"] = int(pending_admin_count)
        if capabilities is not None:
            payload["capabilities"] = dict(capabilities)
        if quota is not None:
            payload["quota"] = dict(quota)
        return payload


@dataclass(frozen=True)
class LogoutResult:
    """Structured server-side logout outcome returned by unified logout handlers."""

    ok: bool
    session_revoked: bool
    revoked_jti: str | None = None
    redirect_url: str | None = None  # Must pass is_safe_relative_path() (single leading '/')
    federated_supported: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "session_revoked": bool(self.session_revoked),
            "revoked_jti": self.revoked_jti,
            "redirect_url": self.redirect_url if is_safe_relative_path(self.redirect_url) else None,
            "federated_supported": bool(self.federated_supported),
        }


@runtime_checkable
class AuthBackend(Protocol):
    """Frozen v2 pluggable authentication backend contract.

    Preserves separate `authenticate_http` and `authenticate_ws` signatures while
    requiring external plugins to declare `plugin_api_version = "2.0"`.
    """

    mode: AuthMode
    plugin_api_version: str  # External plugins MUST declare "2.0" (fail-closed)
    public_paths: tuple[str, ...]
    can_logout: bool
    default_deny_cookies: bool  # True for plugin auth behind same-origin proxy
    allowed_proxy_cookies: tuple[str, ...]
    sensitive_headers: tuple[str, ...]
    sensitive_cookies: tuple[str, ...]
    login_url: str | None  # Backward-compatible attribute fallback

    async def authenticate_http(self, request: Request) -> Principal | None:
        """Authenticate an HTTP request. Return Principal, None (401), or raise AuthForbiddenError (403)."""
        ...

    async def authenticate_ws(self, websocket: WebSocket) -> Principal | None:
        """Authenticate a WebSocket handshake BEFORE accept(). Return Principal, None (4401), or raise AuthForbiddenError (4403)."""
        ...

    async def is_principal_active(self, principal: Principal, request: Request | None = None) -> bool:
        """Check whether an authenticated principal remains active and unrevoked."""
        ...

    async def logout(self, request: Request, response: Response) -> LogoutResult:
        """Revoke the current session server-side, clear cookies, and return structured LogoutResult."""
        ...

    def mount_routes(self, app: FastAPI) -> None:
        """Mount optional backend-specific authentication/management routes on the FastAPI app."""
        ...

    def resolve_login_url(self, request: Request) -> str | None:
        """Resolve a safe relative login URL (falls back to self.login_url)."""
        ...

    def resolve_admin_url(self, principal: Principal) -> str | None:
        """Resolve a safe relative admin URL (MUST return None unless principal.is_admin())."""
        ...

    def resolve_account_url(self, principal: Principal) -> str | None:
        """Resolve a safe relative account URL for the authenticated principal."""
        ...

    async def get_quota_profile(self, principal_id: str) -> QuotaProfile | None:
        """Fetch latest QuotaProfile for a principal (used during policy synchronization)."""
        ...

    async def get_admin_badge_count(self, principal: Principal) -> int:
        """Return count of pending admin actions (0 for non-admins)."""
        ...

    async def list_extra_presets(self, principal: Principal) -> list[dict[str, Any]]:
        """Return optional extra presets available to the principal."""
        ...

    async def health_check(self) -> dict[str, Any]:
        """Return sanitized backend health diagnostics."""
        ...

    async def startup(self, app_state: Any) -> None:
        """Initialize backend resources after AppState construction."""
        ...

    async def shutdown(self) -> None:
        """Cleanly close executors/HTTP clients within 5 seconds."""
        ...
