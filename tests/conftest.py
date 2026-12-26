"""Shared pytest fixtures enforcing strict COLAB_MOCK_MODE=1, env isolation, and public Mock AuthPlugin.

NEVER allocates real Google Colab compute units during automated testing.
"""

from __future__ import annotations

import inspect
import os
import sys
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request, Response, WebSocket
from starlette.testclient import TestClient

_BACKEND_DIR = str(Path(__file__).resolve().parents[1] / "backend")
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from colab_easy2use.auth import base as auth_base
from colab_easy2use.auth.base import AuthForbiddenError, Principal
from colab_easy2use.config import Settings

DEFAULT_MOCK_BALANCE: float = 1000.00
MICRO_CU_SCALE: int = getattr(auth_base, "MICRO_CU_SCALE", 1_000_000)

_ISOLATED_ENV_KEYS: tuple[str, ...] = (
    "COLAB_AUTH_MODE",
    "COLAB_AUTH_TOKEN",
    "COLAB_AUTH_PLUGIN",
    "COLAB_SESSION_SECRET",
    "COLAB_FORWARD_AUTH_HEADER",
    "COLAB_TRUSTED_PROXIES",
    "COLAB_HOST",
    "COLAB_PORT",
    "COLAB_DATA_DIR",
    "COLAB_DB_PATH",
    "COLAB_CONFIG_DIR",
    "COLAB_HTTP_PROXY",
    "COLAB_HTTPS_PROXY",
    "COLAB_PROXY",
    "COLAB_DAILY_CU_CAP",
    "COLAB_SESSION_CU_CAP",
    "COLAB_IDLE_MINUTES",
    "COLAB_GPU_BUSY_PCT",
    "COLAB_MAX_RUNTIME_MINUTES",
    "COLAB_MAX_RETRIES",
    "COLAB_FALLBACK_CHAIN",
    "COLAB_TELEMETRY_INTERVAL",
    "COLAB_TELEMETRY_STALE_S",
    "COLAB_WATCHDOG_INTERVAL",
    "COLAB_SCHEDULER_INTERVAL",
    "COLAB_MAX_CONCURRENT_SESSIONS",
    "COLAB_EXPOSE_ACCOUNT_BALANCE_TO_USERS",
    "COLAB_DEPLOYMENT_ROLE",
    "COLAB_PUBLIC_ORIGIN",
    "COLAB_MEMBERS_DB_PATH",
    "COLAB_ALLOW_LEGACY_V1_COOKIE",
    "COLAB_CLI_BIN",
    "COLAB_KEYRING_BACKEND",
    "COLAB_STATIC_DIR",
    "COLAB_RECIPES_DIR",
    "COLAB_CORS_ORIGINS",
    "PYTHON_KEYRING_BACKEND",
)


_PRESERVED_COLAB_ENV_KEYS: frozenset[str] = frozenset(
    {"COLAB_RELEASE_HYGIENE", "COLAB_TRACKB_DIR"}
)


def _clear_colab_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every COLAB_* variable (except release-gate flags) so zero config leaks across tests."""
    for key in list(os.environ.keys()):
        if key.startswith("COLAB_") and key not in _PRESERVED_COLAB_ENV_KEYS:
            monkeypatch.delenv(key, raising=False)
    for key in _ISOLATED_ENV_KEYS:
        if key not in _PRESERVED_COLAB_ENV_KEYS:
            monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def enforce_mock_and_isolation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Hard safety rail: wipe COLAB_* env, force COLAB_MOCK_MODE=1, and isolate temp DB paths."""
    _clear_colab_env(monkeypatch)
    monkeypatch.setenv("COLAB_MOCK_MODE", "1")
    monkeypatch.setenv("COLAB_AUTH_MODE", "none")
    monkeypatch.setenv("COLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("COLAB_DB_PATH", str(tmp_path / "colab_test.db"))


@pytest.fixture
def mock_balance() -> float:
    """Canonical Track A mock CU balance (replaces historical balance literals per P0-07)."""
    return DEFAULT_MOCK_BALANCE


@pytest.fixture
def tmp_db_path(tmp_path: Path) -> Path:
    return tmp_path / "colab_test.db"


@pytest.fixture
def make_settings(tmp_path: Path) -> Callable[..., Settings]:
    def _factory(**overrides: Any) -> Settings:
        data_dir = Path(overrides.pop("data_dir", tmp_path / "data"))
        db_path = Path(overrides.pop("db_path", tmp_path / "colab_test.db"))
        defaults: dict[str, Any] = {
            "host": "127.0.0.1",
            "port": 18990,
            "data_dir": data_dir,
            "db_path": db_path,
            "mock_mode": True,
            "auth_mode": "none",
            "state_cache_ttl_s": 1.0,
            "telemetry_interval_s": 60.0,
            "telemetry_stale_s": 30.0,
            "watchdog_interval_s": 60.0,
            "scheduler_interval_s": 60.0,
            "max_retries": 3,
            "default_daily_cu_cap": 100.0,
            "default_session_cu_cap": 40.0,
            "default_idle_minutes": 45,
            "default_gpu_busy_pct": 5,
            "default_max_runtime_minutes": 720,
        }
        defaults.update(overrides)
        # Never allow tests to disable mock_mode accidentally.
        defaults["mock_mode"] = True
        return Settings(**defaults)

    return _factory


# ---------------------------------------------------------------------------
# Public Mock AuthPlugin (Track A v2.0 AuthBackend contract — zero Track B deps)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FallbackQuotaProfile:
    """Contract-compatible QuotaProfile fallback until v2 auth/base.py lands in Wave 0."""

    compute_enabled: bool = False
    plan_name: str = "learner"
    daily_cu_cap_uc: int | None = 0
    period_cu_cap_uc: int | None = 0
    session_cu_cap_uc: int | None = 0
    allowed_accelerators: tuple[str, ...] = ()
    max_concurrent_sessions: int = 1
    max_idle_minutes: int | None = None
    max_runtime_minutes: int | None = None
    expires_at_ms: int | None = None
    access_epoch: int = 1
    source_revision: int = 1
    policy_payload_hash: str = ""


@dataclass(frozen=True)
class _FallbackLogoutResult:
    """Contract-compatible LogoutResult fallback until v2 auth/base.py lands in Wave 0."""

    ok: bool
    session_revoked: bool
    revoked_jti: str | None = None
    redirect_url: str | None = None
    federated_supported: bool = False


def make_quota_profile(**kwargs: Any) -> Any:
    """Construct canonical auth_base.QuotaProfile if available, else fallback dataclass."""
    cls = getattr(auth_base, "QuotaProfile", _FallbackQuotaProfile)
    return cls(**kwargs)


def make_logout_result(**kwargs: Any) -> Any:
    """Construct canonical auth_base.LogoutResult if available, else fallback dataclass."""
    cls = getattr(auth_base, "LogoutResult", _FallbackLogoutResult)
    return cls(**kwargs)


def _build_principal(
    *,
    user_id: str,
    roles: frozenset[str],
    display_name: str | None,
    email: str | None,
    session_jti: str | None,
    quota_profile: Any,
    metadata: dict[str, Any],
) -> Principal:
    """Build Principal compatible with both v1 and v2 Principal signatures."""
    sig = inspect.signature(Principal)
    kwargs: dict[str, Any] = {
        "id": user_id,
        "roles": roles,
        "metadata": dict(metadata),
    }
    optional_fields = {
        "auth_mode": "plugin",
        "display_name": display_name,
        "email": email,
        "session_jti": session_jti,
        "quota_profile": quota_profile,
    }
    for key, val in optional_fields.items():
        if key in sig.parameters:
            kwargs[key] = val
    return Principal(**kwargs)


@dataclass
class MockUserRecord:
    user_id: str
    roles: frozenset[str] = field(default_factory=lambda: frozenset({"user"}))
    display_name: str = "Mock User"
    email: str = "member@example.test"
    status: str = "active"  # active | suspended | revoked | expired
    session_version: int = 1
    quota_profile: Any = field(default_factory=make_quota_profile)
    metadata: dict[str, Any] = field(default_factory=dict)


class PublicMockAuthPlugin:
    """Pure Track A public Mock AuthPlugin implementing the v2.0 AuthBackend protocol.

    Supports multi-user RBAC (admin / 0-CU learner / compute member), per-session JTI
    revocation on logout, session_version global kick, freeze/unfreeze, and WS auth.
    """

    mode: str = "plugin"
    plugin_api_version: str = "2.0"
    public_paths: tuple[str, ...] = ("/auth/mock-login", "/auth/mock-health")
    can_logout: bool = True
    default_deny_cookies: bool = True
    allowed_proxy_cookies: tuple[str, ...] = ()
    sensitive_headers: tuple[str, ...] = ("authorization", "x-mock-session", "x-mock-user")
    sensitive_cookies: tuple[str, ...] = ("mock_session",)
    login_url: str | None = "/auth/mock-login"

    def __init__(self) -> None:
        self.users: dict[str, MockUserRecord] = {}
        # token -> (user_id, jti, issued_session_version)
        self.sessions: dict[str, tuple[str, str, int]] = {}
        self.revoked_jtis: set[str] = set()
        self.pending_admin_count: int = 0
        self.started: bool = False
        self.shutdown_called: bool = False
        self.mounted_routes: bool = False

        # Seed default standard identities for ergonomic tests
        self.register_user(
            "usr_admin_0001",
            roles={"admin", "user"},
            display_name="Lab Admin",
            email="admin@example.test",
            quota_profile=make_quota_profile(
                compute_enabled=True,
                plan_name="admin",
                daily_cu_cap_uc=None,
                period_cu_cap_uc=None,
                session_cu_cap_uc=None,
                allowed_accelerators=("T4", "L4", "A100", "G4", "H100"),
                max_concurrent_sessions=4,
            ),
        )
        self.register_user(
            "usr_learner_0002",
            roles={"user"},
            display_name="Zero-CU Learner",
            email="learner@example.test",
            quota_profile=make_quota_profile(
                compute_enabled=False,
                plan_name="learner",
                daily_cu_cap_uc=0,
                period_cu_cap_uc=0,
                session_cu_cap_uc=0,
                allowed_accelerators=(),
                max_concurrent_sessions=1,
            ),
        )
        self.register_user(
            "usr_member_0003",
            roles={"user"},
            display_name="Lab Member",
            email="member@example.test",
            quota_profile=make_quota_profile(
                compute_enabled=True,
                plan_name="starter",
                daily_cu_cap_uc=10 * MICRO_CU_SCALE,
                period_cu_cap_uc=40 * MICRO_CU_SCALE,
                session_cu_cap_uc=5 * MICRO_CU_SCALE,
                allowed_accelerators=("T4", "L4"),
                max_concurrent_sessions=1,
            ),
        )

    def register_user(
        self,
        user_id: str,
        *,
        roles: set[str] | frozenset[str] = frozenset({"user"}),
        display_name: str = "Mock User",
        email: str = "user@example.test",
        status: str = "active",
        quota_profile: Any | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MockUserRecord:
        rec = MockUserRecord(
            user_id=user_id,
            roles=frozenset(roles),
            display_name=display_name,
            email=email,
            status=status,
            quota_profile=quota_profile or make_quota_profile(),
            metadata=dict(metadata or {}),
        )
        self.users[user_id] = rec
        return rec

    def issue_token(self, user_id: str) -> tuple[str, str]:
        rec = self.users[user_id]
        jti = f"jti_{uuid.uuid4().hex[:12]}"
        token = f"mocktok_{user_id}_{jti}"
        self.sessions[token] = (user_id, jti, rec.session_version)
        return token, jti

    def revoke_jti(self, jti: str) -> None:
        self.revoked_jtis.add(jti)

    def bump_session_version(self, user_id: str) -> int:
        rec = self.users[user_id]
        rec.session_version += 1
        return rec.session_version

    def set_user_status(self, user_id: str, status: str) -> None:
        self.users[user_id].status = status

    def _extract_token(self, headers: Any, cookies: Any) -> str | None:
        tok = cookies.get("mock_session") if cookies else None
        if not tok and headers:
            tok = headers.get("x-mock-session")
        if not tok and headers:
            auth_hdr = headers.get("authorization") or ""
            if auth_hdr.lower().startswith("bearer "):
                tok = auth_hdr[7:].strip()
        return tok or None

    def _resolve_principal_from_token(self, token: str | None) -> Principal | None:
        if not token or token not in self.sessions:
            return None
        user_id, jti, issued_ver = self.sessions[token]
        if jti in self.revoked_jtis:
            return None
        rec = self.users.get(user_id)
        if rec is None:
            return None
        if rec.session_version != issued_ver:
            return None
        if rec.status != "active":
            raise AuthForbiddenError(f"Mock user {user_id} is {rec.status}")
        return _build_principal(
            user_id=rec.user_id,
            roles=rec.roles,
            display_name=rec.display_name,
            email=rec.email,
            session_jti=jti,
            quota_profile=rec.quota_profile,
            metadata=rec.metadata,
        )

    async def authenticate_http(self, request: Request) -> Principal | None:
        token = self._extract_token(request.headers, request.cookies)
        return self._resolve_principal_from_token(token)

    async def authenticate_ws(self, websocket: WebSocket) -> Principal | None:
        token = self._extract_token(websocket.headers, websocket.cookies)
        return self._resolve_principal_from_token(token)

    async def is_principal_active(
        self, principal: Principal, request: Request | None = None
    ) -> bool:
        rec = self.users.get(principal.id)
        if rec is None or rec.status != "active":
            return False
        jti = getattr(principal, "session_jti", None)
        if jti and jti in self.revoked_jtis:
            return False
        return True

    async def logout(self, request: Request, response: Response) -> Any:
        token = self._extract_token(request.headers, request.cookies)
        revoked_jti: str | None = None
        if token and token in self.sessions:
            _, jti, _ = self.sessions[token]
            self.revoked_jtis.add(jti)
            revoked_jti = jti
        response.delete_cookie("mock_session", path="/")
        return make_logout_result(
            ok=True,
            session_revoked=True,
            revoked_jti=revoked_jti,
            redirect_url="/auth/mock-login",
            federated_supported=False,
        )

    def mount_routes(self, app: FastAPI) -> None:
        self.mounted_routes = True

        @app.get("/auth/mock-health")
        async def _mock_auth_health() -> dict[str, Any]:
            return {"ok": True, "plugin": "public_mock_auth", "api_version": self.plugin_api_version}

        @app.get("/auth/mock-login")
        async def _mock_auth_login() -> dict[str, Any]:
            return {"ok": True, "login": "mock", "cu_cost": 0.0}

    def resolve_login_url(self, request: Request) -> str | None:
        return self.login_url

    def resolve_admin_url(self, principal: Principal) -> str | None:
        return "/auth/mock-admin" if principal.is_admin() else None

    def resolve_account_url(self, principal: Principal) -> str | None:
        return "/auth/mock-account"

    async def get_quota_profile(self, principal_id: str) -> Any | None:
        rec = self.users.get(principal_id)
        return rec.quota_profile if rec is not None else None

    async def get_admin_badge_count(self, principal: Principal) -> int:
        return self.pending_admin_count if principal.is_admin() else 0

    async def list_extra_presets(self, principal: Principal) -> list[dict[str, Any]]:
        return []

    async def health_check(self) -> dict[str, Any]:
        return {"ok": True, "mode": self.mode, "plugin_api_version": self.plugin_api_version}

    async def startup(self, app_state: Any) -> None:
        self.started = True

    async def shutdown(self) -> None:
        self.shutdown_called = True


_MOCK_PLUGIN_REGISTRY: dict[str, PublicMockAuthPlugin] = {}


@pytest.fixture
def mock_auth_plugin_factory(tmp_path: Path):
    """Create an isolated PublicMockAuthPlugin and a loadable COLAB_AUTH_PLUGIN file spec.

    Usage:
        plugin, plugin_spec = mock_auth_plugin_factory()
        async with app_context_factory(env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
        }) as ctx: ...
    """
    created_keys: list[str] = []

    def _create(plugin: PublicMockAuthPlugin | None = None) -> tuple[PublicMockAuthPlugin, str]:
        inst = plugin or PublicMockAuthPlugin()
        key = uuid.uuid4().hex
        _MOCK_PLUGIN_REGISTRY[key] = inst
        created_keys.append(key)

        loader_file = tmp_path / f"mock_auth_plugin_{key}.py"
        loader_file.write_text(
            "from __future__ import annotations\n"
            "import sys\n"
            "from pathlib import Path\n"
            f"_TESTS_DIR = {str(Path(__file__).resolve().parent)!r}\n"
            "if _TESTS_DIR not in sys.path:\n"
            "    sys.path.insert(0, _TESTS_DIR)\n"
            "import conftest\n\n"
            "def register_auth(app, state):\n"
            f"    plugin = conftest._MOCK_PLUGIN_REGISTRY[{key!r}]\n"
            "    plugin.mount_routes(app)\n"
            "    return plugin\n",
            encoding="utf-8",
        )
        return inst, f"{loader_file}:register_auth"

    yield _create

    for key in created_keys:
        _MOCK_PLUGIN_REGISTRY.pop(key, None)


def create_isolated_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    env_overrides: dict[str, str] | None = None,
    settings_overrides: dict[str, Any] | None = None,
    db_path: Path | None = None,
) -> FastAPI:
    """Build a FastAPI app guaranteed to use MockColabProvider + temp SQLite DB."""
    from colab_easy2use.main import create_app

    target_db = db_path or (tmp_path / "colab_test.db")
    target_data = tmp_path / "data"

    env_map: dict[str, str] = {
        "COLAB_MOCK_MODE": "1",
        "COLAB_DATA_DIR": str(target_data),
        "COLAB_DB_PATH": str(target_db),
        # Long background loop intervals so tests drive ticks deterministically.
        "COLAB_TELEMETRY_INTERVAL": "60",
        "COLAB_WATCHDOG_INTERVAL": "60",
        "COLAB_SCHEDULER_INTERVAL": "60",
    }
    if env_overrides:
        env_map.update(env_overrides)
    env_map["COLAB_MOCK_MODE"] = "1"

    for key, value in env_map.items():
        monkeypatch.setenv(key, value)

    sig = inspect.signature(create_app)
    if len(sig.parameters) >= 1:
        settings = Settings.from_env()
        settings.mock_mode = True
        settings.db_path = target_db
        settings.data_dir = target_data
        if settings_overrides:
            for k, v in settings_overrides.items():
                if k == "mock_mode":
                    continue
                setattr(settings, k, v)
        first_param = next(iter(sig.parameters.values()))
        if first_param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            return create_app(settings)
        return create_app(**{first_param.name: settings})
    return create_app()


@dataclass
class RunningAppContext:
    app: FastAPI
    state: Any
    provider: Any
    client: httpx.AsyncClient
    db_path: Path


@pytest.fixture
def app_context_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Async context manager factory yielding a started FastAPI app + MockColabProvider + AsyncClient."""

    @asynccontextmanager
    async def _open(
        *,
        env_overrides: dict[str, str] | None = None,
        settings_overrides: dict[str, Any] | None = None,
        db_path: Path | None = None,
        headers: dict[str, str] | None = None,
        initial_balance: float | None = DEFAULT_MOCK_BALANCE,
        wait_protection_ready: bool = True,
    ) -> AsyncIterator[RunningAppContext]:
        resolved_db = db_path or (tmp_path / "colab_test.db")
        app = create_isolated_app(
            tmp_path,
            monkeypatch,
            env_overrides=env_overrides,
            settings_overrides=settings_overrides,
            db_path=resolved_db,
        )
        async with app.router.lifespan_context(app):
            state = app.state.app_state
            provider = state.provider
            assert getattr(provider, "is_mock", False) is True, (
                "SAFETY ABORT: test attempted to run without MockColabProvider!"
            )
            if initial_balance is not None and hasattr(provider, "balance"):
                provider.balance = round(float(initial_balance), 4)
            if (
                wait_protection_ready
                and getattr(state.config, "deployment_role", "active") == "active"
                and hasattr(state.watchdog, "get_protection_status")
            ):
                import asyncio

                deadline = asyncio.get_running_loop().time() + 2.0
                while asyncio.get_running_loop().time() < deadline:
                    if state.watchdog.get_protection_status().get("accept_paid_starts"):
                        break
                    await asyncio.sleep(0.01)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://127.0.0.1:18990",
                headers=headers or {},
            ) as client:
                yield RunningAppContext(
                    app=app,
                    state=state,
                    provider=provider,
                    client=client,
                    db_path=resolved_db,
                )

    return _open


@pytest.fixture
def sync_client_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Sync TestClient factory (useful for WebSocket handshake & pre-accept close code tests)."""

    def _build(
        *,
        env_overrides: dict[str, str] | None = None,
        settings_overrides: dict[str, Any] | None = None,
        db_path: Path | None = None,
    ) -> TestClient:
        app = create_isolated_app(
            tmp_path,
            monkeypatch,
            env_overrides=env_overrides,
            settings_overrides=settings_overrides,
            db_path=db_path,
        )
        return TestClient(app)

    return _build
