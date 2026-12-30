"""Environment-driven configuration, fail-closed validators, and canonical GPU / port catalog."""

from __future__ import annotations

import os
import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

DeploymentRole = Literal["active", "preview"]

VALID_AUTH_MODES: frozenset[str] = frozenset({"none", "token", "forward_auth", "plugin"})
VALID_DEPLOYMENT_ROLES: frozenset[str] = frozenset({"active", "preview"})
PRODUCTION_ENV_NAMES: frozenset[str] = frozenset({"prod", "production"})

MIN_SESSION_SECRET_BYTES: int = 32
DEFAULT_IDLE_MINUTES_STANDARD: int = 15
DEFAULT_IDLE_MINUTES_HIGH_TIER: int = 10
TEACHING_PRESET_IDLE_MINUTES: int = 10
DEFAULT_MAX_RUNTIME_MINUTES: int = 240
DEFAULT_STOP_BUFFER_SECONDS: int = 90
DEFAULT_MAX_CONCURRENT_SESSIONS: int = 1
DEFAULT_TUNNEL_PORT_POOL_START: int = 20000
DEFAULT_TUNNEL_PORT_POOL_END: int = 29999

HIGH_TIER_ACCELERATORS: frozenset[str] = frozenset({"A100", "G4", "H100"})
TIERED_IDLE_MINUTES_BY_ACCELERATOR: dict[str, int] = {
    "T4": DEFAULT_IDLE_MINUTES_STANDARD,
    "L4": DEFAULT_IDLE_MINUTES_STANDARD,
    "A100": DEFAULT_IDLE_MINUTES_HIGH_TIER,
    "G4": DEFAULT_IDLE_MINUTES_HIGH_TIER,
    "H100": DEFAULT_IDLE_MINUTES_HIGH_TIER,
}


@dataclass(frozen=True)
class AcceleratorSpec:
    """Canonical Colab GPU accelerator specification."""

    id: str
    name: str
    vram_gb: int
    rate_per_hour: float
    tier: str
    tflops_fp16: float | None
    supports_bf16: bool = True
    supports_high_mem: bool = True
    usable_vram_gb: float = 0.0
    arch: str = ""
    default_idle_minutes: int = DEFAULT_IDLE_MINUTES_STANDARD

    @property
    def usable_vram_gib(self) -> float:
        return self.usable_vram_gb or float(self.vram_gb)

    def to_dict(self) -> dict[str, Any]:
        usable = self.usable_vram_gib
        return {
            "id": self.id,
            "name": self.name,
            "vram_gb": self.vram_gb,
            "usable_vram_gb": usable,
            "usable_vram_gib": usable,
            "rate_per_hour": self.rate_per_hour,
            "tier": self.tier,
            "tflops_fp16": self.tflops_fp16,
            "supports_bf16": self.supports_bf16,
            "supports_high_mem": self.supports_high_mem,
            "arch": self.arch or None,
            "default_idle_minutes": self.default_idle_minutes,
        }


GPU_CATALOG: tuple[AcceleratorSpec, ...] = (
    AcceleratorSpec(
        id="T4",
        name="NVIDIA T4",
        vram_gb=16,
        rate_per_hour=1.10,
        tier="Economy",
        tflops_fp16=65.0,
        supports_bf16=False,
        usable_vram_gb=15.0,
        arch="sm_75",
        default_idle_minutes=DEFAULT_IDLE_MINUTES_STANDARD,
    ),
    AcceleratorSpec(
        id="L4",
        name="NVIDIA L4",
        vram_gb=24,
        rate_per_hour=1.60,
        tier="Balanced",
        tflops_fp16=121.0,
        supports_bf16=True,
        usable_vram_gb=22.5,
        arch="sm_89",
        default_idle_minutes=DEFAULT_IDLE_MINUTES_STANDARD,
    ),
    AcceleratorSpec(
        id="A100",
        name="NVIDIA A100",
        vram_gb=40,
        rate_per_hour=7.50,
        tier="Fast",
        tflops_fp16=312.0,
        supports_bf16=True,
        usable_vram_gb=39.0,
        arch="sm_80",
        default_idle_minutes=DEFAULT_IDLE_MINUTES_HIGH_TIER,
    ),
    AcceleratorSpec(
        id="G4",
        name="RTX PRO 6000 (G4)",
        vram_gb=96,
        rate_per_hour=10.00,
        tier="Flagship VRAM",
        tflops_fp16=None,
        supports_bf16=True,
        usable_vram_gb=94.5,
        arch="sm_120",
        default_idle_minutes=DEFAULT_IDLE_MINUTES_HIGH_TIER,
    ),
    AcceleratorSpec(
        id="H100",
        name="NVIDIA H100",
        vram_gb=80,
        rate_per_hour=12.50,
        tier="Flagship Speed",
        tflops_fp16=989.0,
        supports_bf16=True,
        usable_vram_gb=79.0,
        arch="sm_90",
        default_idle_minutes=DEFAULT_IDLE_MINUTES_HIGH_TIER,
    ),
)

GPU_BY_ID: dict[str, AcceleratorSpec] = {spec.id: spec for spec in GPU_CATALOG}

VALID_ACCELERATORS: frozenset[str] = frozenset(GPU_BY_ID.keys())

DEFAULT_FALLBACK_CHAIN: tuple[str, ...] = ("G4", "A100", "L4", "T4")

REMOTE_TOOL_PORTS: dict[str, int] = {
    "llama": 7860,
    "comfy": 8188,
    "files": 8080,
    "webui": 3000,
    "tb": 6006,
}


def default_idle_minutes_for(accelerator: str, *, teaching_preset: bool = False) -> int:
    """Return tiered default idle timeout in minutes for a GPU tier."""
    base = TIERED_IDLE_MINUTES_BY_ACCELERATOR.get(
        accelerator.strip().upper(),
        DEFAULT_IDLE_MINUTES_STANDARD,
    )
    if teaching_preset:
        return min(base, TEACHING_PRESET_IDLE_MINUTES)
    return base


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    return int(value.strip())


def _parse_float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    return float(value.strip())


def _parse_csv(value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None or not value.strip():
        return default
    items = tuple(part.strip() for part in value.split(",") if part.strip())
    return items or default


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def validate_deployment_role(raw: str | None) -> DeploymentRole:
    """Validate COLAB_DEPLOYMENT_ROLE (active | preview), failing closed on unknown values."""
    role = (raw or "active").strip().lower() or "active"
    if role not in VALID_DEPLOYMENT_ROLES:
        raise ValueError(
            f"Invalid COLAB_DEPLOYMENT_ROLE={role!r}; expected one of {sorted(VALID_DEPLOYMENT_ROLES)}"
        )
    return role  # type: ignore[return-value]


def validate_public_origin(
    raw: str | None,
    *,
    require_https: bool = False,
    required: bool = False,
) -> str | None:
    """Validate COLAB_PUBLIC_ORIGIN (strict scheme://host[:port] with no trailing slash or path)."""
    cleaned = (raw or "").strip()
    if not cleaned:
        if required:
            raise ValueError(
                "COLAB_PUBLIC_ORIGIN must be configured as strict 'https://<host>' in production"
            )
        return None
    if cleaned.endswith("/"):
        raise ValueError(
            f"Invalid COLAB_PUBLIC_ORIGIN={cleaned!r}; trailing '/' is not permitted"
        )
    parsed = urlparse(cleaned)
    allowed_schemes = {"https"} if require_https else {"http", "https"}
    if parsed.scheme.lower() not in allowed_schemes:
        expected = "https://<host>" if require_https else "http(s)://<host>"
        raise ValueError(
            f"Invalid COLAB_PUBLIC_ORIGIN={cleaned!r}; expected strict '{expected}'"
        )
    if not parsed.netloc or parsed.path or parsed.params or parsed.query or parsed.fragment:
        raise ValueError(
            f"Invalid COLAB_PUBLIC_ORIGIN={cleaned!r}; must not include path, query, or fragment"
        )
    return f"{parsed.scheme.lower()}://{parsed.netloc}"


def validate_session_secret(
    raw: str | None,
    *,
    mock_mode: bool,
    auth_mode: str,
    is_production: bool,
    secret_file: str | None = None,
) -> str:
    """Fail-closed validator requiring >=32B COLAB_SESSION_SECRET in non-mock/prod deployments."""
    candidate = (raw or "").strip()
    if not candidate and secret_file:
        path = Path(secret_file).expanduser()
        if not path.is_file():
            raise ValueError(f"COLAB_SESSION_SECRET_FILE does not exist: {path}")
        candidate = path.read_text(encoding="utf-8").strip()

    must_be_explicit = is_production or (not mock_mode and auth_mode != "none")
    if candidate:
        if len(candidate.encode("utf-8")) < MIN_SESSION_SECRET_BYTES:
            raise ValueError(
                f"COLAB_SESSION_SECRET must be at least {MIN_SESSION_SECRET_BYTES} bytes"
            )
        return candidate

    if must_be_explicit:
        raise ValueError(
            f"COLAB_SESSION_SECRET (>= {MIN_SESSION_SECRET_BYTES} bytes) is required when "
            "COLAB_ENV=production or in non-mock authenticated deployments"
        )

    return secrets.token_hex(32)


_SSH_TOKEN_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9._:/@+-]+$")
_SSH_BASTION_HOST_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,127}$")


def validate_ssh_option_token(raw: str | None, *, name: str) -> str | None:
    """Validate optional CLI binary / SSH option strings against injection chars."""
    if raw is None or raw == "":
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError(f"Invalid {name}: control characters or newlines are not permitted")
    if any(ch.isspace() for ch in raw):
        raise ValueError(f"Invalid {name}={raw!r}: whitespace is not permitted")
    if "%" in raw:
        raise ValueError(f"Invalid {name}={raw!r}: '%' is not permitted")
    if raw.startswith("-"):
        raise ValueError(f"Invalid {name}={raw!r}: leading '-' is not permitted")
    if not _SSH_TOKEN_RE.match(raw):
        raise ValueError(
            f"Invalid {name}={raw!r}: contains disallowed characters"
        )
    return raw


def validate_ssh_bastion_host(raw: str | None, *, name: str = "COLAB_SSH_BASTION_HOST") -> str | None:
    """Validate optional SSH bastion host with canonical strict pattern matching api/terminal.py."""
    if raw is None or raw == "":
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError(f"Invalid {name}: control characters or newlines are not permitted")
    if any(ch.isspace() for ch in raw):
        raise ValueError(f"Invalid {name}={raw!r}: whitespace is not permitted")
    if "%" in raw:
        raise ValueError(f"Invalid {name}={raw!r}: '%' is not permitted")
    if raw.startswith("-"):
        raise ValueError(f"Invalid {name}={raw!r}: leading '-' is not permitted")
    if not _SSH_BASTION_HOST_RE.match(raw):
        raise ValueError(
            f"Invalid {name}={raw!r}: must match ^[A-Za-z0-9][A-Za-z0-9._@-]{{0,127}}$"
        )
    return raw


@dataclass
class Settings:
    """Application runtime configuration parsed from environment variables."""

    host: str = "127.0.0.1"
    port: int = 8000
    data_dir: Path = field(default_factory=lambda: Path.home() / ".colab_easy2use")
    db_path: Path = field(
        default_factory=lambda: Path.home() / ".colab_easy2use" / "colab_easy2use.db"
    )
    backup_dir: Path | None = None
    controller_lock_path: Path | None = None

    env_name: str = ""
    deployment_role: DeploymentRole = "active"
    mock_mode: bool = False
    auth_mode: str = "none"
    auth_token: str | None = None
    session_secret: str = field(default_factory=lambda: secrets.token_hex(32))
    public_origin: str | None = None
    expose_account_balance_to_users: bool = False
    forward_auth_header: str = "X-Forwarded-User"
    trusted_proxies: tuple[str, ...] = ("127.0.0.1/32", "::1/128")
    auth_plugin: str | None = None

    colab_cli_bin: str = "colab"
    ssh_bastion_host: str | None = None
    ssh_remote_cli_bin: str | None = None
    http_proxy: str | None = None
    https_proxy: str | None = None
    # Default to CLI's native keyring; only inject PYTHON_KEYRING_BACKEND when explicitly configured!
    keyring_backend: str | None = None
    colab_config_dir: Path | None = None

    marimo_port: int = 18781
    llama_port: int = 18782
    comfy_port: int = 18783
    files_port: int = 18784
    webui_port: int = 18785
    tb_port: int = 18786
    tunnel_port_pool_start: int = DEFAULT_TUNNEL_PORT_POOL_START
    tunnel_port_pool_end: int = DEFAULT_TUNNEL_PORT_POOL_END

    state_cache_ttl_s: float = 15.0
    telemetry_interval_s: float = 5.0
    telemetry_stale_s: float = 30.0
    watchdog_interval_s: float = 10.0
    scheduler_interval_s: float = 2.0
    max_retries: int = 3
    allocate_timeout_s: float = 120.0
    stop_timeout_s: float = 45.0
    exec_timeout_s: float = 60.0

    max_concurrent_sessions: int = DEFAULT_MAX_CONCURRENT_SESSIONS
    stop_buffer_seconds: int = DEFAULT_STOP_BUFFER_SECONDS
    owner_floor_cu: float | None = None
    proxy_connect_timeout_s: float = 3.0
    proxy_read_timeout_s: float = 120.0
    proxy_inference_read_timeout_s: float = 300.0
    proxy_llama_read_timeout_s: float = 600.0
    proxy_write_timeout_s: float = 120.0
    proxy_pool_timeout_s: float = 10.0
    ws_open_timeout_s: float = 10.0
    default_daily_cu_cap: float | None = 100.0
    default_session_cu_cap: float | None = 40.0
    default_idle_minutes: int = DEFAULT_IDLE_MINUTES_STANDARD
    default_high_tier_idle_minutes: int = DEFAULT_IDLE_MINUTES_HIGH_TIER
    default_gpu_busy_pct: int = 5
    default_max_runtime_minutes: int = DEFAULT_MAX_RUNTIME_MINUTES
    default_fallback_chain: tuple[str, ...] = DEFAULT_FALLBACK_CHAIN

    cors_origins: tuple[str, ...] = ()
    static_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "static_dist")
    recipes_dir: Path = field(default_factory=lambda: _default_repo_root() / "recipes")
    notebooks_dir: Path = field(default_factory=lambda: _default_repo_root() / "notebooks")

    def __post_init__(self) -> None:
        if self.auth_mode not in VALID_AUTH_MODES:
            raise ValueError(
                f"Invalid auth_mode={self.auth_mode!r}; expected one of {sorted(VALID_AUTH_MODES)}"
            )
        self.deployment_role = validate_deployment_role(self.deployment_role)
        if self.deployment_role == "preview" and not self.mock_mode:
            raise ValueError(
                "COLAB_DEPLOYMENT_ROLE=preview is locked to MockProvider (mock_mode=True required)"
            )
        if self.deployment_role == "preview":
            # BP-OPS-BLK-06 / NW-P1-04: Preview mode MUST never inherit outbound HTTP/HTTPS proxy env
            self.http_proxy = None
            self.https_proxy = None
        if self.owner_floor_cu is not None and float(self.owner_floor_cu) < 0.0:
            raise ValueError("owner_floor_cu must be >= 0 or None")
        if self.max_concurrent_sessions < 1:
            raise ValueError("max_concurrent_sessions must be >= 1")
        if not (1024 <= self.tunnel_port_pool_start < self.tunnel_port_pool_end <= 65535):
            raise ValueError(
                f"Invalid tunnel port pool range {self.tunnel_port_pool_start}..{self.tunnel_port_pool_end}"
            )
        if self.stop_buffer_seconds < 0:
            raise ValueError("stop_buffer_seconds must be >= 0")
        self.colab_cli_bin = (
            validate_ssh_option_token(self.colab_cli_bin, name="COLAB_CLI_BIN") or "colab"
        )
        self.ssh_bastion_host = validate_ssh_bastion_host(
            self.ssh_bastion_host, name="COLAB_SSH_BASTION_HOST"
        )
        self.ssh_remote_cli_bin = validate_ssh_option_token(
            self.ssh_remote_cli_bin, name="COLAB_SSH_REMOTE_CLI_BIN"
        )

    @property
    def is_production(self) -> bool:
        return self.env_name.strip().lower() in PRODUCTION_ENV_NAMES

    @property
    def is_preview_role(self) -> bool:
        return self.deployment_role == "preview"

    @property
    def should_acquire_controller_lock(self) -> bool:
        return self.deployment_role == "active"

    @property
    def should_cleanup_orphans_on_startup(self) -> bool:
        return self.deployment_role == "active"

    @property
    def resolved_backup_dir(self) -> Path:
        return self.backup_dir if self.backup_dir is not None else (self.data_dir / "backups")

    @property
    def resolved_controller_lock_path(self) -> Path:
        if self.controller_lock_path is not None:
            return self.controller_lock_path
        return self.data_dir / "controller.lock"

    @property
    def provider_scope(self) -> str:
        """Isolated persistence namespace separating mock and real Colab modes."""
        return "mock" if self.mock_mode else "cli"

    @property
    def proxy_ports(self) -> dict[str, int]:
        return {
            "marimo": self.marimo_port,
            "llama": self.llama_port,
            "comfy": self.comfy_port,
            "files": self.files_port,
            "webui": self.webui_port,
            "tb": self.tb_port,
        }

    @property
    def remote_tool_ports(self) -> dict[str, int]:
        return dict(REMOTE_TOOL_PORTS)

    @property
    def tunnel_port_map(self) -> dict[str, tuple[int, int]]:
        """Map tool key -> (local_port, remote_port) for SSH tunnels."""
        return {
            key: (self.proxy_ports[key], remote_port)
            for key, remote_port in REMOTE_TOOL_PORTS.items()
        }

    @property
    def proxy_configured(self) -> bool:
        return bool(self.http_proxy or self.https_proxy)

    def idle_minutes_for(self, accelerator: str, *, teaching_preset: bool = False) -> int:
        """Return tiered idle timeout for an accelerator (T4/L4=15m, A100/G4/H100=10m by default)."""
        acc = accelerator.strip().upper()
        base = (
            self.default_high_tier_idle_minutes
            if acc in HIGH_TIER_ACCELERATORS
            else self.default_idle_minutes
        )
        if teaching_preset:
            return min(base, TEACHING_PRESET_IDLE_MINUTES)
        return base

    def resolve_bootstrap_script(self) -> Path | None:
        """Locate remote_bootstrap_webui.py across configured dir, package data, cwd, or container."""
        candidates = [
            Path(self.recipes_dir) / "remote_bootstrap_webui.py",
            Path(__file__).resolve().parent / "recipes" / "remote_bootstrap_webui.py",
            Path.cwd() / "recipes" / "remote_bootstrap_webui.py",
            Path("/app/recipes/remote_bootstrap_webui.py"),
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        try:
            pkg_res = resources.files("colab_easy2use").joinpath(
                "recipes", "remote_bootstrap_webui.py"
            )
            if pkg_res.is_file():
                return Path(str(pkg_res))
        except Exception:
            pass
        return None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        src: Mapping[str, str] = os.environ if env is None else env
        auth_mode = src.get("COLAB_AUTH_MODE", "none").strip().lower() or "none"
        if auth_mode not in VALID_AUTH_MODES:
            raise ValueError(
                f"Invalid COLAB_AUTH_MODE={auth_mode!r}; expected one of {sorted(VALID_AUTH_MODES)}"
            )

        env_name = src.get("COLAB_ENV", "").strip().lower()
        is_production = env_name in PRODUCTION_ENV_NAMES
        deployment_role = validate_deployment_role(src.get("COLAB_DEPLOYMENT_ROLE"))

        mock_env_raw = src.get("COLAB_MOCK_MODE")
        if deployment_role == "preview":
            if mock_env_raw is not None and not _parse_bool(mock_env_raw, True):
                raise ValueError(
                    "COLAB_DEPLOYMENT_ROLE=preview requires COLAB_MOCK_MODE=1 (MockProvider locked)"
                )
            mock_mode = True
        else:
            mock_mode = _parse_bool(mock_env_raw, False)

        session_secret = validate_session_secret(
            src.get("COLAB_SESSION_SECRET"),
            mock_mode=mock_mode,
            auth_mode=auth_mode,
            is_production=is_production,
            secret_file=src.get("COLAB_SESSION_SECRET_FILE"),
        )
        public_origin = validate_public_origin(
            src.get("COLAB_PUBLIC_ORIGIN"),
            require_https=is_production and not mock_mode,
            required=is_production and not mock_mode and auth_mode != "none",
        )
        expose_balance = _parse_bool(src.get("COLAB_EXPOSE_ACCOUNT_BALANCE_TO_USERS"), False)

        default_host = "127.0.0.1" if auth_mode == "none" else "0.0.0.0"
        host = src.get("COLAB_HOST", default_host).strip() or default_host
        port = _parse_int(src.get("COLAB_PORT"), 8000)

        data_dir = Path(
            src.get("COLAB_DATA_DIR", str(Path.home() / ".colab_easy2use"))
        ).expanduser()
        db_raw = src.get("COLAB_DB_PATH")
        if db_raw:
            db_path = Path(db_raw).expanduser()
        else:
            db_filename = "colab_easy2use-mock.db" if mock_mode else "colab_easy2use.db"
            db_path = data_dir / db_filename

        backup_raw = src.get("COLAB_BACKUP_DIR")
        backup_dir = Path(backup_raw).expanduser() if backup_raw and backup_raw.strip() else None

        lock_raw = src.get("COLAB_CONTROLLER_LOCK_PATH")
        controller_lock_path = (
            Path(lock_raw).expanduser() if lock_raw and lock_raw.strip() else None
        )

        config_dir_raw = src.get("COLAB_CONFIG_DIR")
        colab_config_dir = Path(config_dir_raw).expanduser() if config_dir_raw else None

        if deployment_role == "preview":
            # BP-OPS-BLK-06 / NW-P1-04: Never inherit outbound proxies in preview mode
            http_proxy = None
            https_proxy = None
        else:
            shared_proxy = src.get("COLAB_PROXY") or None
            http_proxy = (
                src.get("COLAB_HTTP_PROXY")
                or shared_proxy
                or src.get("HTTP_PROXY")
                or src.get("http_proxy")
            )
            https_proxy = (
                src.get("COLAB_HTTPS_PROXY")
                or shared_proxy
                or src.get("HTTPS_PROXY")
                or src.get("https_proxy")
                or http_proxy
            )

        owner_floor_raw = src.get("COLAB_OWNER_FLOOR_CU")
        if owner_floor_raw is None or owner_floor_raw.strip().lower() in {"", "none", "null"}:
            owner_floor_cu: float | None = None
        else:
            owner_floor_cu = _parse_float(owner_floor_raw, 0.0)
            if owner_floor_cu < 0.0:
                raise ValueError("COLAB_OWNER_FLOOR_CU must be >= 0")

        raw_keyring = src.get("COLAB_KEYRING_BACKEND") or src.get("PYTHON_KEYRING_BACKEND")
        keyring_backend = raw_keyring.strip() if raw_keyring and raw_keyring.strip() else None

        daily_cap_raw = src.get("COLAB_DAILY_CU_CAP")
        daily_cap = (
            None
            if daily_cap_raw is not None and daily_cap_raw.strip().lower() in {"none", "null", ""}
            else _parse_float(daily_cap_raw, 100.0)
        )
        session_cap_raw = src.get("COLAB_SESSION_CU_CAP")
        session_cap = (
            None
            if session_cap_raw is not None and session_cap_raw.strip().lower() in {"none", "null", ""}
            else _parse_float(session_cap_raw, 40.0)
        )

        max_concurrent_sessions = _parse_int(
            src.get("COLAB_MAX_CONCURRENT_SESSIONS"),
            DEFAULT_MAX_CONCURRENT_SESSIONS,
        )
        if max_concurrent_sessions < 1:
            raise ValueError("COLAB_MAX_CONCURRENT_SESSIONS must be >= 1")

        static_raw = src.get("COLAB_STATIC_DIR")
        static_dir = (
            Path(static_raw).expanduser()
            if static_raw
            else Path(__file__).resolve().parent / "static_dist"
        )

        recipes_raw = src.get("COLAB_RECIPES_DIR")
        recipes_dir = (
            Path(recipes_raw).expanduser()
            if recipes_raw
            else _default_repo_root() / "recipes"
        )

        return cls(
            host=host,
            port=port,
            data_dir=data_dir,
            db_path=db_path,
            backup_dir=backup_dir,
            controller_lock_path=controller_lock_path,
            env_name=env_name,
            deployment_role=deployment_role,
            mock_mode=mock_mode,
            auth_mode=auth_mode,
            auth_token=src.get("COLAB_AUTH_TOKEN") or None,
            session_secret=session_secret,
            public_origin=public_origin,
            expose_account_balance_to_users=expose_balance,
            forward_auth_header=src.get("COLAB_FORWARD_AUTH_HEADER", "X-Forwarded-User").strip()
            or "X-Forwarded-User",
            trusted_proxies=_parse_csv(
                src.get("COLAB_TRUSTED_PROXIES"), ("127.0.0.1/32", "::1/128")
            ),
            auth_plugin=src.get("COLAB_AUTH_PLUGIN") or None,
            colab_cli_bin=validate_ssh_option_token(
                src.get("COLAB_CLI_BIN"), name="COLAB_CLI_BIN"
            )
            or "colab",
            ssh_bastion_host=validate_ssh_bastion_host(
                src.get("COLAB_SSH_BASTION_HOST"), name="COLAB_SSH_BASTION_HOST"
            ),
            ssh_remote_cli_bin=validate_ssh_option_token(
                src.get("COLAB_SSH_REMOTE_CLI_BIN"), name="COLAB_SSH_REMOTE_CLI_BIN"
            ),
            http_proxy=http_proxy,
            https_proxy=https_proxy,
            keyring_backend=keyring_backend,
            colab_config_dir=colab_config_dir,
            marimo_port=_parse_int(src.get("COLAB_MARIMO_PORT"), 18781),
            llama_port=_parse_int(src.get("COLAB_LLAMA_PORT"), 18782),
            comfy_port=_parse_int(src.get("COLAB_COMFY_PORT"), 18783),
            files_port=_parse_int(src.get("COLAB_FILES_PORT"), 18784),
            webui_port=_parse_int(src.get("COLAB_WEBUI_PORT"), 18785),
            tb_port=_parse_int(src.get("COLAB_TB_PORT"), 18786),
            tunnel_port_pool_start=_parse_int(
                src.get("COLAB_TUNNEL_PORT_POOL_START"),
                DEFAULT_TUNNEL_PORT_POOL_START,
            ),
            tunnel_port_pool_end=_parse_int(
                src.get("COLAB_TUNNEL_PORT_POOL_END"),
                DEFAULT_TUNNEL_PORT_POOL_END,
            ),
            state_cache_ttl_s=_parse_float(src.get("COLAB_STATE_CACHE_TTL"), 15.0),
            telemetry_interval_s=_parse_float(src.get("COLAB_TELEMETRY_INTERVAL"), 5.0),
            telemetry_stale_s=_parse_float(src.get("COLAB_TELEMETRY_STALE_S"), 30.0),
            watchdog_interval_s=_parse_float(src.get("COLAB_WATCHDOG_INTERVAL"), 10.0),
            scheduler_interval_s=_parse_float(src.get("COLAB_SCHEDULER_INTERVAL"), 2.0),
            max_retries=max(0, _parse_int(src.get("COLAB_MAX_RETRIES"), 3)),
            allocate_timeout_s=_parse_float(src.get("COLAB_ALLOCATE_TIMEOUT_S"), 120.0),
            stop_timeout_s=_parse_float(src.get("COLAB_STOP_TIMEOUT_S"), 45.0),
            exec_timeout_s=_parse_float(src.get("COLAB_EXEC_TIMEOUT_S"), 60.0),
            max_concurrent_sessions=max_concurrent_sessions,
            stop_buffer_seconds=max(
                0,
                _parse_int(src.get("COLAB_STOP_BUFFER_SECONDS"), DEFAULT_STOP_BUFFER_SECONDS),
            ),
            owner_floor_cu=owner_floor_cu,
            proxy_connect_timeout_s=max(
                0.5, _parse_float(src.get("COLAB_PROXY_CONNECT_TIMEOUT_S"), 3.0)
            ),
            proxy_read_timeout_s=max(
                1.0, _parse_float(src.get("COLAB_PROXY_READ_TIMEOUT_S"), 120.0)
            ),
            proxy_inference_read_timeout_s=max(
                1.0, _parse_float(src.get("COLAB_PROXY_INFERENCE_READ_TIMEOUT_S"), 300.0)
            ),
            proxy_llama_read_timeout_s=max(
                1.0, _parse_float(src.get("COLAB_PROXY_LLAMA_READ_TIMEOUT_S"), 600.0)
            ),
            proxy_write_timeout_s=max(
                1.0, _parse_float(src.get("COLAB_PROXY_WRITE_TIMEOUT_S"), 120.0)
            ),
            proxy_pool_timeout_s=max(
                0.5, _parse_float(src.get("COLAB_PROXY_POOL_TIMEOUT_S"), 10.0)
            ),
            ws_open_timeout_s=max(
                1.0, _parse_float(src.get("COLAB_WS_OPEN_TIMEOUT_S"), 10.0)
            ),
            default_daily_cu_cap=daily_cap,
            default_session_cu_cap=session_cap,
            default_idle_minutes=max(
                1, _parse_int(src.get("COLAB_IDLE_MINUTES"), DEFAULT_IDLE_MINUTES_STANDARD)
            ),
            default_high_tier_idle_minutes=max(
                1,
                _parse_int(
                    src.get("COLAB_HIGH_TIER_IDLE_MINUTES"), DEFAULT_IDLE_MINUTES_HIGH_TIER
                ),
            ),
            default_gpu_busy_pct=max(1, min(100, _parse_int(src.get("COLAB_GPU_BUSY_PCT"), 5))),
            default_max_runtime_minutes=max(
                5, _parse_int(src.get("COLAB_MAX_RUNTIME_MINUTES"), DEFAULT_MAX_RUNTIME_MINUTES)
            ),
            default_fallback_chain=_parse_csv(
                src.get("COLAB_FALLBACK_CHAIN"), DEFAULT_FALLBACK_CHAIN
            ),
            cors_origins=_parse_csv(src.get("COLAB_CORS_ORIGINS"), ()),
            static_dir=static_dir,
            recipes_dir=recipes_dir,
        )


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Convenience loader for environment-driven Settings."""
    return Settings.from_env(env)
