"""Environment-driven configuration and canonical GPU / port catalog."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AcceleratorSpec:
    """Canonical Colab GPU accelerator specification."""

    id: str
    name: str
    vram_gb: int
    rate_per_hour: float
    tier: str
    tflops_fp16: float
    supports_bf16: bool = True
    supports_high_mem: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "vram_gb": self.vram_gb,
            "rate_per_hour": self.rate_per_hour,
            "tier": self.tier,
            "tflops_fp16": self.tflops_fp16,
            "supports_bf16": self.supports_bf16,
            "supports_high_mem": self.supports_high_mem,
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
    ),
    AcceleratorSpec(
        id="L4",
        name="NVIDIA L4",
        vram_gb=24,
        rate_per_hour=1.60,
        tier="Balanced",
        tflops_fp16=121.0,
        supports_bf16=True,
    ),
    AcceleratorSpec(
        id="A100",
        name="NVIDIA A100",
        vram_gb=40,
        rate_per_hour=7.50,
        tier="Fast",
        tflops_fp16=312.0,
        supports_bf16=True,
    ),
    AcceleratorSpec(
        id="G4",
        name="RTX PRO 6000 (G4)",
        vram_gb=96,
        rate_per_hour=10.00,
        tier="Flagship VRAM",
        tflops_fp16=500.0,
        supports_bf16=True,
    ),
    AcceleratorSpec(
        id="H100",
        name="NVIDIA H100",
        vram_gb=80,
        rate_per_hour=12.50,
        tier="Flagship Speed",
        tflops_fp16=989.0,
        supports_bf16=True,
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

VALID_AUTH_MODES: frozenset[str] = frozenset({"none", "token", "forward_auth", "plugin"})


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


@dataclass
class Settings:
    """Application runtime configuration parsed from environment variables."""

    host: str = "127.0.0.1"
    port: int = 8000
    data_dir: Path = field(default_factory=lambda: Path.home() / ".colab_easy2use")
    db_path: Path = field(
        default_factory=lambda: Path.home() / ".colab_easy2use" / "colab_easy2use.db"
    )

    mock_mode: bool = False
    auth_mode: str = "none"
    auth_token: str | None = None
    session_secret: str = field(default_factory=lambda: secrets.token_hex(32))
    forward_auth_header: str = "X-Forwarded-User"
    trusted_proxies: tuple[str, ...] = ("127.0.0.1/32", "::1/128")
    auth_plugin: str | None = None

    colab_cli_bin: str = "colab"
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

    state_cache_ttl_s: float = 15.0
    telemetry_interval_s: float = 5.0
    telemetry_stale_s: float = 30.0
    watchdog_interval_s: float = 10.0
    scheduler_interval_s: float = 2.0
    max_retries: int = 3
    allocate_timeout_s: float = 120.0
    stop_timeout_s: float = 45.0
    exec_timeout_s: float = 60.0

    default_daily_cu_cap: float | None = 100.0
    default_session_cu_cap: float | None = 40.0
    default_idle_minutes: int = 45
    default_gpu_busy_pct: int = 5
    default_max_runtime_minutes: int = 720
    default_fallback_chain: tuple[str, ...] = DEFAULT_FALLBACK_CHAIN

    cors_origins: tuple[str, ...] = ()
    static_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "static_dist")
    recipes_dir: Path = field(default_factory=lambda: _default_repo_root() / "recipes")
    notebooks_dir: Path = field(default_factory=lambda: _default_repo_root() / "notebooks")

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
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        src = os.environ if env is None else env
        auth_mode = src.get("COLAB_AUTH_MODE", "none").strip().lower() or "none"
        if auth_mode not in VALID_AUTH_MODES:
            raise ValueError(
                f"Invalid COLAB_AUTH_MODE={auth_mode!r}; expected one of {sorted(VALID_AUTH_MODES)}"
            )

        mock_mode = _parse_bool(src.get("COLAB_MOCK_MODE"), False)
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

        config_dir_raw = src.get("COLAB_CONFIG_DIR")
        colab_config_dir = Path(config_dir_raw).expanduser() if config_dir_raw else None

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
            mock_mode=mock_mode,
            auth_mode=auth_mode,
            auth_token=src.get("COLAB_AUTH_TOKEN") or None,
            session_secret=src.get("COLAB_SESSION_SECRET") or secrets.token_hex(32),
            forward_auth_header=src.get("COLAB_FORWARD_AUTH_HEADER", "X-Forwarded-User").strip()
            or "X-Forwarded-User",
            trusted_proxies=_parse_csv(
                src.get("COLAB_TRUSTED_PROXIES"), ("127.0.0.1/32", "::1/128")
            ),
            auth_plugin=src.get("COLAB_AUTH_PLUGIN") or None,
            colab_cli_bin=src.get("COLAB_CLI_BIN", "colab").strip() or "colab",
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
            state_cache_ttl_s=_parse_float(src.get("COLAB_STATE_CACHE_TTL"), 15.0),
            telemetry_interval_s=_parse_float(src.get("COLAB_TELEMETRY_INTERVAL"), 5.0),
            telemetry_stale_s=_parse_float(src.get("COLAB_TELEMETRY_STALE_S"), 30.0),
            watchdog_interval_s=_parse_float(src.get("COLAB_WATCHDOG_INTERVAL"), 10.0),
            scheduler_interval_s=_parse_float(src.get("COLAB_SCHEDULER_INTERVAL"), 2.0),
            max_retries=max(0, _parse_int(src.get("COLAB_MAX_RETRIES"), 3)),
            allocate_timeout_s=_parse_float(src.get("COLAB_ALLOCATE_TIMEOUT_S"), 120.0),
            stop_timeout_s=_parse_float(src.get("COLAB_STOP_TIMEOUT_S"), 45.0),
            exec_timeout_s=_parse_float(src.get("COLAB_EXEC_TIMEOUT_S"), 60.0),
            default_daily_cu_cap=daily_cap,
            default_session_cu_cap=session_cap,
            default_idle_minutes=max(1, _parse_int(src.get("COLAB_IDLE_MINUTES"), 45)),
            default_gpu_busy_pct=max(1, min(100, _parse_int(src.get("COLAB_GPU_BUSY_PCT"), 5))),
            default_max_runtime_minutes=max(
                5, _parse_int(src.get("COLAB_MAX_RUNTIME_MINUTES"), 720)
            ),
            default_fallback_chain=_parse_csv(
                src.get("COLAB_FALLBACK_CHAIN"), DEFAULT_FALLBACK_CHAIN
            ),
            cors_origins=_parse_csv(src.get("COLAB_CORS_ORIGINS"), ()),
            static_dir=static_dir,
            recipes_dir=recipes_dir,
        )


def load_settings(env: dict[str, str] | None = None) -> Settings:
    """Convenience loader for environment-driven Settings."""
    return Settings.from_env(env)
