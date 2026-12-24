"""ColabProvider Protocol, domain models, and structured provider error hierarchy."""

from __future__ import annotations

import builtins
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


def now_ms() -> int:
    """Current wall-clock UTC time in integer milliseconds."""
    return int(time.time() * 1000)


class ProviderError(Exception):
    """Base structured error raised by ColabProvider implementations."""

    code: str = "provider_error"
    status_code: int = 502
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        retryable: bool | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        if retryable is not None:
            self.retryable = retryable
        self.details: dict[str, Any] = details or {}


class CapacityError(ProviderError):
    """Colab 503 capacity / accelerator exhaustion error (eligible for fallback/retry)."""

    code = "capacity_503"
    status_code = 503
    retryable = True


class RateLimitError(ProviderError):
    """Colab 429 rate-limit error (eligible for bounded backoff retry)."""

    code = "rate_limit_429"
    status_code = 429
    retryable = True

    def __init__(
        self,
        message: str,
        *,
        retry_after_s: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        merged = dict(details or {})
        if retry_after_s is not None:
            merged["retry_after_s"] = retry_after_s
        super().__init__(message, details=merged)
        self.retry_after_s = retry_after_s


class AuthError(ProviderError):
    """Colab 401/403 authentication or authorization failure (NEVER retry)."""

    code = "auth_error"
    status_code = 401
    retryable = False


class ConfigError(ProviderError):
    """Invalid local/provider configuration or missing credentials (NEVER retry)."""

    code = "config_error"
    status_code = 400
    retryable = False


class ProviderTimeoutError(ProviderError, builtins.TimeoutError):
    """Ambiguous provider operation timeout (requires reconciliation, NOT blind retry)."""

    code = "provider_timeout"
    status_code = 504
    retryable = False


# Alias exported for callers importing TimeoutError from providers.base
TimeoutError = ProviderTimeoutError


class TerminationError(ProviderError):
    """Provider failed to confirm runtime termination -> triggers CLEANUP_PENDING."""

    code = "termination_failed"
    status_code = 502
    retryable = True


class NotFoundError(ProviderError):
    """Requested runtime/resource no longer exists on the provider."""

    code = "not_found"
    status_code = 404
    retryable = False


@dataclass
class UsageInfo:
    """Compute Unit balance & burn rate snapshot from provider."""

    balance: float
    rate_per_hour: float = 0.0
    active_assignments: int = 0
    updated_at: int = field(default_factory=now_ms)
    error: str | None = None


@dataclass
class RuntimeAssignment:
    """An active GPU/CPU runtime assignment reported by the provider."""

    provider_id: str
    name: str
    accelerator: str
    high_mem: bool = False
    status: str = "RUNNING"
    endpoint: str | None = None
    ssh_host: str | None = None
    ssh_port: int | None = None
    created_at: int = field(default_factory=now_ms)
    rate_per_hour: float = 0.0
    vram_total_mb: float = 0.0


@dataclass
class TelemetrySample:
    """Single GPU telemetry observation from remote nvidia-smi or simulator."""

    ts: int
    gpu_util: float | None
    vram_used_mb: float | None
    vram_total_mb: float | None
    temp_c: float | None
    power_w: float | None
    stale: bool = False
    source: str = "nvidia-smi"

    def to_api_dict(self) -> dict[str, Any]:
        vram_used_gb = (
            round(self.vram_used_mb / 1024.0, 2) if self.vram_used_mb is not None else None
        )
        vram_total_gb = (
            round(self.vram_total_mb / 1024.0, 2) if self.vram_total_mb is not None else None
        )
        return {
            "ts": self.ts,
            "gpu_util": round(self.gpu_util, 1) if self.gpu_util is not None else None,
            "vram_used_gb": vram_used_gb,
            "vram_total_gb": vram_total_gb,
            "vram_used_mb": round(self.vram_used_mb, 1)
            if self.vram_used_mb is not None
            else None,
            "vram_total_mb": round(self.vram_total_mb, 1)
            if self.vram_total_mb is not None
            else None,
            "temp_c": round(self.temp_c, 1) if self.temp_c is not None else None,
            "power_w": round(self.power_w, 1) if self.power_w is not None else None,
        }


@dataclass
class ExecResult:
    """Result of executing a remote command or batch job."""

    exit_code: int
    stdout: str
    stderr: str = ""
    duration_ms: int = 0
    artifact_bytes: bytes | None = None


@runtime_checkable
class ColabProvider(Protocol):
    """Protocol implemented by both CliColabProvider and MockColabProvider."""

    name: str
    is_mock: bool

    async def validate_config(self) -> None:
        """Validate local CLI/credential configuration before any billable call."""
        ...

    async def get_usage(self) -> UsageInfo:
        """Return Compute Unit balance and active assignment summary."""
        ...

    async def list_runtimes(self) -> list[RuntimeAssignment]:
        """List currently allocated runtimes on the provider."""
        ...

    async def allocate(
        self,
        *,
        name: str,
        accelerator: str,
        high_mem: bool = False,
        request_key: str | None = None,
    ) -> RuntimeAssignment:
        """Allocate a billable Colab GPU runtime."""
        ...

    async def terminate(self, provider_id: str, *, name: str | None = None) -> None:
        """Terminate an allocated runtime and confirm teardown."""
        ...

    async def probe_telemetry(
        self, provider_id: str, *, name: str | None = None
    ) -> TelemetrySample | None:
        """Sample remote GPU telemetry via nvidia-smi (returns None if unavailable)."""
        ...

    async def exec_command(
        self,
        provider_id: str,
        command: str,
        *,
        name: str | None = None,
        timeout_s: float = 60.0,
    ) -> ExecResult:
        """Execute a preset diagnostic or maintenance command on the remote VM."""
        ...

    async def deploy_recipe(
        self,
        provider_id: str,
        recipe_id: str,
        *,
        name: str | None = None,
        on_stage: Callable[[str, str, int], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Deploy a curated tool recipe on the remote VM."""
        ...

    async def run_job(
        self,
        provider_id: str,
        job: dict[str, Any],
        *,
        name: str | None = None,
        on_progress: Callable[[float, str], Awaitable[None]] | None = None,
    ) -> ExecResult:
        """Execute a queued batch job on the active GPU runtime."""
        ...

    def build_ssh_tunnel_command(
        self,
        provider_id: str,
        port_forwards: dict[int, int],
        *,
        name: str | None = None,
    ) -> list[str] | None:
        """Return command argv for launching SSH local port forwards, or None in mock mode."""
        ...
