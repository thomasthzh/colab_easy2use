"""ColabProvider Protocol, domain models, and canonical 10-code structured provider error hierarchy."""

from __future__ import annotations

import builtins
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


def now_ms() -> int:
    """Current wall-clock UTC time in integer milliseconds."""
    return int(time.time() * 1000)


@dataclass(frozen=True)
class DiagnosticSpec:
    """Canonical 3-part diagnostic template for each of the 10 CLI/provider diag codes."""

    diag_code: str
    default_status_code: int
    billing_impact: str
    default_message: str
    remediation: str
    retryable: bool = False


CANONICAL_DIAG_SPECS: dict[str, DiagnosticSpec] = {
    "auth_error": DiagnosticSpec(
        diag_code="auth_error",
        default_status_code=401,
        billing_impact="none",
        default_message="Provider authentication failed; re-authenticate the Colab CLI.",
        remediation="Run `colab auth login` (or inspect keyring/token config) and retry after credentials are refreshed.",
        retryable=False,
    ),
    "capacity_exhausted": DiagnosticSpec(
        diag_code="capacity_exhausted",
        default_status_code=503,
        billing_impact="reserved_released",
        default_message="Requested GPU accelerator is temporarily at capacity.",
        remediation="Retry later, select a lower-tier accelerator (Mode A), or explicitly confirm a higher rate cap (Mode B).",
        retryable=True,
    ),
    "provider_unavailable": DiagnosticSpec(
        diag_code="provider_unavailable",
        default_status_code=502,
        billing_impact="no_change",
        default_message="Upstream provider service or rate limit is temporarily unavailable.",
        remediation="Wait for backoff cooldown and verify provider reachability via `colab-easy2use ops doctor`.",
        retryable=True,
    ),
    "allocation_outcome_unknown": DiagnosticSpec(
        diag_code="allocation_outcome_unknown",
        default_status_code=504,
        billing_impact="uncertain_allocation",
        default_message="Allocation timed out or aborted after dispatch; provider outcome is uncertain.",
        remediation="Do NOT blindly retry. Refresh state or inspect active runtimes before starting a new GPU.",
        retryable=False,
    ),
    "quota_exceeded": DiagnosticSpec(
        diag_code="quota_exceeded",
        default_status_code=403,
        billing_impact="none",
        default_message="Personal or workspace Compute Unit quota cap exceeded.",
        remediation="Lower the session CU cap/duration, choose a lower-rate GPU, or request a quota adjustment from an admin.",
        retryable=False,
    ),
    "config_error": DiagnosticSpec(
        diag_code="config_error",
        default_status_code=400,
        billing_impact="none",
        default_message="Invalid gateway or provider configuration.",
        remediation="Inspect runtime environment variables and verify `colab-easy2use ops doctor` passes before retrying.",
        retryable=False,
    ),
    "not_found": DiagnosticSpec(
        diag_code="not_found",
        default_status_code=404,
        billing_impact="no_change",
        default_message="Requested runtime or resource no longer exists.",
        remediation="Refresh current session inventory to sync with active resources.",
        retryable=False,
    ),
    "malformed_usage": DiagnosticSpec(
        diag_code="malformed_usage",
        default_status_code=502,
        billing_impact="no_change",
        default_message="Provider returned malformed Compute Unit usage output.",
        remediation="Verify `google-colab-cli` version compatibility and run `colab usage` manually to inspect format.",
        retryable=True,
    ),
    "malformed_inventory": DiagnosticSpec(
        diag_code="malformed_inventory",
        default_status_code=502,
        billing_impact="billing_may_continue",
        default_message="Provider returned malformed runtime inventory output.",
        remediation="Verify `google-colab-cli` version compatibility and inspect active runtimes directly before releasing.",
        retryable=True,
    ),
    "timeout_error": DiagnosticSpec(
        diag_code="timeout_error",
        default_status_code=504,
        billing_impact="no_change",
        default_message="Provider command timed out before completing.",
        remediation="Check network/proxy health and retry the operation once connectivity stabilizes.",
        retryable=True,
    ),
}


def resolve_diag_spec(code: str | None, *, ambiguous_allocation: bool = False) -> DiagnosticSpec:
    """Map any provider or legacy error code to one of the 10 canonical DiagnosticSpecs."""
    if ambiguous_allocation:
        return CANONICAL_DIAG_SPECS["allocation_outcome_unknown"]
    key = (code or "").strip().lower()
    if key in CANONICAL_DIAG_SPECS:
        return CANONICAL_DIAG_SPECS[key]
    alias_map: dict[str, str] = {
        "capacity_503": "capacity_exhausted",
        "rate_limit_429": "provider_unavailable",
        "provider_timeout": "timeout_error",
        "termination_failed": "provider_unavailable",
        "budget_exceeded": "quota_exceeded",
        "provider_error": "provider_unavailable",
    }
    mapped = alias_map.get(key, "provider_unavailable")
    return CANONICAL_DIAG_SPECS[mapped]


class ProviderError(Exception):
    """Base structured error raised by ColabProvider implementations."""

    code: str = "provider_error"
    diag_code: str = "provider_unavailable"
    billing_impact: str = "no_change"
    remediation: str = CANONICAL_DIAG_SPECS["provider_unavailable"].remediation
    status_code: int = 502
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        diag_code: str | None = None,
        billing_impact: str | None = None,
        remediation: str | None = None,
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
        ambiguous = bool(self.details.get("ambiguous_allocation"))
        spec = resolve_diag_spec(diag_code or self.diag_code or self.code, ambiguous_allocation=ambiguous)
        self.diag_code = diag_code or ("allocation_outcome_unknown" if ambiguous else spec.diag_code)
        self.billing_impact = billing_impact or (
            "uncertain_allocation" if ambiguous else (self.billing_impact or spec.billing_impact)
        )
        self.remediation = remediation or (
            CANONICAL_DIAG_SPECS["allocation_outcome_unknown"].remediation
            if ambiguous
            else (self.remediation or spec.remediation)
        )


class CapacityError(ProviderError):
    """Colab 503 capacity / accelerator exhaustion error (eligible for fallback/retry)."""

    code = "capacity_503"
    diag_code = "capacity_exhausted"
    billing_impact = "reserved_released"
    remediation = CANONICAL_DIAG_SPECS["capacity_exhausted"].remediation
    status_code = 503
    retryable = True


class RateLimitError(ProviderError):
    """Colab 429 rate-limit error (eligible for bounded backoff retry)."""

    code = "rate_limit_429"
    diag_code = "provider_unavailable"
    billing_impact = "no_change"
    remediation = CANONICAL_DIAG_SPECS["provider_unavailable"].remediation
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


class ProviderUnavailableError(ProviderError):
    """Transient provider outage or network failure."""

    code = "provider_unavailable"
    diag_code = "provider_unavailable"
    billing_impact = "no_change"
    remediation = CANONICAL_DIAG_SPECS["provider_unavailable"].remediation
    status_code = 502
    retryable = True


class AuthError(ProviderError):
    """Colab 401/403 authentication or authorization failure (NEVER retry)."""

    code = "auth_error"
    diag_code = "auth_error"
    billing_impact = "none"
    remediation = CANONICAL_DIAG_SPECS["auth_error"].remediation
    status_code = 401
    retryable = False


class QuotaExceededError(ProviderError):
    """Personal or upstream quota limit exceeded."""

    code = "quota_exceeded"
    diag_code = "quota_exceeded"
    billing_impact = "none"
    remediation = CANONICAL_DIAG_SPECS["quota_exceeded"].remediation
    status_code = 403
    retryable = False


class ConfigError(ProviderError):
    """Invalid local/provider configuration or missing credentials (NEVER retry)."""

    code = "config_error"
    diag_code = "config_error"
    billing_impact = "none"
    remediation = CANONICAL_DIAG_SPECS["config_error"].remediation
    status_code = 400
    retryable = False


class ProviderTimeoutError(ProviderError, builtins.TimeoutError):
    """Ambiguous provider operation timeout (requires reconciliation, NOT blind retry)."""

    code = "provider_timeout"
    diag_code = "timeout_error"
    billing_impact = "no_change"
    remediation = CANONICAL_DIAG_SPECS["timeout_error"].remediation
    status_code = 504
    retryable = False


class AllocationOutcomeUnknownError(ProviderTimeoutError):
    """Allocation outcome uncertain after dispatch (highest diagnostic priority over 503)."""

    code = "allocation_outcome_unknown"
    diag_code = "allocation_outcome_unknown"
    billing_impact = "uncertain_allocation"
    remediation = CANONICAL_DIAG_SPECS["allocation_outcome_unknown"].remediation
    status_code = 504
    retryable = False

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        merged = dict(details or {})
        merged["ambiguous_allocation"] = True
        super().__init__(
            message,
            code="allocation_outcome_unknown",
            diag_code="allocation_outcome_unknown",
            billing_impact="uncertain_allocation",
            remediation=CANONICAL_DIAG_SPECS["allocation_outcome_unknown"].remediation,
            status_code=504,
            retryable=False,
            details=merged,
        )


# Alias exported for callers importing TimeoutError from providers.base
TimeoutError = ProviderTimeoutError


class TerminationError(ProviderError):
    """Provider failed to confirm runtime termination -> triggers CLEANUP_PENDING."""

    code = "termination_failed"
    diag_code = "provider_unavailable"
    billing_impact = "billing_may_continue"
    remediation = "Runtime release is unconfirmed and billing may continue. Check active runtimes and re-run stop."
    status_code = 502
    retryable = True


class NotFoundError(ProviderError):
    """Requested runtime/resource no longer exists on the provider."""

    code = "not_found"
    diag_code = "not_found"
    billing_impact = "no_change"
    remediation = CANONICAL_DIAG_SPECS["not_found"].remediation
    status_code = 404
    retryable = False


class MalformedUsageError(ProviderError):
    """Provider returned non-decimal, boolean, NaN, or malformed usage output."""

    code = "malformed_usage"
    diag_code = "malformed_usage"
    billing_impact = "no_change"
    remediation = CANONICAL_DIAG_SPECS["malformed_usage"].remediation
    status_code = 502
    retryable = True


class MalformedInventoryError(ProviderError):
    """Provider returned malformed runtime inventory JSON/table output."""

    code = "malformed_inventory"
    diag_code = "malformed_inventory"
    billing_impact = "billing_may_continue"
    remediation = CANONICAL_DIAG_SPECS["malformed_inventory"].remediation
    status_code = 502
    retryable = True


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


@runtime_checkable
class ColabFileProvider(Protocol):
    """Optional file-management protocol implemented by CliColabProvider and MockColabProvider."""

    async def list_files(
        self,
        provider_id: str,
        path: str = "/content",
        *,
        name: str | None = None,
    ) -> list[dict[str, Any]]:
        """List entries in a remote directory strictly under /content."""
        ...

    async def upload_file(
        self,
        provider_id: str,
        local_path: Any,
        remote_path: str,
        *,
        name: str | None = None,
    ) -> None:
        """Upload a local file to a remote runtime path."""
        ...

    async def download_file(
        self,
        provider_id: str,
        remote_path: str,
        local_path: Any,
        *,
        name: str | None = None,
    ) -> bytes | None:
        """Download a remote runtime file to local disk and return bytes."""
        ...

    async def delete_file(
        self,
        provider_id: str,
        remote_path: str,
        *,
        name: str | None = None,
    ) -> None:
        """Delete a remote file strictly under /content (never / or /content)."""
        ...
