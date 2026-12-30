from __future__ import annotations

import json
import math
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Shared Constants & Canonical Enums (v2.0 Contract Freeze)
# ---------------------------------------------------------------------------

MICRO_CU_SCALE: int = 1_000_000  # 1.000000 CU == 1_000_000 microCU

NON_NULLABLE_SETTINGS_FIELDS: frozenset[str] = frozenset(
    {
        "watchdog_enabled",
        "idle_minutes",
        "gpu_busy_pct",
        "auto_fallback",
        "fallback_chain",
        "auto_stop_on_drain",
        "juicer_mode",
        "theme",
        "language",
    }
)

MAX_JOB_PAYLOAD_BYTES = 65_536
MAX_JOB_TIMEOUT_SECONDS = 86_400.0

STOP_BUFFER_DEFAULT_SECONDS: int = 90
STOP_BUFFER_DISCLOSURE_EN: str = (
    "90s stop buffer is a financial risk buffer reserved for asynchronous upstream release, "
    "not a guarantee that the provider will complete release within 90 seconds."
)
STOP_BUFFER_DISCLOSURE_ZH: str = (
    "90 秒释放缓冲为上游异步释放期间的财务风险缓冲预留，并非上游必在 90 秒内完成释放的保证。"
)

AcceleratorId = Literal["T4", "L4", "A100", "G4", "H100"]
AuthMode = Literal["none", "token", "forward_auth", "plugin"]
DeploymentRole = Literal["active", "preview"]
PolicySource = Literal["core", "plugin"]
SessionStatus = Literal[
    "STARTING",
    "RUNNING",
    "STOPPING",
    "STOPPED",
    "CLEANUP_PENDING",
    "ERROR",
]
AllocationPhase = Literal["RESERVED", "DISPATCHED", "IDENTIFIED", "VERIFIED_ABSENT"]
OperationType = Literal["start", "stop", "stop_all", "revoke_owner"]
OperationStatus = Literal[
    "PENDING",
    "VERIFIED_STARTED",
    "VERIFIED_STOPPED",
    "CLEANUP_PENDING",
    "FAILED",
]
BatchJobStatus = Literal[
    "QUEUED",
    "WAITING_GPU",
    "RUNNING",
    "CANCELLING",
    "BLOCKED_QUOTA",
    "RECOVERING",
    "VERIFYING_ARTIFACT",
    "RETRYABLE",
    "RECOVERY_PENDING",
    "SUCCEEDED",
    "FAILED",
    "CANCELLED",
    "PAUSED",
]
VramFitLevel = Literal[
    "unsupported",
    "insufficient",
    "uncertain",
    "tight",
    "fits",
    "measured",
    "unknown",
]
EvidenceLevel = Literal["exact", "heuristic", "measured", "simulation"]
FallbackMode = Literal[
    "strict_non_increasing",
    "explicit_higher_cap",
    "mode_a_no_upgrade",
    "mode_b_explicit_max_rate",
]
FallbackPolicyMode = FallbackMode
QuotaSummaryWindowName = Literal["daily", "weekly", "monthly", "total"]
QuotaWindowName = Literal[
    "daily",
    "weekly",
    "monthly",
    "total",
    "period",
    "session",
    "global_daily",
    "account_balance",
    "pool_day",
    "pool_week",
    "pool_month",
    "pool_total",
]

# 10 canonical CLI diagnostic error codes (Blueprint Section 6.4 / P2-02)
DiagCode = Literal[
    "auth_error",
    "capacity_exhausted",
    "provider_unavailable",
    "allocation_outcome_unknown",
    "quota_exceeded",
    "config_error",
    "not_found",
    "malformed_usage",
    "malformed_inventory",
    "timeout_error",
]
CANONICAL_DIAG_CODES: frozenset[str] = frozenset(
    {
        "auth_error",
        "capacity_exhausted",
        "provider_unavailable",
        "allocation_outcome_unknown",
        "quota_exceeded",
        "config_error",
        "not_found",
        "malformed_usage",
        "malformed_inventory",
        "timeout_error",
    }
)

BillingImpact = Literal[
    "none",
    "no_change",
    "billing_may_continue",
    "uncertain_allocation",
    "reserved_released",
]

LoraTargetModule = Literal[
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
QuantPrecision = Literal[
    "fp32",
    "fp16",
    "bf16",
    "fp8",
    "int8",
    "nf4",
    "int4",
    "q4",
    "fp4",
    "q4_k_m",
]
ExperimentTaskType = Literal[
    "lora_finetune",
    "qlora_finetune",
    "full_finetune",
    "comfy_batch",
    "inference",
    "notebook",
    "diffusion_image",
    "diffusion_video",
    "dataset_prep",
]
DiffusionFamily = Literal["sdxl", "flux", "video", "wan21"]
DiffusionSampler = Literal[
    "ddim",
    "distilled_nfe1",
    "ddpm",
    "euler_karras",
    "flow_matching",
]

_ILLEGAL_FULL_FT_QUANTS: frozenset[str] = frozenset(
    {"nf4", "int8", "q4_k_m", "int4", "q4", "fp4"}
)
_ILLEGAL_LORA_QUANTS: frozenset[str] = frozenset({"q4_k_m"})
_MODE_A_VALUES: frozenset[str] = frozenset({"strict_non_increasing", "mode_a_no_upgrade"})
_MODE_B_VALUES: frozenset[str] = frozenset({"explicit_higher_cap", "mode_b_explicit_max_rate"})


def _cu_to_uc(value: float) -> int:
    return int((Decimal(str(value)) * MICRO_CU_SCALE).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def is_safe_relative_path(path: str | None) -> bool:
    """Validate that a redirect/admin URL is a single-leading-slash relative path."""
    if not isinstance(path, str) or not path:
        return False
    if not path.startswith("/") or path.startswith("//") or path.startswith("/\\"):
        return False
    if any(ch in path for ch in ("\\", "\x00", "\r", "\n")):
        return False
    parsed = urlparse(path)
    if parsed.scheme or parsed.netloc:
        return False
    if ".." in parsed.path.split("/"):
        return False
    return True


def _reconcile_occ_revision(
    expected_revision: int | None,
    revision: int | None,
) -> int | None:
    if expected_revision is not None and revision is not None and expected_revision != revision:
        raise ValueError(
            "expected_revision and revision must match when both are provided"
        )
    return expected_revision if expected_revision is not None else revision


def _normalize_accelerator_list(values: list[str] | None) -> list[str] | None:
    if values is None:
        return None
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in values:
        item = str(raw).strip().upper()
        if item and item not in seen:
            seen.add(item)
            normalized.append(item)
    return normalized


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


# ---------------------------------------------------------------------------
# 10-Code CLI Diagnostic & Canonical API Error Envelopes (P2-02)
# ---------------------------------------------------------------------------


class ApiErrorBody(BaseModel):
    """Structured error body preserving v1 {code, message, details} + v2 diagnostics."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False)

    code: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=1000)
    diag_code: DiagCode | None = None
    billing_impact: BillingImpact | str | None = None
    remediation: str | None = Field(default=None, max_length=1000)
    operation_id: str | None = Field(default=None, max_length=128)
    retryable: bool | None = None
    ambiguous_allocation: bool | None = None
    current: dict[str, Any] | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ApiErrorEnvelope(StrictModel):
    """Canonical API error response envelope (zero raw stderr / traceback leaks)."""

    error: ApiErrorBody
    request_id: str = ""
    diag_code: DiagCode | None = None
    billing_impact: BillingImpact | str | None = None
    remediation: str | None = Field(default=None, max_length=1000)
    operation_id: str | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def sync_diagnostic_fields(self) -> ApiErrorEnvelope:
        for field_name in ("diag_code", "billing_impact", "remediation", "operation_id"):
            top_val = getattr(self, field_name)
            nested_val = getattr(self.error, field_name)
            if top_val is not None and nested_val is not None and top_val != nested_val:
                raise ValueError(
                    f"Top-level '{field_name}' disagrees with error.{field_name}"
                )
            resolved = top_val if top_val is not None else nested_val
            setattr(self, field_name, resolved)
            setattr(self.error, field_name, resolved)
        return self


class DiagnosticErrorEnvelope(ApiErrorEnvelope):
    """Strict 10-code CLI diagnostic envelope requiring 3-part human-readable fields."""

    diag_code: DiagCode
    billing_impact: BillingImpact
    remediation: str = Field(..., min_length=1, max_length=1000)
    operation_id: str | None = Field(default=None, max_length=128)
    request_id: str = Field(default="", max_length=128)


# ---------------------------------------------------------------------------
# Canonical Async Operations (HTTP 202 + GET /api/v1/operations/{id})
# ---------------------------------------------------------------------------


class OperationResponse(StrictModel):
    """Canonical async operation state contract (P0-05 / Section 4.5)."""

    ok: bool = True
    operation_id: str = Field(..., min_length=1, max_length=128)
    op_type: OperationType = "stop"
    status: OperationStatus = "PENDING"
    session_id: str | None = Field(default=None, max_length=128)
    target_session_id: str | None = Field(default=None, max_length=128)
    owner: str | None = Field(default=None, max_length=128)
    access_revoked: bool = False
    all_confirmed_stopped: bool = False
    billing_may_continue: bool = True
    cleanup_pending: bool = False
    error_code: str | None = Field(default=None, max_length=128)
    diag_code: DiagCode | None = None
    billing_impact: BillingImpact | str | None = None
    remediation: str | None = Field(default=None, max_length=1000)
    result: dict[str, Any] = Field(default_factory=dict)
    created_at_ms: int | None = Field(default=None, ge=0)
    updated_at_ms: int | None = Field(default=None, ge=0)
    request_id: str | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def enforce_billing_honesty_invariants(self) -> OperationResponse:
        if (
            self.session_id is not None
            and self.target_session_id is not None
            and self.session_id != self.target_session_id
        ):
            raise ValueError("session_id and target_session_id must match when both are set")
        resolved_sid = self.session_id if self.session_id is not None else self.target_session_id
        self.session_id = resolved_sid
        self.target_session_id = resolved_sid

        if self.status == "CLEANUP_PENDING":
            if not self.billing_may_continue:
                raise ValueError(
                    "CLEANUP_PENDING operations must set billing_may_continue=True"
                )
            if self.all_confirmed_stopped:
                raise ValueError(
                    "CLEANUP_PENDING operations cannot claim all_confirmed_stopped=True"
                )
            self.cleanup_pending = True
        elif self.status == "PENDING" and self.op_type in {
            "stop",
            "stop_all",
            "revoke_owner",
        }:
            if self.all_confirmed_stopped:
                raise ValueError(
                    "PENDING stop/revoke operations cannot claim all_confirmed_stopped=True"
                )
        elif self.status == "VERIFIED_STOPPED":
            if self.all_confirmed_stopped and self.billing_may_continue:
                raise ValueError(
                    "VERIFIED_STOPPED with all_confirmed_stopped=True must set billing_may_continue=False"
                )
        return self


class OperationListResponse(StrictModel):
    items: list[OperationResponse] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Quotas & Personal-Only Windowed DTOs (Section 2.2, 2.3, 4.1, 4.2)
# ---------------------------------------------------------------------------


class QuotaWindowUsage(StrictModel):
    """Usage and reservation breakdown for a single quota time window."""

    window: QuotaSummaryWindowName | Literal["period"]
    cap_cu: float | None = Field(default=None, ge=0)
    used_cu: float = Field(default=0.0, ge=0)
    reserved_cu: float = Field(default=0.0, ge=0)
    remaining_cu: float | None = Field(default=None, ge=0)
    cap_uc: int | None = Field(default=None, ge=0)
    used_uc: int | None = Field(default=None, ge=0)
    reserved_uc: int | None = Field(default=None, ge=0)
    remaining_uc: int | None = Field(default=None, ge=0)
    window_start_ms: int | None = Field(default=None, ge=0)
    window_end_ms: int | None = Field(default=None, ge=0)


class MemberQuotaSummary(StrictModel):
    """Personal-only quota summary (STRICTLY strips global account balance & usage)."""

    plan_name: str = Field(default="learner", min_length=1, max_length=64)
    compute_enabled: bool = False
    daily_cap_cu: float | None = Field(default=0.0, ge=0)
    daily_used_cu: float = Field(default=0.0, ge=0)
    weekly_cap_cu: float | None = Field(default=None, ge=0)
    weekly_used_cu: float = Field(default=0.0, ge=0)
    monthly_cap_cu: float | None = Field(default=None, ge=0)
    monthly_used_cu: float = Field(default=0.0, ge=0)
    total_cap_cu: float | None = Field(default=None, ge=0)
    total_used_cu: float = Field(default=0.0, ge=0)
    period_cap_cu: float | None = Field(default=0.0, ge=0)
    period_used_cu: float = Field(default=0.0, ge=0)
    session_cap_cu: float | None = Field(default=0.0, ge=0)
    reserved_cu: float = Field(default=0.0, ge=0)
    stop_buffer_reserved_cu: float = Field(default=0.0, ge=0)
    available_to_commit_cu: float = Field(default=0.0, ge=0)
    binding_window: QuotaWindowName | None = None
    windows: dict[QuotaSummaryWindowName, QuotaWindowUsage] | None = None
    allowed_accelerators: list[str] = Field(default_factory=list)
    max_concurrent_sessions: int = Field(default=1, ge=0)
    max_idle_minutes: int | None = Field(default=None, ge=1, le=720)
    max_runtime_minutes: int | None = Field(default=None, ge=5, le=1440)
    expires_at_ms: int | None = Field(default=None, ge=0)
    access_epoch: int = Field(default=1, ge=1)
    source_revision: int = Field(default=1, ge=1)
    revision: int = Field(default=1, ge=1)

    @field_validator("allowed_accelerators")
    @classmethod
    def normalize_accelerators(cls, value: list[str]) -> list[str]:
        return _normalize_accelerator_list(value) or []


class PersonalQuotaResponse(StrictModel):
    """Non-admin personal quota DTO (ZERO global balance, global usage, or derived hours)."""

    owner: str = Field(..., min_length=1, max_length=128)
    quota: MemberQuotaSummary
    active_sessions_count: int = Field(default=0, ge=0)
    active_reserved_cu: float = Field(default=0.0, ge=0)
    uncertain_exposure_cu: float = Field(default=0.0, ge=0)
    updated_at_ms: int | None = Field(default=None, ge=0)


class QuotaPolicyUpdateRequest(StrictModel):
    """OCC-protected member quota update payload (missing expected_revision -> HTTP 428)."""

    expected_revision: int | None = Field(default=None, ge=0)
    revision: int | None = Field(default=None, ge=0)
    compute_enabled: bool | None = None
    plan_name: str | None = Field(default=None, min_length=1, max_length=64)
    daily_cu_cap: float | None = Field(default=None, ge=0, le=100_000)
    weekly_cu_cap: float | None = Field(default=None, ge=0, le=100_000)
    monthly_cu_cap: float | None = Field(default=None, ge=0, le=100_000)
    total_cu_cap: float | None = Field(default=None, ge=0, le=1_000_000)
    period_cu_cap: float | None = Field(default=None, ge=0, le=100_000)
    session_cu_cap: float | None = Field(default=None, ge=0, le=100_000)
    allowed_accelerators: list[str] | None = None
    max_concurrent_sessions: int | None = Field(default=None, ge=0, le=16)
    max_idle_minutes: int | None = Field(default=None, ge=1, le=720)
    max_runtime_minutes: int | None = Field(default=None, ge=5, le=1440)
    expires_at_ms: int | None = Field(default=None, ge=0)
    unfreeze: bool = False
    reason: str | None = Field(default=None, max_length=500)

    @field_validator("allowed_accelerators")
    @classmethod
    def normalize_accelerators(cls, value: list[str] | None) -> list[str] | None:
        return _normalize_accelerator_list(value)

    @model_validator(mode="after")
    def validate_occ_revisions(self) -> QuotaPolicyUpdateRequest:
        _reconcile_occ_revision(self.expected_revision, self.revision)
        return self

    def resolved_expected_revision(self) -> int | None:
        return _reconcile_occ_revision(self.expected_revision, self.revision)


class QuotaProjectionRequest(StrictModel):
    """Anti-replay policy projection payload synced into core user_quotas (Section 2.3)."""

    owner: str = Field(..., min_length=1, max_length=128)
    compute_enabled: bool
    plan_name: str = Field(default="learner", min_length=1, max_length=64)
    daily_cu_cap_uc: int | None = Field(default=0, ge=0)
    period_cu_cap_uc: int | None = Field(default=0, ge=0)
    session_cu_cap_uc: int | None = Field(default=0, ge=0)
    allowed_accelerators: list[str] = Field(default_factory=list)
    max_concurrent_sessions: int = Field(default=1, ge=0, le=16)
    max_idle_minutes: int | None = Field(default=None, ge=1, le=720)
    max_runtime_minutes: int | None = Field(default=None, ge=5, le=1440)
    expires_at_ms: int | None = Field(default=None, ge=0)
    access_epoch: int = Field(..., ge=1)
    source_revision: int = Field(..., ge=1)
    policy_payload_hash: str = Field(..., min_length=16, max_length=128)
    unfreeze: bool = False
    actor: str = Field(default="plugin", min_length=1, max_length=128)
    reason: str | None = Field(default=None, max_length=500)

    @field_validator("allowed_accelerators")
    @classmethod
    def normalize_accelerators(cls, value: list[str]) -> list[str]:
        return _normalize_accelerator_list(value) or []


class QuotaAuditEntry(StrictModel):
    id: int = Field(..., ge=1)
    owner: str
    actor: str
    action: str
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None
    reason: str | None = None
    created_at_ms: int = Field(..., ge=0)


class QuotaLedgerRow(StrictModel):
    """Single row projected from read-only VIEW member_usage_ledger."""

    owner: str
    provider_scope: str
    session_id: str | None = None
    sampled_at: int | str
    source: str
    external_unmanaged: bool = False
    consumed_cu: float = Field(..., ge=0)
    consumed_uc: int = Field(..., ge=0)


# ---------------------------------------------------------------------------
# Auth & Identity Projection (PII-Minimal, Section 2.1, 2.2, 6.2)
# ---------------------------------------------------------------------------


class LoginRequest(StrictModel):
    token: str = Field(..., min_length=1)


class AuthCapabilities(StrictModel):
    use_compute: bool = False
    stop_all_gpu: bool = False
    manage_settings: bool = False
    manage_members: bool = False
    view_global_usage: bool = False


class AuthUser(StrictModel):
    """PII-minimal user projection for /api/v1/auth/me and /api/v1/state['user'].

    StrictModel (extra='forbid') guarantees email and raw metadata are never serialized.
    """

    id: str = Field(..., min_length=1, max_length=128)
    display_name: str | None = Field(default=None, max_length=128)
    roles: list[str] = Field(default_factory=lambda: ["user"])
    mode: AuthMode = "none"
    can_logout: bool = False
    login_url: str | None = Field(default=None, max_length=512)
    admin_url: str | None = Field(default=None, max_length=512)
    account_url: str | None = Field(default=None, max_length=512)
    pending_admin_count: int | None = Field(default=None, ge=0)
    capabilities: AuthCapabilities = Field(default_factory=AuthCapabilities)
    quota: MemberQuotaSummary | None = None

    def is_admin(self) -> bool:
        return "admin" in self.roles or "owner" in self.roles

    @model_validator(mode="after")
    def enforce_safe_admin_boundaries(self) -> AuthUser:
        if self.admin_url is not None:
            if not self.is_admin():
                raise ValueError("admin_url may only be populated for admin/owner roles")
            if not is_safe_relative_path(self.admin_url):
                raise ValueError("admin_url must be a safe relative path starting with '/'")
        if self.pending_admin_count is not None and not self.is_admin():
            raise ValueError(
                "pending_admin_count may only be populated for admin/owner roles"
            )
        if self.account_url is not None and not is_safe_relative_path(self.account_url):
            raise ValueError("account_url must be a safe relative path starting with '/'")
        return self

    def to_public_dict(self, *, omit_none_optional: bool = False) -> dict[str, Any]:
        """Serialize AuthUser with optional omit-when-none compatibility for v1/v2 callers."""
        data = self.model_dump()
        if omit_none_optional:
            for opt_key in (
                "display_name",
                "admin_url",
                "account_url",
                "pending_admin_count",
                "quota",
            ):
                if data.get(opt_key) is None:
                    data.pop(opt_key, None)
        return data


class LogoutResult(StrictModel):
    """Unified structured logout result shared by /api/v1/auth/logout and /auth/logout."""

    ok: bool = True
    session_revoked: bool = True
    revoked_jti: str | None = Field(default=None, max_length=256)
    redirect_url: str | None = Field(default=None, max_length=512)
    login_url: str | None = Field(default=None, max_length=512)
    federated_supported: bool = False

    @field_validator("redirect_url")
    @classmethod
    def validate_redirect_url(cls, value: str | None) -> str | None:
        if value is not None and not is_safe_relative_path(value):
            raise ValueError(
                "redirect_url must be a safe relative path starting with a single '/'"
            )
        return value


# ---------------------------------------------------------------------------
# Launch Quote & GPU Sessions Lifecycle (Section 4.2, 4.5)
# ---------------------------------------------------------------------------


class LaunchQuoteRequest(StrictModel):
    """0-CU pre-launch consumption receipt & admissibility preview request."""

    accelerator: str = Field(default="L4", min_length=1, max_length=32)
    duration_minutes: int | None = Field(default=15, ge=5, le=1440)
    cu_cap: float | None = Field(default=None, gt=0, le=10000)
    auto_fallback: bool | None = None
    fallback_chain: list[str] | None = None
    allow_higher_cost_fallback: bool = False
    max_rate_per_hour: float | None = Field(default=None, gt=0, le=1000)
    min_vram_gb: int | None = Field(default=None, ge=0, le=512)
    require_bf16: bool = False

    @model_validator(mode="after")
    def validate_mode_b_explicit_cap(self) -> LaunchQuoteRequest:
        if self.allow_higher_cost_fallback and self.max_rate_per_hour is None:
            raise ValueError(
                "Mode B (allow_higher_cost_fallback=True) requires explicit max_rate_per_hour"
            )
        return self


class LaunchQuote(StrictModel):
    """Standardized 0-CU launch quote separating run budget, 90s risk buffer, and Mode A/B cap."""

    quote_id: str | None = Field(default=None, max_length=128)
    mock_mode: bool = False
    accelerator: str = Field(..., min_length=1, max_length=32)
    rate_per_hour: float = Field(..., ge=0)
    duration_minutes: int | None = Field(default=None, ge=1, le=1440)
    run_budget_cu: float = Field(..., ge=0)
    run_budget_uc: int | None = Field(default=None, ge=0)
    is_rolling_unbounded: bool = False
    stop_buffer_seconds: int = Field(default=STOP_BUFFER_DEFAULT_SECONDS, ge=0, le=600)
    stop_buffer_cu: float = Field(..., ge=0)
    stop_buffer_uc: int | None = Field(default=None, ge=0)
    stop_buffer_is_guarantee: Literal[False] = False
    stop_buffer_disclosure: str = STOP_BUFFER_DISCLOSURE_EN
    total_reservation_cu: float | None = Field(default=None, ge=0)
    total_reserved_cu: float | None = Field(default=None, ge=0)
    total_reserved_uc: int | None = Field(default=None, ge=0)
    max_case_total_reservation_cu: float | None = Field(default=None, ge=0)
    max_case_total_reserved_uc: int | None = Field(default=None, ge=0)
    estimated_actual_cu: float | None = Field(default=None, ge=0)
    fallback_mode: FallbackMode = "strict_non_increasing"
    allow_higher_cost_fallback: bool = False
    max_rate_per_hour: float | None = Field(default=None, ge=0)
    candidate_chain: list[str] = Field(default_factory=list)
    quota_ok: bool = True
    admissible: bool = True
    blocking_code: str | None = Field(default=None, max_length=128)
    blocking_reason: str | None = Field(default=None, max_length=500)
    denial_code: str | None = Field(default=None, max_length=128)
    denial_reason: str | None = Field(default=None, max_length=500)
    binding_window: QuotaWindowName | None = None
    available_to_commit_cu: float | None = Field(default=None, ge=0)
    vram_fit: VramFitLevel | None = None
    expected_access_epoch: int | None = Field(default=None, ge=1)
    expected_quota_revision: int | None = Field(default=None, ge=0)
    generated_at_ms: int | None = Field(default=None, ge=0)
    expires_at_ms: int | None = Field(default=None, ge=0)
    quote_expires_at_ms: int | None = Field(default=None, ge=0)

    @field_validator("candidate_chain")
    @classmethod
    def normalize_candidates(cls, value: list[str]) -> list[str]:
        return _normalize_accelerator_list(value) or []

    @model_validator(mode="after")
    def validate_quote_invariants(self) -> LaunchQuote:
        # Derive exact microCU fields when omitted and verify exact integer conservation.
        if self.run_budget_uc is None:
            self.run_budget_uc = _cu_to_uc(self.run_budget_cu)
        if self.stop_buffer_uc is None:
            self.stop_buffer_uc = _cu_to_uc(self.stop_buffer_cu)
        expected_total_uc = self.run_budget_uc + self.stop_buffer_uc
        if self.total_reserved_uc is None:
            self.total_reserved_uc = expected_total_uc
        elif self.total_reserved_uc != expected_total_uc:
            raise ValueError(
                "total_reserved_uc must exactly equal run_budget_uc + stop_buffer_uc"
            )

        # Synchronize total_reservation_cu (frontend types.ts) and total_reserved_cu.
        if (
            self.total_reservation_cu is not None
            and self.total_reserved_cu is not None
            and abs(self.total_reservation_cu - self.total_reserved_cu) > 1e-6
        ):
            raise ValueError(
                "total_reservation_cu and total_reserved_cu must match when both are provided"
            )
        resolved_total_cu = (
            self.total_reservation_cu
            if self.total_reservation_cu is not None
            else (
                self.total_reserved_cu
                if self.total_reserved_cu is not None
                else float(Decimal(expected_total_uc) / Decimal(MICRO_CU_SCALE))
            )
        )
        self.total_reservation_cu = resolved_total_cu
        self.total_reserved_cu = resolved_total_cu

        # Synchronize quota_ok / admissible and blocking_* / denial_*.
        if "quota_ok" in self.model_fields_set and "admissible" in self.model_fields_set:
            if self.quota_ok != self.admissible:
                raise ValueError("quota_ok and admissible must agree when both are set")
        elif "quota_ok" in self.model_fields_set:
            self.admissible = self.quota_ok
        elif "admissible" in self.model_fields_set:
            self.quota_ok = self.admissible

        resolved_code = (
            self.blocking_code if self.blocking_code is not None else self.denial_code
        )
        resolved_reason = (
            self.blocking_reason if self.blocking_reason is not None else self.denial_reason
        )
        self.blocking_code = resolved_code
        self.denial_code = resolved_code
        self.blocking_reason = resolved_reason
        self.denial_reason = resolved_reason

        # Enforce Mode A (strict non-escalating) vs Mode B (explicit higher rate cap).
        if self.fallback_mode in _MODE_A_VALUES:
            if self.allow_higher_cost_fallback:
                raise ValueError(
                    f"Mode A ({self.fallback_mode}) requires allow_higher_cost_fallback=False"
                )
            if self.max_rate_per_hour is None:
                self.max_rate_per_hour = self.rate_per_hour
            elif self.max_rate_per_hour > self.rate_per_hour + 1e-9:
                raise ValueError(
                    "Mode A forbids max_rate_per_hour exceeding requested rate_per_hour"
                )
        elif self.fallback_mode in _MODE_B_VALUES:
            if not self.allow_higher_cost_fallback:
                raise ValueError(
                    f"Mode B ({self.fallback_mode}) requires allow_higher_cost_fallback=True"
                )
            if (
                self.max_rate_per_hour is None
                or self.max_rate_per_hour <= 0
                or self.max_rate_per_hour + 1e-9 < self.rate_per_hour
            ):
                raise ValueError(
                    "Mode B requires explicit max_rate_per_hour >= rate_per_hour"
                )
        return self


class GpuStartRequest(StrictModel):
    accelerator: str = Field(default="L4", min_length=1, max_length=32)
    session_name: str = Field(
        default="main", min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9._-]+$"
    )
    high_mem: bool = False
    auto_fallback: bool | None = None
    fallback_chain: list[str] | None = None
    min_vram_gb: int | None = Field(default=None, ge=0, le=512)
    require_bf16: bool = False
    allow_scheduler: bool = False
    cu_cap: float | None = Field(default=None, gt=0, le=10000)
    expected_mock_mode: bool | None = None
    expected_instance_id: str | None = Field(default=None, max_length=128)
    confirmed: bool = False
    # v2 Mode A/B 503 fallback, duration preset, and quote/policy binding fields
    allow_higher_cost_fallback: bool = False
    max_rate_per_hour: float | None = Field(default=None, gt=0, le=1000)
    duration_minutes: int | None = Field(default=None, ge=5, le=1440)
    quote_id: str | None = Field(default=None, max_length=128)
    expected_access_epoch: int | None = Field(default=None, ge=1)
    expected_quota_revision: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_mode_b_fallback(self) -> GpuStartRequest:
        if self.allow_higher_cost_fallback and self.max_rate_per_hour is None:
            raise ValueError(
                "allow_higher_cost_fallback=True requires explicit max_rate_per_hour"
            )
        return self


GpuStartPayloadV2 = GpuStartRequest


class GpuStopRequest(StrictModel):
    session_id: str | None = Field(default=None, max_length=128)
    session_name: str | None = Field(default=None, max_length=64)
    expected_generation: int | None = Field(default=None, ge=0)
    reason: str | None = Field(default=None, max_length=128)


class GpuStopAllRequest(StrictModel):
    confirmed: bool = False
    reason: str | None = Field(default=None, max_length=128)


class ReconcileAbsentRequest(StrictModel):
    confirmed: bool = False


class EmergencyLockClearRequest(StrictModel):
    expected_lock_revision: int = Field(..., ge=0)
    reason: str | None = Field(default=None, max_length=128)


class TunnelRestartRequest(StrictModel):
    session_id: str | None = Field(default=None, max_length=128)
    session_name: str = Field(
        default="main", min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9._-]+$"
    )


class ExecPresetRequest(StrictModel):
    session_id: str | None = Field(default=None, max_length=128)
    session_name: str = Field(
        default="main", min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9._-]+$"
    )
    preset: Literal["nvidia-smi", "llama-log", "comfy-log", "webui-log", "disk-usage"]


# ---------------------------------------------------------------------------
# Accelerator Catalog, ExperimentSpec & Recipe Compile (Section 5.1 - 5.5)
# ---------------------------------------------------------------------------


class AcceleratorSpecDto(StrictModel):
    """Canonical GPU spec DTO (tflops_fp16 is Optional[float] for G4 -> null)."""

    id: str = Field(..., min_length=1, max_length=32)
    name: str = Field(..., min_length=1, max_length=128)
    vram_gb: int = Field(..., ge=1)
    usable_vram_gb: float | None = Field(default=None, gt=0)
    usable_vram_gib: float | None = Field(default=None, gt=0)
    rate_per_hour: float = Field(..., ge=0)
    tier: str = Field(..., min_length=1, max_length=64)
    tier_zh: str | None = Field(default=None, max_length=64)
    tflops_fp16: float | None = Field(default=None, gt=0)
    supports_bf16: bool = True
    supports_high_mem: bool = True
    arch: str | None = Field(default=None, max_length=64)


class LoraLayerSpec(StrictModel):
    """Single heterogeneous LoRA projection group for exact double-sum parameter math."""

    module: str = Field(..., min_length=1, max_length=64)
    d_in: int = Field(..., ge=1, le=262_144)
    d_out: int = Field(..., ge=1, le=262_144)
    rank: int = Field(..., ge=1, le=1024)
    num_layers: int = Field(default=1, ge=1, le=256)


class ExperimentSpec(StrictModel):
    """Unified 0-CU experiment specification propagated losslessly from Learn -> Compile -> CLI."""

    model_id: str = Field(
        default="Qwen/Qwen2.5-7B-Instruct", min_length=1, max_length=256
    )
    task_type: ExperimentTaskType = "lora_finetune"
    params_b: float | None = Field(default=None, gt=0, le=1000)
    num_layers: int | None = Field(default=None, ge=1, le=256)
    hidden_size: int | None = Field(default=None, ge=64, le=65_536)
    kv_dim: int | None = Field(default=None, ge=16, le=65_536)
    intermediate_size: int | None = Field(default=None, ge=64, le=262_144)
    num_kv_heads: int | None = Field(default=None, ge=1, le=256)
    head_dim: int | None = Field(default=None, ge=16, le=1024)

    # Heterogeneous LoRA / rsLoRA / Quant / Sequence hyperparameters
    lora_rank: int = Field(default=16, ge=0, le=512)
    lora_alpha: float = Field(default=32.0, gt=0, le=4096)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    rs_lora: bool = False
    target_modules: list[LoraTargetModule] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    layer_specs: list[LoraLayerSpec] | None = None
    quant: QuantPrecision = "nf4"
    seq_len: int = Field(default=2048, ge=128, le=131_072)
    batch_size: int = Field(default=2, ge=1, le=256)
    gradient_accumulation_steps: int = Field(default=4, ge=1, le=1024)
    learning_rate: float = Field(default=2e-4, gt=0, le=1.0)
    num_epochs: float = Field(default=3.0, gt=0, le=100.0)
    use_cache: bool | None = None

    # Diffusion scheduling hyperparameters (Section 5.3)
    diffusion_family: DiffusionFamily | None = None
    diffusion_model_family: DiffusionFamily | None = None
    diffusion_sampler: DiffusionSampler | None = None
    diffusion_steps: int | None = Field(default=None, ge=1, le=60)
    diffusion_cfg: float | None = Field(default=None, ge=1.0, le=16.0)
    diffusion_eta: float | None = Field(default=0.0, ge=0.0, le=1.0)
    diffusion_width: int | None = Field(default=None, ge=64, le=4096)
    diffusion_height: int | None = Field(default=None, ge=64, le=4096)
    diffusion_frames: int | None = Field(default=None, ge=1, le=256)
    diffusion_seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    nfe_one_distilled: bool = False

    # Immutable dataset snapshot binding (Section 5.4)
    dataset_id: str | None = Field(default=None, max_length=128)
    dataset_sha256: str | None = Field(default=None, min_length=1, max_length=128)
    dataset_format: Literal["alpaca", "sharegpt", "jsonl"] | None = None

    # Optional launch / hardware preferences
    accelerator_pref: str | None = Field(default=None, min_length=1, max_length=32)
    recommended_accelerator: str | None = Field(default=None, min_length=1, max_length=32)
    duration_minutes: int | None = Field(default=None, ge=5, le=1440)
    allow_higher_cost_fallback: bool = False
    max_rate_per_hour: float | None = Field(default=None, gt=0, le=1000)

    @field_validator("target_modules")
    @classmethod
    def deduplicate_target_modules(
        cls, value: list[LoraTargetModule]
    ) -> list[LoraTargetModule]:
        seen: set[str] = set()
        deduped: list[LoraTargetModule] = []
        for mod in value:
            if mod not in seen:
                seen.add(mod)
                deduped.append(mod)
        return deduped

    @model_validator(mode="after")
    def validate_physical_constraints(self) -> ExperimentSpec:
        # Synchronize alias fields with frontend types.ts.
        if (
            self.diffusion_family is not None
            and self.diffusion_model_family is not None
            and self.diffusion_family != self.diffusion_model_family
        ):
            raise ValueError(
                "diffusion_family and diffusion_model_family must match when both are provided"
            )
        resolved_family = (
            self.diffusion_family
            if self.diffusion_family is not None
            else self.diffusion_model_family
        )
        self.diffusion_family = resolved_family
        self.diffusion_model_family = resolved_family

        if self.accelerator_pref is None and self.recommended_accelerator is not None:
            self.accelerator_pref = self.recommended_accelerator
        elif self.recommended_accelerator is None and self.accelerator_pref is not None:
            self.recommended_accelerator = self.accelerator_pref

        if self.task_type == "full_finetune" and self.quant in _ILLEGAL_FULL_FT_QUANTS:
            raise ValueError(
                f"Quantization '{self.quant}' is not supported for full_finetune"
            )
        if self.task_type in {"lora_finetune", "qlora_finetune"}:
            if self.quant in _ILLEGAL_LORA_QUANTS:
                raise ValueError(
                    f"Quantization '{self.quant}' is not supported for LoRA fine-tuning"
                )
            if self.lora_rank < 1 and not self.layer_specs:
                raise ValueError(
                    "LoRA fine-tuning requires lora_rank >= 1 or explicit layer_specs"
                )
            if not self.target_modules and not self.layer_specs:
                raise ValueError(
                    "LoRA fine-tuning requires at least one target_module or layer_specs"
                )
        if self.diffusion_steps is not None:
            if self.diffusion_steps in {2, 3}:
                raise ValueError(
                    "diffusion_steps must be 1 (distilled NFE=1 preset) or within 4..60"
                )
            if (
                self.diffusion_steps == 1
                and not self.nfe_one_distilled
                and self.diffusion_sampler not in (None, "distilled_nfe1")
            ):
                raise ValueError(
                    "diffusion_steps=1 is only valid with nfe_one_distilled=True or diffusion_sampler='distilled_nfe1'"
                )
        if (
            (self.nfe_one_distilled or self.diffusion_sampler == "distilled_nfe1")
            and self.diffusion_cfg is not None
            and self.diffusion_cfg > 1.0
        ):
            raise ValueError(
                "Distilled NFE=1 preset requires diffusion_cfg == 1.0 (CFG > 1.0 doubles NFE)"
            )
        if self.allow_higher_cost_fallback and self.max_rate_per_hour is None:
            raise ValueError(
                "allow_higher_cost_fallback=True requires explicit max_rate_per_hour"
            )
        return self


class JobPayloadV2(BaseModel):
    """Typed v2 job payload carrying full Learn/Compile hyperparameters (extra keys allowed)."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False)

    model: str | None = Field(default=None, max_length=256)
    model_id: str | None = Field(default=None, max_length=256)
    task_type: ExperimentTaskType | None = None
    lora_rank: int | None = Field(default=None, ge=0, le=1024)
    lora_alpha: float | None = Field(default=None, gt=0, le=4096)
    lora_dropout: float | None = Field(default=None, ge=0.0, lt=1.0)
    rs_lora: bool | None = None
    target_modules: list[LoraTargetModule] | None = None
    quant: QuantPrecision | None = None
    seq_len: int | None = Field(default=None, ge=128, le=131_072)
    batch_size: int | None = Field(default=None, ge=1, le=256)
    gradient_accumulation_steps: int | None = Field(default=None, ge=1, le=1024)
    learning_rate: float | None = Field(default=None, gt=0, le=1.0)
    epochs: float | None = Field(default=None, gt=0, le=100.0)
    num_epochs: float | None = Field(default=None, gt=0, le=100.0)
    use_cache: bool | None = None
    diffusion_family: DiffusionFamily | None = None
    diffusion_sampler: DiffusionSampler | None = None
    diffusion_steps: int | None = Field(default=None, ge=1, le=60)
    diffusion_cfg: float | None = Field(default=None, ge=1.0, le=16.0)
    diffusion_eta: float | None = Field(default=None, ge=0.0, le=1.0)
    diffusion_frames: int | None = Field(default=None, ge=1, le=256)
    dataset_snapshot_sha256: str | None = Field(default=None, max_length=128)
    llamafactory_yaml: str | None = None
    comfy_workflow: dict[str, Any] | None = None
    timeout_s: float | None = Field(default=None, ge=1.0, le=MAX_JOB_TIMEOUT_SECONDS)


JobPayload = JobPayloadV2


class GpuCompatEntryV2(StrictModel):
    id: str
    name: str
    vram_gb: float = Field(..., ge=0)
    usable_vram_gb: float | None = Field(default=None, ge=0)
    usable_vram_gib: float | None = Field(default=None, ge=0)
    rate_per_hour: float = Field(..., ge=0)
    tflops_fp16: float | None = Field(default=None, gt=0)
    supports_bf16: bool = True
    supports_fp8: bool | None = None
    status: VramFitLevel
    headroom_gb: float
    comfort_margin_gb: float | None = Field(default=None, ge=0)
    allowed_by_quota: bool = True
    reason: str | None = None
    note: str | None = None


class VramBreakdownDto(StrictModel):
    weights_gib: float = Field(..., ge=0)
    kv_cache_gib: float = Field(..., ge=0)
    gradients_gib: float = Field(..., ge=0)
    optimizer_gib: float = Field(..., ge=0)
    activations_gib: float = Field(..., ge=0)
    total_gib: float = Field(..., ge=0)
    kv_cache_bytes: int | None = Field(default=None, ge=0)
    weights_evidence: EvidenceLevel = "heuristic"
    kv_evidence: EvidenceLevel = "exact"
    evidence_level: EvidenceLevel = "heuristic"
    training_kv_disabled_note: str | None = None
    gpu_compat: list[GpuCompatEntryV2] = Field(default_factory=list)
    recommended_gpu: str | None = None


class VramEstimateResponseV2(VramBreakdownDto):
    """Dual v1 (_gb) and v2 (_gib) VRAM response matching frontend VramEstimateResponseV2."""

    weights_gb: float = Field(..., ge=0)
    kv_cache_gb: float = Field(..., ge=0)
    gradients_gb: float = Field(..., ge=0)
    optimizer_gb: float = Field(..., ge=0)
    activations_gb: float = Field(..., ge=0)
    total_gb: float = Field(..., ge=0)


class LoraSummaryDto(StrictModel):
    trainable_params: int = Field(..., ge=0)
    target_layer_params: int = Field(..., ge=0)
    total_model_params: int | None = Field(default=None, ge=1)
    pct_of_target_layers: float = Field(..., ge=0)
    pct_of_total_model: float | None = Field(default=None, ge=0)
    adapter_bf16_bytes: int = Field(..., ge=0)
    adapter_bf16_mib: float = Field(..., ge=0)
    scaling_factor: float = Field(..., gt=0)
    rs_lora: bool = False
    evidence_level: EvidenceLevel = "exact"


class RecipeCompileRequest(StrictModel):
    """0-CU authoritative compile request (POST /api/v1/recipes/compile)."""

    spec: ExperimentSpec
    target: Literal["llama_factory", "comfyui", "marimo", "queue_job", "all"] = "all"
    accelerator: str | None = Field(default=None, min_length=1, max_length=32)
    duration_minutes: int | None = Field(default=None, ge=5, le=1440)
    cu_cap: float | None = Field(default=None, gt=0, le=10000)
    allow_higher_cost_fallback: bool = False
    max_rate_per_hour: float | None = Field(default=None, gt=0, le=1000)

    @model_validator(mode="after")
    def validate_compile_mode_b(self) -> RecipeCompileRequest:
        if self.allow_higher_cost_fallback and self.max_rate_per_hour is None:
            raise ValueError(
                "allow_higher_cost_fallback=True requires explicit max_rate_per_hour"
            )
        return self


class RecipeCompileResponse(StrictModel):
    """0-CU compiled experiment outputs, VRAM gate, launch quote, and job payload."""

    ok: bool = True
    zero_cu_verified: Literal[True] = True
    spec: ExperimentSpec
    task_type: ExperimentTaskType = "lora_finetune"
    quote: LaunchQuote | None = None
    launch_quote: LaunchQuote | None = None
    vram_estimate: VramEstimateResponseV2 | None = None
    vram: VramBreakdownDto | None = None
    lora: LoraSummaryDto | None = None
    recommended_accelerator: str | None = None
    job_type: Literal["lora_finetune", "comfy_batch", "hf_download", "custom_python"] | None = None
    queue_eligible: bool = True
    blocking_reason: str | None = None
    job_payload: dict[str, Any] = Field(default_factory=dict)
    llama_factory_yaml: str | None = None
    comfy_preset: dict[str, Any] | None = None
    comfyui_preset: dict[str, Any] | None = None
    marimo_query: str | None = None
    marimo_query_params: dict[str, str | int | float | bool] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def synchronize_compile_fields(self) -> RecipeCompileResponse:
        if self.quote is None and self.launch_quote is None:
            raise ValueError("RecipeCompileResponse requires quote (or launch_quote)")
        resolved_quote = self.quote if self.quote is not None else self.launch_quote
        self.quote = resolved_quote
        self.launch_quote = resolved_quote

        if self.vram is None and self.vram_estimate is not None:
            self.vram = self.vram_estimate

        resolved_comfy = (
            self.comfy_preset if self.comfy_preset is not None else self.comfyui_preset
        )
        self.comfy_preset = resolved_comfy
        self.comfyui_preset = resolved_comfy
        return self


# ---------------------------------------------------------------------------
# Recipes (Tool Launchpad)
# ---------------------------------------------------------------------------


class RecipeLaunchRequest(StrictModel):
    session_id: str | None = Field(default=None, max_length=128)
    session_name: str = Field(
        default="main", min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9._-]+$"
    )
    confirmed: bool = False


# ---------------------------------------------------------------------------
# Batch Jobs (Overnight Queue)
# ---------------------------------------------------------------------------


class JobCreateRequest(StrictModel):
    name: str = Field(..., min_length=1, max_length=120)
    job_type: Literal["lora_finetune", "comfy_batch", "hf_download", "custom_python"]
    accelerator_pref: str = Field(default="L4", min_length=1, max_length=32)
    dataset_id: str | None = None
    expected_dataset_sha256: str | None = Field(default=None, min_length=1, max_length=128)
    priority: int = Field(default=50, ge=0, le=1000)
    max_retries: int = Field(default=1, ge=0, le=5)
    estimated_cu: float | None = Field(default=None, ge=0, le=10000)
    payload: dict[str, Any] = Field(default_factory=dict)
    experiment_spec: ExperimentSpec | None = None

    @field_validator("payload")
    @classmethod
    def validate_payload_bounds(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            encoded = json.dumps(value, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Job payload must be finite JSON: {exc}") from exc
        if len(encoded) > MAX_JOB_PAYLOAD_BYTES:
            raise ValueError(
                f"Job payload exceeds maximum allowed size ({MAX_JOB_PAYLOAD_BYTES} bytes)"
            )
        if "timeout_s" in value and value["timeout_s"] is not None:
            raw_timeout = value["timeout_s"]
            if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)):
                raise ValueError("payload.timeout_s must be a finite number")
            t_val = float(raw_timeout)
            if not math.isfinite(t_val) or t_val < 1.0 or t_val > MAX_JOB_TIMEOUT_SECONDS:
                raise ValueError(
                    f"payload.timeout_s must be between 1 and {int(MAX_JOB_TIMEOUT_SECONDS)} seconds"
                )
        return value


class JobPatchRequest(StrictModel):
    priority: int | None = Field(default=None, ge=0, le=1000)
    name: str | None = Field(default=None, min_length=1, max_length=120)
    accelerator_pref: str | None = Field(default=None, min_length=1, max_length=32)
    expected_revision: int | None = Field(default=None, ge=0)
    revision: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_occ_revisions(self) -> JobPatchRequest:
        _reconcile_occ_revision(self.expected_revision, self.revision)
        return self

    def resolved_expected_revision(self) -> int | None:
        return _reconcile_occ_revision(self.expected_revision, self.revision)


class JobControlRequest(StrictModel):
    action: Literal["pause", "resume", "drain_now", "toggle_auto_stop", "set_auto_stop"]
    auto_stop_on_drain: bool | None = None
    paused: bool | None = None
    expected_revision: int | None = Field(default=None, ge=0)
    revision: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_occ_revisions(self) -> JobControlRequest:
        _reconcile_occ_revision(self.expected_revision, self.revision)
        return self

    def resolved_expected_revision(self) -> int | None:
        return _reconcile_occ_revision(self.expected_revision, self.revision)


# ---------------------------------------------------------------------------
# 0-CU AI Learning Studio
# ---------------------------------------------------------------------------


class VramEstimateRequest(StrictModel):
    params_b: float = Field(..., gt=0, le=1000)
    quant: QuantPrecision = "nf4"
    lora_rank: int = Field(default=16, ge=0, le=512)
    seq_len: int = Field(default=2048, ge=128, le=131_072)
    batch_size: int = Field(default=2, ge=1, le=256)
    mode: Literal["lora", "inference", "full"] = "lora"
    # Optional v2 GQA / physical byte-exact overrides (100% backward compatible)
    num_layers: int | None = Field(default=None, ge=1, le=256)
    hidden_size: int | None = Field(default=None, ge=64, le=65_536)
    kv_dim: int | None = Field(default=None, ge=16, le=65_536)
    num_kv_heads: int | None = Field(default=None, ge=1, le=256)
    head_dim: int | None = Field(default=None, ge=16, le=1024)
    kv_bytes_per_elem: float | None = Field(default=None, gt=0, le=8)
    paged_kv_factor: float | None = Field(default=None, ge=1.0, le=4.0)
    use_cache: bool | None = None


class LoraMathRequest(StrictModel):
    hidden_size: int = Field(..., ge=64, le=65_536)
    num_layers: int = Field(..., ge=1, le=256)
    rank: int = Field(..., ge=1, le=1024)
    alpha: float = Field(default=32.0, gt=0, le=4096)
    target_modules: int = Field(default=4, ge=1, le=16)
    # Optional v2 heterogeneous / rsLoRA parameters (100% backward compatible)
    rs_lora: bool = False
    kv_dim: int | None = Field(default=None, ge=16, le=65_536)
    ffn_dim: int | None = Field(default=None, ge=64, le=262_144)
    intermediate_size: int | None = Field(default=None, ge=64, le=262_144)
    target_module_names: list[LoraTargetModule] | None = None
    module_names: list[LoraTargetModule] | None = None
    total_model_params: int | None = Field(default=None, ge=1)
    layer_specs: list[LoraLayerSpec] | None = None


class CuJuicerRequest(StrictModel):
    balance: float = Field(..., ge=0, le=1_000_000)
    mode: Literal["economy", "balanced", "fastest"] = "balanced"


# ---------------------------------------------------------------------------
# Visual Dataset Studio (Explicit OCC Revision Support)
# ---------------------------------------------------------------------------


class DatasetCreateRequest(StrictModel):
    name: str = Field(..., min_length=1, max_length=120)
    format: Literal["alpaca", "sharegpt", "jsonl"] = "alpaca"
    content_text: str = Field(default="", max_length=10_000_000)


class DatasetUpdateRequest(StrictModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    format: Literal["alpaca", "sharegpt", "jsonl"] | None = None
    content_text: str | None = Field(default=None, max_length=10_000_000)
    expected_revision: int | None = Field(default=None, ge=0)
    revision: int | None = Field(default=None, ge=0)
    expected_updated_at: int | None = Field(default=None, ge=0)
    expected_sha256: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def validate_occ_revisions(self) -> DatasetUpdateRequest:
        _reconcile_occ_revision(self.expected_revision, self.revision)
        return self

    def resolved_expected_revision(self) -> int | None:
        return _reconcile_occ_revision(self.expected_revision, self.revision)


class DatasetValidateRequest(StrictModel):
    format: Literal["alpaca", "sharegpt", "jsonl"] = "alpaca"
    content_text: str = Field(default="", max_length=10_000_000)


# ---------------------------------------------------------------------------
# Settings (Explicit OCC Revision Support)
# ---------------------------------------------------------------------------


class SettingsPatchRequest(StrictModel):
    expected_revision: int | None = Field(default=None, ge=0)
    revision: int | None = Field(default=None, ge=0)
    watchdog_enabled: bool | None = None
    idle_minutes: int | None = Field(default=None, ge=5, le=720)
    gpu_busy_pct: int | None = Field(default=None, ge=1, le=100)
    max_runtime_minutes: int | None = Field(default=None, ge=5, le=1440)
    daily_cu_cap: float | None = Field(default=None, ge=0, le=100_000)
    session_cu_cap: float | None = Field(default=None, ge=0, le=100_000)
    auto_fallback: bool | None = None
    fallback_chain: list[str] | None = None
    auto_stop_on_drain: bool | None = None
    juicer_mode: Literal["economy", "balanced", "fastest"] | None = None
    theme: Literal["dark", "light"] | None = None
    language: Literal["zh", "en"] | None = None

    @model_validator(mode="after")
    def reject_null_non_nullable_fields(self) -> SettingsPatchRequest:
        _reconcile_occ_revision(self.expected_revision, self.revision)
        null_fields = sorted(
            field_name
            for field_name in NON_NULLABLE_SETTINGS_FIELDS
            if field_name in self.model_fields_set and getattr(self, field_name) is None
        )
        if null_fields:
            raise ValueError(
                f"Non-nullable settings cannot be set to null: {', '.join(null_fields)}"
            )
        return self

    def resolved_expected_revision(self) -> int | None:
        return _reconcile_occ_revision(self.expected_revision, self.revision)


# ---------------------------------------------------------------------------
# Admin Operations (Fleet View, Cross-Member Ledger, Terminate, Quota PATCH)
# ---------------------------------------------------------------------------


class AdminFleetSessionItem(StrictModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    provider_id: str | None = Field(default=None, max_length=256)
    owner: str = Field(..., min_length=1, max_length=128)
    owner_display_name: str | None = Field(default=None, max_length=128)
    name: str = Field(..., min_length=1, max_length=128)
    accelerator: str = Field(..., min_length=1, max_length=32)
    status: SessionStatus
    allocation_phase: AllocationPhase = "IDENTIFIED"
    external_unmanaged: bool = False
    rate_per_hour: float = Field(..., ge=0)
    cu_used: float = Field(default=0.0, ge=0)
    cu_cap: float | None = Field(default=None, ge=0)
    stop_buffer_cu: float = Field(default=0.0, ge=0)
    gpu_util: float | None = None
    vram_used_mb: float | None = None
    vram_total_mb: float | None = None
    idle_seconds: int | None = Field(default=None, ge=0)
    veto_reason: str | None = None
    active_recipes: list[str] = Field(default_factory=list)
    access_epoch: int = Field(default=1, ge=1)
    created_at: str | int | None = None
    started_at: str | int | None = None
    started_at_ms: int | None = Field(default=None, ge=0)
    stop_requested_at_ms: int | None = Field(default=None, ge=0)
    release_verified_at_ms: int | None = Field(default=None, ge=0)


AdminFleetItem = AdminFleetSessionItem


class AdminFleetResponse(StrictModel):
    items: list[AdminFleetSessionItem] = Field(default_factory=list)
    active_sessions: list[AdminFleetSessionItem] = Field(default_factory=list)
    active_count: int = Field(default=0, ge=0)
    total_active_count: int = Field(default=0, ge=0)
    cleanup_pending_count: int = Field(default=0, ge=0)
    total_burn_rate_per_hour: float = Field(default=0.0, ge=0)
    total_reserved_cu: float = Field(default=0.0, ge=0)
    uncertain_exposure_cu: float = Field(default=0.0, ge=0)
    account_balance_cu: float | None = None
    owner_floor_cu: float | None = Field(default=None, ge=0)
    max_concurrent_sessions: int = Field(default=1, ge=1)
    deployment_role: DeploymentRole = "active"
    accept_paid_starts: bool = True
    generated_at_ms: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def sync_fleet_aliases(self) -> AdminFleetResponse:
        if "items" in self.model_fields_set and "active_sessions" not in self.model_fields_set:
            self.active_sessions = list(self.items)
        elif "active_sessions" in self.model_fields_set and "items" not in self.model_fields_set:
            self.items = list(self.active_sessions)
        if "active_count" in self.model_fields_set and "total_active_count" not in self.model_fields_set:
            self.total_active_count = self.active_count
        elif "total_active_count" in self.model_fields_set and "active_count" not in self.model_fields_set:
            self.active_count = self.total_active_count
        elif not self.active_count and self.items:
            self.active_count = len(self.items)
            self.total_active_count = len(self.items)
        return self


class AdminQuotaPolicyRecord(MemberQuotaSummary):
    """Admin-scoped quota policy record matching frontend AdminQuotaPolicyRecord."""

    owner: str = Field(..., min_length=1, max_length=128)
    display_name: str | None = Field(default=None, max_length=128)
    policy_source: PolicySource = "core"
    updated_by: str = Field(default="system", min_length=1, max_length=128)
    updated_at_ms: int = Field(default=0, ge=0)


class AdminMemberLedgerEntry(StrictModel):
    owner: str = Field(..., min_length=1, max_length=128)
    display_name: str | None = Field(default=None, max_length=128)
    plan_name: str = Field(default="learner", min_length=1, max_length=64)
    compute_enabled: bool = False
    daily_used_cu: float = Field(default=0.0, ge=0)
    weekly_used_cu: float = Field(default=0.0, ge=0)
    monthly_used_cu: float = Field(default=0.0, ge=0)
    period_used_cu: float = Field(default=0.0, ge=0)
    total_used_cu: float = Field(default=0.0, ge=0)
    reserved_cu: float = Field(default=0.0, ge=0)
    active_sessions_count: int = Field(default=0, ge=0)
    sessions_count: int = Field(default=0, ge=0)
    daily_cap_cu: float | None = Field(default=None, ge=0)
    period_cap_cu: float | None = Field(default=None, ge=0)
    session_cap_cu: float | None = Field(default=None, ge=0)
    allowed_accelerators: list[str] = Field(default_factory=list)
    access_epoch: int = Field(default=1, ge=1)
    source_revision: int = Field(default=1, ge=1)
    revision: int = Field(default=1, ge=1)
    expires_at_ms: int | None = Field(default=None, ge=0)


class AdminLedgerSummaryResponse(StrictModel):
    provider_scope: str = Field(..., min_length=1, max_length=32)
    total_consumed_cu: float = Field(default=0.0, ge=0)
    total_consumed_uc: int = Field(default=0, ge=0)
    non_admin_daily_cu: float = Field(default=0.0, ge=0)
    non_admin_weekly_cu: float = Field(default=0.0, ge=0)
    non_admin_monthly_cu: float = Field(default=0.0, ge=0)
    non_admin_total_cu: float = Field(default=0.0, ge=0)
    external_unmanaged_cu: float = Field(default=0.0, ge=0)
    members: list[AdminMemberLedgerEntry] = Field(default_factory=list)
    generated_at_ms: int | None = Field(default=None, ge=0)


class AdminTerminateOwnerSessionsRequest(StrictModel):
    reason: str = Field(default="admin_revoked", min_length=1, max_length=256)
    freeze_compute: bool = True
    cancel_queued_jobs: bool = True
    close_connections: bool = True
    pause_compute_only: bool = False
    expected_revision: int | None = Field(default=None, ge=0)
    revision: int | None = Field(default=None, ge=0)
    confirmed: bool = True

    @model_validator(mode="after")
    def validate_occ_revisions(self) -> AdminTerminateOwnerSessionsRequest:
        _reconcile_occ_revision(self.expected_revision, self.revision)
        return self

    def resolved_expected_revision(self) -> int | None:
        return _reconcile_occ_revision(self.expected_revision, self.revision)


class AdminTerminateOwnerSessionsResponse(StrictModel):
    ok: bool = True
    owner: str = Field(..., min_length=1, max_length=128)
    operation_id: str = Field(..., min_length=1, max_length=128)
    status: OperationStatus = "PENDING"
    compute_frozen: bool = True
    new_access_epoch: int = Field(..., ge=1)
    new_source_revision: int = Field(..., ge=1)
    targeted_session_ids: list[str] = Field(default_factory=list)
    blocked_job_ids: list[str] = Field(default_factory=list)
    all_confirmed_stopped: bool = False
    billing_may_continue: bool = True

    @model_validator(mode="after")
    def enforce_honesty_invariants(self) -> AdminTerminateOwnerSessionsResponse:
        if self.status == "CLEANUP_PENDING":
            if not self.billing_may_continue or self.all_confirmed_stopped:
                raise ValueError(
                    "CLEANUP_PENDING terminate response must have billing_may_continue=True and all_confirmed_stopped=False"
                )
        elif self.status == "PENDING" and self.all_confirmed_stopped:
            raise ValueError(
                "PENDING terminate response cannot claim all_confirmed_stopped=True"
            )
        elif (
            self.status == "VERIFIED_STOPPED"
            and self.all_confirmed_stopped
            and self.billing_may_continue
        ):
            raise ValueError(
                "VERIFIED_STOPPED terminate response must set billing_may_continue=False"
            )
        return self


class AdminQuotaPatchRequest(QuotaPolicyUpdateRequest):
    """Admin dynamic quota PATCH payload (inherits OCC expected_revision/revision)."""

    terminate_on_disable: bool = True


class AdminQuotaPatchResponse(StrictModel):
    ok: bool = True
    owner: str = Field(..., min_length=1, max_length=128)
    quota: MemberQuotaSummary
    operation_id: str | None = Field(default=None, max_length=128)


# ---------------------------------------------------------------------------
# Health Probes (Section 6.4 / P2-02)
# ---------------------------------------------------------------------------


class HealthLiveResponse(StrictModel):
    ok: bool = True
    version: str


class HealthReadyResponse(StrictModel):
    ok: bool
    status: Literal["ready", "degraded", "unavailable"] = "ready"
    db: bool | None = None
    provider: str | None = None
    mock: bool | None = None
    auth_mode: str | None = None
    instance_id: str | None = None
    deployment_role: DeploymentRole | None = None


class HealthProtectionResponse(StrictModel):
    ok: bool
    accept_paid_starts: bool
    deployment_role: DeploymentRole = "active"
    watchdog_heartbeat_age_ms: float | None = Field(default=None, ge=0)
    watchdog_heartbeat_age_s: float | None = Field(default=None, ge=0)
    cleanup_backlog: int = Field(default=0, ge=0)
    cleanup_pending_count: int = Field(default=0, ge=0)
    write_lock_wait_p95_ms: float | None = Field(default=None, ge=0)
    write_lock_latency_ms: float | None = Field(default=None, ge=0)
    controller_epoch: int | None = Field(default=None, ge=0)
