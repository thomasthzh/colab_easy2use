from __future__ import annotations

import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------


class LoginRequest(StrictModel):
    token: str = Field(..., min_length=1)


# ---------------------------------------------------------------------------
# GPU Sessions & Lifecycle
# ---------------------------------------------------------------------------


class GpuStartRequest(StrictModel):
    accelerator: str = Field(default="L4", min_length=1, max_length=32)
    session_name: str = Field(default="main", min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9._-]+$")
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


class GpuStopRequest(StrictModel):
    session_id: str | None = Field(default=None, max_length=128)
    session_name: str | None = Field(default=None, max_length=64)


class GpuStopAllRequest(StrictModel):
    confirmed: bool = False


class TunnelRestartRequest(StrictModel):
    session_name: str = Field(default="main", min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9._-]+$")


class ExecPresetRequest(StrictModel):
    session_name: str = Field(default="main", min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9._-]+$")
    preset: Literal["nvidia-smi", "llama-log", "comfy-log", "webui-log", "disk-usage"]


# ---------------------------------------------------------------------------
# Recipes (Tool Launchpad)
# ---------------------------------------------------------------------------


class RecipeLaunchRequest(StrictModel):
    session_id: str | None = Field(default=None, max_length=128)
    session_name: str = Field(default="main", min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9._-]+$")
    confirmed: bool = False


# ---------------------------------------------------------------------------
# Batch Jobs (CU Juicer Overnight Queue)
# ---------------------------------------------------------------------------


class JobCreateRequest(StrictModel):
    name: str = Field(..., min_length=1, max_length=120)
    job_type: Literal["lora_finetune", "comfy_batch", "hf_download", "custom_python"]
    accelerator_pref: str = Field(default="L4", min_length=1, max_length=32)
    dataset_id: str | None = None
    priority: int = Field(default=50, ge=0, le=1000)
    max_retries: int = Field(default=1, ge=0, le=5)
    estimated_cu: float | None = Field(default=None, ge=0, le=10000)
    payload: dict[str, Any] = Field(default_factory=dict)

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


class JobControlRequest(StrictModel):
    action: Literal["pause", "resume", "drain_now", "toggle_auto_stop"]
    auto_stop_on_drain: bool | None = None


# ---------------------------------------------------------------------------
# 0-CU AI Learning Studio
# ---------------------------------------------------------------------------


class VramEstimateRequest(StrictModel):
    params_b: float = Field(..., gt=0, le=1000)
    quant: Literal["fp32", "fp16", "bf16", "fp8", "int8", "nf4", "int4", "q4", "fp4", "q4_k_m"] = "nf4"
    lora_rank: int = Field(default=16, ge=0, le=512)
    seq_len: int = Field(default=2048, ge=128, le=131072)
    batch_size: int = Field(default=2, ge=1, le=256)
    mode: Literal["lora", "inference", "full"] = "lora"


class LoraMathRequest(StrictModel):
    hidden_size: int = Field(..., ge=64, le=65536)
    num_layers: int = Field(..., ge=1, le=256)
    rank: int = Field(..., ge=1, le=1024)
    alpha: float = Field(default=32.0, gt=0, le=4096)
    target_modules: int = Field(default=4, ge=1, le=16)


class CuJuicerRequest(StrictModel):
    balance: float = Field(..., ge=0, le=1_000_000)
    mode: Literal["economy", "balanced", "fastest"] = "balanced"


# ---------------------------------------------------------------------------
# Visual Dataset Studio
# ---------------------------------------------------------------------------


class DatasetCreateRequest(StrictModel):
    name: str = Field(..., min_length=1, max_length=120)
    format: Literal["alpaca", "sharegpt", "jsonl"] = "alpaca"
    content_text: str = Field(default="", max_length=10_000_000)


class DatasetUpdateRequest(StrictModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    format: Literal["alpaca", "sharegpt", "jsonl"] | None = None
    content_text: str | None = Field(default=None, max_length=10_000_000)
    expected_updated_at: int | None = Field(default=None, ge=0)
    expected_sha256: str | None = Field(default=None, min_length=1, max_length=128)


class DatasetValidateRequest(StrictModel):
    format: Literal["alpaca", "sharegpt", "jsonl"] = "alpaca"
    content_text: str = Field(default="", max_length=10_000_000)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class SettingsPatchRequest(StrictModel):
    revision: int | None = Field(default=None, ge=0)
    watchdog_enabled: bool | None = None
    idle_minutes: int | None = Field(default=None, ge=5, le=720)
    gpu_busy_pct: int | None = Field(default=None, ge=1, le=100)
    daily_cu_cap: float | None = Field(default=None, ge=0, le=100000)
    session_cu_cap: float | None = Field(default=None, ge=0, le=100000)
    auto_fallback: bool | None = None
    fallback_chain: list[str] | None = None
    auto_stop_on_drain: bool | None = None
    juicer_mode: Literal["economy", "balanced", "fastest"] | None = None
    theme: Literal["dark", "light"] | None = None
    language: Literal["zh", "en"] | None = None

    @model_validator(mode="after")
    def reject_null_non_nullable_fields(self) -> SettingsPatchRequest:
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
