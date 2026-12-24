"""Colab compute provider adapters (CLI and deterministic mock)."""

from .base import (
    AuthError,
    CapacityError,
    ColabProvider,
    ConfigError,
    ExecResult,
    NotFoundError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    RuntimeAssignment,
    TelemetrySample,
    TerminationError,
    TimeoutError,
    UsageInfo,
)
from .cli import CliColabProvider
from .mock import MockColabProvider

__all__ = [
    "AuthError",
    "CapacityError",
    "CliColabProvider",
    "ColabProvider",
    "ConfigError",
    "ExecResult",
    "MockColabProvider",
    "NotFoundError",
    "ProviderError",
    "ProviderTimeoutError",
    "RateLimitError",
    "RuntimeAssignment",
    "TelemetrySample",
    "TerminationError",
    "TimeoutError",
    "UsageInfo",
]
