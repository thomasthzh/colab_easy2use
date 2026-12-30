"""Async subprocess adapter around `google-colab-cli` (0.8.1+) with strict parser, env allowlist & process-group cleanup."""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
import pickletools
import re
import shlex
import shutil
import signal
import struct
import subprocess
import tarfile
import tempfile
import time
import zipfile
import zlib
from collections.abc import Awaitable, Callable
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from typing import Any

from ..config import GPU_BY_ID, Settings
from .base import (
    AllocationOutcomeUnknownError,
    AuthError,
    CapacityError,
    ConfigError,
    ExecResult,
    MalformedInventoryError,
    MalformedUsageError,
    NotFoundError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    QuotaExceededError,
    RateLimitError,
    RuntimeAssignment,
    TelemetrySample,
    TerminationError,
    UsageInfo,
    now_ms,
)

NVIDIA_SMI_QUERY = (
    "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw "
    "--format=csv,noheader,nounits"
)

_SAFE_SUBPROCESS_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "USER",
    "USERNAME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_RUNTIME_DIR",
    "TMP",
    "TEMP",
    "TMPDIR",
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "SSH_AUTH_SOCK",
    "DBUS_SESSION_BUS_ADDRESS",
    "COLAB_CLI_PUBLIC_API",
    "COLAB_CLI_REQUEST_TIMEOUT",
    "COLAB_CLI_ASSIGN_RETRIES",
    "COLAB_CLI_RETRY_BACKOFF",
    "NO_PROXY",
    "no_proxy",
)

_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^/\s:@]+:[^/\s@]+@"), r"\1REDACTED@"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[REDACTED]"),
    (re.compile(r"ya29\.[0-9A-Za-z._-]+"), "[REDACTED_OAUTH_TOKEN]"),
    (re.compile(r"1//[0-9A-Za-z_-]{12,}"), "[REDACTED_REFRESH_TOKEN]"),
    (re.compile(r"AIza[0-9A-Za-z_-]{20,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{12,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"sk-[A-Za-z0-9_-]{12,}"), "[REDACTED_KEY]"),
    (
        re.compile(
            r"(?i)([?&](?:token|access_token|refresh_token|key|sig|signature|auth|api_key)=)[^&\s\"']+"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r'(?i)(["\']?(?:access_token|refresh_token|client_secret|api_key|password)["\']?\s*[:=]\s*["\']?)[^"\'\s,;]+'
        ),
        r"\1[REDACTED]",
    ),
)

_HTTP_STATUS_RE = re.compile(
    r"(?i)(?:\bHTTP(?:/[0-9.]+)?\s+|\bstatus(?:\s+code)?\s*[:=]?\s*)(401|403|404|429|503)\b"
)
_CLI_USAGE_ERROR_RE = re.compile(
    r"(?i)(no such option|invalid option|unrecognized option|unknown option|unrecognized flag|unknown flag|unrecognized argument|missing argument|unexpected extra argument|usage:\s+colab\b|missing credentials|credentials not found|config error|invalid accelerator)"
)
_AUTH_PHRASE_RE = re.compile(
    r"(?i)(unauthorized|forbidden|invalid_grant|not authenticated|not logged in|login required|token expired|re-authenticate|oauth.*failed)"
)
_RATE_LIMIT_PHRASE_RE = re.compile(
    r"(?i)(rate.?limit|too many requests|resource_exhausted|quota exceeded|slow down)"
)
_TIMEOUT_PHRASE_RE = re.compile(
    r"(?i)(timed?\s*out|read\s*timeout|request\s+timeout|deadline\s+exceeded)"
)
_CAPACITY_PHRASE_RE = re.compile(
    r"(?i)(cannot connect to gpu|no gpu available|accelerator unavailable|backend unavailable|capacity.*exhausted|overloaded|service unavailable|too many active sessions|allocation refused)"
)
_NOT_FOUND_PHRASE_RE = re.compile(
    r"(?i)(session not found|no active session|no session named|runtime not found|assignment not found|already stopped|no such session)"
)

# Exact google-colab-cli 0.8.1 session line grammar:
# `[name] endpoint | Hardware: X | Shape: Y | Variant: Z[ | Status: W]`
_CLI_081_SESSION_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)"
    r"(?:\s*\|\s*Hardware:\s*(?P<hardware>[^|]+))?"
    r"(?:\s*\|\s*Shape:\s*(?P<shape>[^|]+))?"
    r"(?:\s*\|\s*Variant:\s*(?P<variant>[^|]+))?"
    r"(?:\s*\|\s*Status:\s*(?P<status>[^|]+))?\s*$"
)


def redact_sensitive(text: str) -> str:
    """Redact credentials, bearer tokens, and signed query params from CLI output."""
    cleaned = text or ""
    for pat, repl in _REDACT_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    return cleaned


_AMBIGUOUS_ALLOC_PHRASE_RE = re.compile(
    r"(?i)(allocation\s+outcome\s+unknown|ambiguous\s+allocation|broken\s*pipe|econnreset|"
    r"connection\s+(?:reset|closed|aborted|dropped)|remote\s+end\s+closed|"
    r"unexpected\s+eof|\beof\b|partial\s+assignment)"
)
_QUOTA_PHRASE_RE = re.compile(
    r"(?i)(insufficient\s+compute\s+units|compute\s+unit\s+balance\s+(?:is\s+)?(?:zero|exhausted|insufficient)|usage\s+limit\s+reached|quota\s+exceeded)"
)


def _is_signal_termination(returncode: int) -> bool:
    """Detect negative POSIX signal exits (e.g. -9/-15) or shell 128+N signal codes (129..192)."""
    return returncode < 0 or (128 < returncode <= 192)


def _has_deterministic_pre_dispatch_error(combined: str) -> bool:
    """Return True iff CLI output shows a deterministic non-ambiguous pre-dispatch failure."""
    if _CLI_USAGE_ERROR_RE.search(combined):
        return True
    status_match = _HTTP_STATUS_RE.search(combined)
    if status_match and int(status_match.group(1)) in (401, 403, 404, 429, 503):
        return True
    return bool(
        _AUTH_PHRASE_RE.search(combined)
        or _QUOTA_PHRASE_RE.search(combined)
        or _RATE_LIMIT_PHRASE_RE.search(combined)
        or _CAPACITY_PHRASE_RE.search(combined)
    )


class EvidenceClassifier:
    """Canonical 10-code CLI error classifier enforcing strict priority:
    allocation_outcome_unknown > config/auth > timeout > capacity_503 > rate_limit/unavailable.
    """

    @staticmethod
    def classify(
        returncode: int,
        stdout: str,
        stderr: str,
        *,
        action: str = "cli",
        timed_out: bool = False,
        dispatched: bool = False,
    ) -> ProviderError:
        combined = redact_sensitive(f"{stderr}\n{stdout}".strip())
        snippet = combined[:400] if combined else f"{action} exited with code {returncode}"

        # Highest priority (Blueprint §6.4 / P2-02 / BE-P0-12): allocation_outcome_unknown ALWAYS beats 503!
        if action == "allocate" and (
            timed_out
            or dispatched
            or _is_signal_termination(returncode)
            or _AMBIGUOUS_ALLOC_PHRASE_RE.search(combined)
            or _TIMEOUT_PHRASE_RE.search(combined)
        ):
            return AllocationOutcomeUnknownError(
                f"Colab allocation outcome unknown during {action}: {snippet}",
                details={
                    "returncode": returncode,
                    "action": action,
                    "ambiguous_allocation": True,
                    "timed_out": timed_out,
                    "signal_killed": _is_signal_termination(returncode),
                },
            )

        if timed_out:
            return ProviderTimeoutError(
                f"Colab CLI timed out during {action}: {snippet}",
                details={"returncode": returncode, "action": action, "timed_out": True},
            )

        if _CLI_USAGE_ERROR_RE.search(combined):
            return ConfigError(
                f"Colab CLI configuration/usage error during {action}: {snippet}",
                details={"returncode": returncode, "action": action},
            )

        status_match = _HTTP_STATUS_RE.search(combined)
        if status_match:
            code = int(status_match.group(1))
            if code in (401, 403):
                return AuthError(
                    f"Colab authentication failed ({code}) during {action}: {snippet}",
                    status_code=code,
                    details={"returncode": returncode, "action": action, "http_status": code},
                )
            if code == 429:
                return RateLimitError(
                    f"Colab rate limited (429) during {action}: {snippet}",
                    details={"returncode": returncode, "action": action, "http_status": code},
                )
            if code == 503:
                return CapacityError(
                    f"Colab GPU capacity unavailable (503) during {action}: {snippet}",
                    details={"returncode": returncode, "action": action, "http_status": code},
                )
            if code == 404:
                return NotFoundError(
                    f"Colab resource not found (404) during {action}: {snippet}",
                    details={"returncode": returncode, "action": action, "http_status": code},
                )

        if _AUTH_PHRASE_RE.search(combined):
            status = 403 if "forbidden" in combined.lower() else 401
            return AuthError(
                f"Colab authentication failed during {action}: {snippet}",
                status_code=status,
                details={"returncode": returncode, "action": action},
            )
        if _QUOTA_PHRASE_RE.search(combined):
            return QuotaExceededError(
                f"Colab Compute Unit quota exceeded during {action}: {snippet}",
                details={"returncode": returncode, "action": action},
            )
        if _RATE_LIMIT_PHRASE_RE.search(combined):
            return RateLimitError(
                f"Colab rate limited during {action}: {snippet}",
                details={"returncode": returncode, "action": action},
            )
        if _TIMEOUT_PHRASE_RE.search(combined):
            return ProviderTimeoutError(
                f"Colab CLI request timed out during {action}: {snippet}",
                details={
                    "returncode": returncode,
                    "action": action,
                    "ambiguous_allocation": action == "allocate",
                },
            )
        if _CAPACITY_PHRASE_RE.search(combined):
            return CapacityError(
                f"Colab GPU capacity unavailable during {action}: {snippet}",
                details={"returncode": returncode, "action": action},
            )
        if _NOT_FOUND_PHRASE_RE.search(combined):
            return NotFoundError(
                f"Colab resource not found during {action}: {snippet}",
                details={"returncode": returncode, "action": action},
            )
        if action == "terminate":
            return TerminationError(
                f"Failed to confirm Colab runtime termination: {snippet}",
                details={"returncode": returncode, "action": action},
            )
        return ProviderUnavailableError(
            f"Colab CLI error during {action}: {snippet}",
            details={"returncode": returncode, "action": action},
        )


def classify_cli_error(
    returncode: int,
    stdout: str,
    stderr: str,
    *,
    action: str = "cli",
    timed_out: bool = False,
    dispatched: bool = False,
) -> ProviderError:
    """Classify CLI errors strictly via EvidenceClassifier (10 canonical diag codes)."""
    return EvidenceClassifier.classify(
        returncode,
        stdout,
        stderr,
        action=action,
        timed_out=timed_out,
        dispatched=dispatched,
    )


def parse_strict_decimal_scalar(raw: object, *, field_name: str = "balance", allow_negative: bool = False) -> Decimal:
    """Strict whole-value Decimal parser rejecting bool, None, NaN, Infinity, commas, or trailing garbage."""
    if isinstance(raw, bool) or raw is None:
        raise MalformedUsageError(f"malformed_usage: boolean or null {field_name} rejected")
    if isinstance(raw, (dict, list, tuple, set)):
        raise MalformedUsageError(f"malformed_usage: structured {field_name} rejected")
    text = str(raw).strip()
    if not text or "," in text or "\n" in text or "\r" in text or any(ch.isspace() for ch in text):
        raise MalformedUsageError(f"malformed_usage: invalid raw {field_name} {raw!r}")
    try:
        val = Decimal(text)
    except InvalidOperation as exc:
        raise MalformedUsageError(f"malformed_usage: non-decimal {field_name} {raw!r}") from exc
    if not val.is_finite():
        raise MalformedUsageError(f"malformed_usage: non-finite {field_name} {raw!r}")
    if not allow_negative and val < Decimal("0"):
        raise MalformedUsageError(f"malformed_usage: negative {field_name} {raw!r}")
    return val


class ProtocolParser:
    """Strict protocol parser for `colab usage`, `colab sessions`, and `nvidia-smi`."""

    @staticmethod
    def parse_decimal_balance(raw: object) -> Decimal:
        return parse_strict_decimal_scalar(raw, field_name="balance", allow_negative=False)

    @staticmethod
    def parse_usage(stdout: str) -> UsageInfo:
        return parse_cli_usage_output(stdout)

    @staticmethod
    def parse_sessions(stdout: str) -> list[RuntimeAssignment]:
        return parse_cli_sessions_output(stdout)

    @staticmethod
    def parse_telemetry(stdout: str) -> TelemetrySample | None:
        return parse_nvidia_smi_csv(stdout)


class ProcessRunner:
    """Chunked async stream reader (16-32 KiB chunks) handling >70 KiB single lines without LimitOverrunError."""

    DEFAULT_CHUNK_SIZE: int = 16_384
    DEFAULT_MAX_STREAM_BYTES: int = 16 * 1024 * 1024

    @classmethod
    async def read_stream_chunked(
        cls,
        stream: asyncio.StreamReader,
        *,
        on_line: Callable[[str], Awaitable[None]] | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        max_bytes: int = DEFAULT_MAX_STREAM_BYTES,
    ) -> list[str]:
        buf = bytearray()
        lines: list[str] = []
        total = 0
        eff_chunk = max(4096, min(32_768, int(chunk_size)))
        while True:
            chunk = await stream.read(eff_chunk)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ProviderUnavailableError(
                    f"CLI output exceeded safety cap ({max_bytes} bytes)"
                )
            buf.extend(chunk)
            while True:
                nl = buf.find(b"\n")
                if nl == -1:
                    break
                decoded = bytes(buf[:nl]).decode("utf-8", errors="replace").rstrip("\r")
                del buf[: nl + 1]
                lines.append(decoded)
                if on_line is not None:
                    await on_line(decoded)
        if buf:
            decoded = bytes(buf).decode("utf-8", errors="replace").rstrip("\r")
            lines.append(decoded)
            if on_line is not None:
                await on_line(decoded)
        return lines


def parse_nvidia_smi_csv(output: str) -> TelemetrySample | None:
    """Parse `nvidia-smi --format=csv,noheader,nounits` single-GPU line."""
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue

        def _f(val: str) -> float | None:
            if not val or val.upper() in {"N/A", "[N/A]", "NONE"}:
                return None
            try:
                return float(val)
            except ValueError:
                return None

        return TelemetrySample(
            ts=now_ms(),
            gpu_util=_f(parts[0]),
            vram_used_mb=_f(parts[1]),
            vram_total_mb=_f(parts[2]),
            temp_c=_f(parts[3]),
            power_w=_f(parts[4]),
            stale=False,
            source="nvidia-smi",
        )
    return None


def parse_cli_usage_output(stdout: str) -> UsageInfo:
    """Strictly parse `colab usage` output using exact Decimal validation (rejects bool/NaN/comma truncation)."""
    text = (stdout or "").strip()
    if not text:
        raise MalformedUsageError("Empty output from `colab usage`")

    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise MalformedUsageError(
                f"Malformed JSON from `colab usage`: {exc}"
            ) from exc
        if not isinstance(data, dict) or (
            "balance" not in data and "compute_units" not in data
        ):
            raise MalformedUsageError("Missing balance field in `colab usage` JSON")
        raw_bal = data["balance"] if "balance" in data else data["compute_units"]
        bal_dec = parse_strict_decimal_scalar(raw_bal, field_name="balance", allow_negative=True)
        raw_rate = data.get("rate_per_hour", 0)
        rate_dec = parse_strict_decimal_scalar(raw_rate, field_name="rate_per_hour", allow_negative=False)
        raw_active = data.get("active_assignments", 0)
        if isinstance(raw_active, bool) or not isinstance(raw_active, int) or raw_active < 0:
            raise MalformedUsageError(
                f"malformed_usage: invalid active_assignments {raw_active!r}"
            )
        return UsageInfo(
            balance=round(float(bal_dec), 4),
            rate_per_hour=round(float(rate_dec), 4),
            active_assignments=int(raw_active),
            updated_at=now_ms(),
        )

    # Reject comma-formatted thousands truncation like "1,000.00" (fail closed -> malformed_usage)
    if re.search(r"[0-9],[0-9]{3}", text):
        raise MalformedUsageError(
            "malformed_usage: comma-grouped number in `colab usage` output rejected"
        )

    bal_match = re.search(
        r"(?i)(?:current\s+balance|balance|compute\s+units?|remaining)[^0-9+\-\n]*([+-]?[0-9]+(?:\.[0-9]+)?)"
        r"|([+-]?[0-9]+(?:\.[0-9]+)?)\s*(?:CU|compute\s+units?)\b",
        text,
    )
    if not bal_match:
        raise MalformedUsageError(
            f"Unable to parse Compute Unit balance from `colab usage`: {redact_sensitive(text[:200])}"
        )
    bal_token = bal_match.group(1) or bal_match.group(2)
    bal_dec = parse_strict_decimal_scalar(bal_token, field_name="balance", allow_negative=True)

    rate_match = re.search(
        r"(?i)(?:usage\s+rate|rate|burn)[^0-9+\-\n]*([+-]?[0-9]+(?:\.[0-9]+)?)|([+-]?[0-9]+(?:\.[0-9]+)?)\s*(?:CU/h(?:r)?|/hr|per\s+hour)\b",
        text,
    )
    rate_dec = (
        parse_strict_decimal_scalar(
            rate_match.group(1) or rate_match.group(2),
            field_name="rate_per_hour",
            allow_negative=False,
        )
        if rate_match
        else Decimal("0")
    )
    assign_match = re.search(r"(?i)(?:active\s+(?:sessions?|assignments?))[^0-9\n]*([0-9]+)", text)
    active = int(assign_match.group(1)) if assign_match else 0
    return UsageInfo(
        balance=round(float(bal_dec), 4),
        rate_per_hour=round(float(rate_dec), 4),
        active_assignments=active,
        updated_at=now_ms(),
    )


def _normalize_hardware_token(raw_hw: str) -> str:
    token = (raw_hw or "").strip().upper()
    if token in GPU_BY_ID:
        return token
    for gpu_id in GPU_BY_ID:
        if re.search(rf"\b{re.escape(gpu_id)}\b", token):
            return gpu_id
    return token or "UNKNOWN"


# Authoritative Colab / mock runtime endpoint grammar (rejects arbitrary garbage like `not_an_endpoint`!)
_VALID_ENDPOINT_RE = re.compile(
    r"^(?:m-s-[a-zA-Z0-9_-]{3,}|m-[a-zA-Z0-9_-]{5,}|rt[-_][a-zA-Z0-9_-]{2,}|mock-[a-zA-Z0-9_-]{2,})$"
)

# Strict word/digit-boundary empty-inventory matcher so '10 active sessions' NEVER matches '0 active sessions'!
_CLI_EMPTY_SESSIONS_RE = re.compile(
    r"(?i)(?:^|\b)(?:no\s+active\s+sessions|no\s+sessions\s+found|(?<![0-9])0\s+active\s+sessions|no\s+running\s+sessions)\b"
)


def parse_cli_sessions_output(stdout: str) -> list[RuntimeAssignment]:
    """Strictly parse `colab sessions` / `colab status` output (google-colab-cli 0.8.1 grammar or JSON).

    - Recognizes `[main] m-s-abc123 | Hardware: L4 | Shape: Standard | Variant: GPU[ | Status: IDLE]`
      WITHOUT mistaking the leading `[` for JSON!
    - Rejects partial/malformed inventories with `ProviderError(code="malformed_inventory")`.
    """
    text = (stdout or "").strip()
    if not text:
        raise ProviderError(
            "Empty output from `colab sessions`; cannot confirm runtime inventory.",
            code="malformed_inventory",
        )

    non_empty_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    has_explicit_empty = any(_CLI_EMPTY_SESSIONS_RE.search(ln) is not None for ln in non_empty_lines)
    if (
        non_empty_lines
        and has_explicit_empty
        and all(
            _CLI_EMPTY_SESSIONS_RE.search(ln) is not None
            or set(ln) <= set("-=+|─┌┐└┘├┤┬┴┼ ")
            for ln in non_empty_lines
        )
    ):
        return []

    # Reject separator-only or non-authoritative noise (fail-closed — P0-03!)
    if non_empty_lines and all(set(ln) <= set("-=+|─┌┐└┘├┤┬┴┼ ") for ln in non_empty_lines):
        raise ProviderError(
            "Malformed separator-only inventory output from `colab sessions`",
            code="malformed_inventory",
        )

    # Try JSON ONLY when the output genuinely parses as valid JSON (leading `[` in 0.8.1 is `[main] ...`!)
    if text.startswith("{") or (text.startswith("[") and not re.match(r"^\[[^\]]+\]\s+\S+", text)):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ProviderError(
                f"Malformed JSON inventory from `colab sessions`: {exc}",
                code="malformed_inventory",
            ) from exc
        if isinstance(payload, dict):
            if "runtimes" in payload and isinstance(payload["runtimes"], list):
                items = payload["runtimes"]
            elif "sessions" in payload and isinstance(payload["sessions"], list):
                items = payload["sessions"]
            else:
                raise ProviderError(
                    "Unexpected JSON object schema from `colab sessions`",
                    code="malformed_inventory",
                )
        elif isinstance(payload, list):
            items = payload
        else:
            raise ProviderError(
                "Unexpected JSON root type from `colab sessions`",
                code="malformed_inventory",
            )

        runtimes: list[RuntimeAssignment] = []
        for item in items:
            if not isinstance(item, dict):
                raise ProviderError(
                    "Malformed session entry in `colab sessions` JSON",
                    code="malformed_inventory",
                )
            pid_raw = item.get("id") or item.get("endpoint")
            pid = str(pid_raw).strip() if isinstance(pid_raw, str) else ""
            if not pid or not _VALID_ENDPOINT_RE.match(pid):
                raise ProviderError(
                    f"Session entry has missing or malformed endpoint/id ({pid!r})",
                    code="malformed_inventory",
                )
            raw_acc = item.get("accelerator") or item.get("gpu") or item.get("hardware")
            if not raw_acc and not item.get("variant"):
                raise ProviderError(
                    "Session entry missing accelerator/hardware metadata",
                    code="malformed_inventory",
                )
            name = str(item.get("name") or item.get("session") or pid).strip()
            raw_var = str(item.get("variant") or "").strip().upper()
            if raw_acc:
                acc = _normalize_hardware_token(str(raw_acc))
            elif raw_var == "DEFAULT":
                acc = "CPU"
            else:
                acc = "UNKNOWN"
            spec = GPU_BY_ID.get(acc)
            runtimes.append(
                RuntimeAssignment(
                    provider_id=pid,
                    name=name,
                    accelerator=acc,
                    high_mem=bool(item.get("high_mem", False)),
                    status=str(item.get("status", "RUNNING")).upper(),
                    endpoint=str(item.get("endpoint") or pid),
                    ssh_host=item.get("ssh_host"),
                    ssh_port=item.get("ssh_port"),
                    created_at=int(item.get("created_at") or now_ms()),
                    rate_per_hour=spec.rate_per_hour if spec else 0.0,
                    vram_total_mb=float(spec.vram_gb * 1024) if spec else 0.0,
                )
            )
        return runtimes

    # Parse google-colab-cli 0.8.1 structured lines strictly (reject unparseable non-detail lines!)
    runtimes = []
    unrecognized_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if set(line) <= set("-=+|─┌┐└┘├┤┬┴┼ "):
            continue
        if line.startswith("Last Execution:") or re.match(
            r"(?i)^[│|]?\s*(session|name)\b.*\b(endpoint|gpu|accelerator|status)\b", line
        ):
            continue

        # Check structured session grammar FIRST so a session literally named `colab`
        # (`[colab] m-s-def987654 | Hardware: T4 | ...`) is NEVER silently skipped!
        m = _CLI_081_SESSION_RE.match(line)
        if m:
            raw_name = m.group("name").strip()
            endpoint = m.group("endpoint").strip()
            raw_hw = (m.group("hardware") or "").strip()
            raw_shape = (m.group("shape") or "").strip()
            raw_variant = (m.group("variant") or "").strip().upper()
            if not raw_hw and not raw_variant:
                unrecognized_lines.append(line)
                continue
            if not endpoint or not _VALID_ENDPOINT_RE.match(endpoint):
                unrecognized_lines.append(line)
                continue
            # Round 10 P0 (R8-NEW-01): NEVER infer missing Hardware metadata as 'T4'!
            if raw_hw:
                acc = _normalize_hardware_token(raw_hw)
            elif raw_variant == "DEFAULT":
                acc = "CPU"
            else:
                acc = "UNKNOWN"
            spec = GPU_BY_ID.get(acc)
            high_mem = "high" in raw_shape.lower()
            # `?` in google-colab-cli 0.8.1 denotes an orphaned server-side assignment with no local name
            sess_name = endpoint if raw_name == "?" else raw_name
            runtimes.append(
                RuntimeAssignment(
                    provider_id=endpoint,
                    name=sess_name,
                    accelerator=acc,
                    high_mem=high_mem,
                    status="RUNNING",
                    endpoint=endpoint,
                    created_at=now_ms(),
                    rate_per_hour=spec.rate_per_hour if spec else 0.0,
                    vram_total_mb=float(spec.vram_gb * 1024) if spec else 0.0,
                )
            )
            continue

        if line.lower().startswith("[colab]"):
            if _CLI_EMPTY_SESSIONS_RE.search(line) is not None:
                continue
            unrecognized_lines.append(line)
            continue

        # Fallback: structured column table (`main  m-s-xxxx  L4  RUNNING`) — enforce strict endpoint validation!
        cleaned = line.strip("│| ").strip()
        cols = [c.strip() for c in re.split(r"[│|]|\s{2,}", cleaned) if c.strip()]
        if len(cols) >= 2:
            name = cols[0]
            endpoint = next((c for c in cols[1:] if _VALID_ENDPOINT_RE.match(c)), None)
            acc_match = next(
                (c.upper() for c in cols[1:] if c.upper() in GPU_BY_ID or c.upper() == "CPU"),
                None,
            )
            if endpoint and acc_match:
                spec = GPU_BY_ID.get(acc_match)
                runtimes.append(
                    RuntimeAssignment(
                        provider_id=endpoint,
                        name=name,
                        accelerator=acc_match,
                        high_mem="high" in cleaned.lower(),
                        status="RUNNING",
                        endpoint=endpoint,
                        created_at=now_ms(),
                        rate_per_hour=spec.rate_per_hour if spec else 0.0,
                        vram_total_mb=float(spec.vram_gb * 1024) if spec else 0.0,
                    )
                )
                continue

        unrecognized_lines.append(line)

    if unrecognized_lines or not runtimes:
        sample = unrecognized_lines[0] if unrecognized_lines else text[:200]
        raise ProviderError(
            f"Malformed or partial inventory from `colab sessions`: {redact_sensitive(sample[:200])}",
            code="malformed_inventory",
        )
    return runtimes


_LORA_WEIGHT_EXTS: frozenset[str] = frozenset(
    {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt"}
)
_LORA_NON_WEIGHT_NAMES: frozenset[str] = frozenset(
    {
        "training_args.bin",
        "optimizer.pt",
        "optimizer.bin",
        "scheduler.pt",
        "scheduler.bin",
        "scaler.pt",
        "scaler.bin",
        "rng_state.pth",
        "rng_state.pt",
        "trainer_state.json",
    }
)
_LORA_NON_WEIGHT_PREFIXES: tuple[str, ...] = (
    "training_args",
    "optimizer",
    "scheduler",
    "scaler",
    "rng_state",
    "trainer_state",
)
_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}
_COMFY_OUTPUT_EXTS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".apng",
        ".mp4",
        ".webm",
        ".mov",
        ".mkv",
        ".avi",
        ".wav",
        ".mp3",
        ".flac",
        ".ogg",
        ".latent",
        ".safetensors",
        ".pt",
    }
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")

# GGUF scalar metadata value sizes (gguf_metadata_value_type 0..12)
_GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def _gguf_skip_value(blob: bytes, pos: int, vtype: int, depth: int = 0) -> int | None:
    if depth > 4:
        return None
    if vtype in _GGUF_SCALAR_SIZES:
        end = pos + _GGUF_SCALAR_SIZES[vtype]
        return end if end <= len(blob) else None
    if vtype == 8:  # STRING
        if pos + 8 > len(blob):
            return None
        slen = struct.unpack_from("<Q", blob, pos)[0]
        end = pos + 8 + slen
        return end if end <= len(blob) else None
    if vtype == 9:  # ARRAY
        if pos + 12 > len(blob):
            return None
        elem_type = struct.unpack_from("<I", blob, pos)[0]
        count = struct.unpack_from("<Q", blob, pos + 4)[0]
        cur = pos + 12
        if elem_type in _GGUF_SCALAR_SIZES:
            end = cur + count * _GGUF_SCALAR_SIZES[elem_type]
            return end if end <= len(blob) else None
        if count > 1_000_000:
            return None
        for _ in range(count):
            nxt = _gguf_skip_value(blob, cur, elem_type, depth + 1)
            if nxt is None:
                return None
            cur = nxt
        return cur
    return None


# Official GGML tensor types per llama.cpp gguf-py/gguf/constants.py:
# ggml_type -> (elements_per_block, bytes_per_block)
_GGML_TYPE_SPEC: dict[int, tuple[int, int]] = {
    0: (1, 4),       # F32
    1: (1, 2),       # F16
    2: (32, 18),     # Q4_0
    3: (32, 20),     # Q4_1
    6: (32, 22),     # Q5_0
    7: (32, 24),     # Q5_1
    8: (32, 34),     # Q8_0
    9: (32, 36),     # Q8_1
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    19: (256, 50),   # IQ1_S
    20: (32, 18),    # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1, 1),      # I8
    25: (1, 2),      # I16
    26: (1, 4),      # I32
    27: (1, 8),      # I64
    28: (1, 8),      # F64
    29: (256, 56),   # IQ1_M
    30: (1, 2),      # BF16
    34: (256, 54),   # TQ1_0
    35: (256, 66),   # TQ2_0
    39: (32, 17),    # MXFP4
}


def _is_valid_gguf_blob(blob: bytes) -> bool:
    """Validate GGUF v2/v3 header, alignment, metadata KVs, tensor descriptors, AND exact tensor byte bounds."""
    if len(blob) < 25 or blob[:4] != b"GGUF":
        return False
    version = struct.unpack_from("<I", blob, 4)[0]
    if version not in {2, 3}:
        return False
    tensor_count = struct.unpack_from("<Q", blob, 8)[0]
    kv_count = struct.unpack_from("<Q", blob, 16)[0]
    if tensor_count < 1 or tensor_count > 1_000_000 or kv_count > 1_000_000:
        return False

    alignment = 32  # GGUF spec default alignment
    pos = 24
    for _ in range(kv_count):
        if pos + 8 > len(blob):
            return False
        klen = struct.unpack_from("<Q", blob, pos)[0]
        if pos + 8 + klen + 4 > len(blob):
            return False
        key_bytes = blob[pos + 8 : pos + 8 + klen]
        pos += 8 + klen
        vtype = struct.unpack_from("<I", blob, pos)[0]
        pos += 4
        val_start = pos
        nxt = _gguf_skip_value(blob, pos, vtype)
        if nxt is None:
            return False
        if key_bytes == b"general.alignment":
            if vtype == 4:
                alignment = struct.unpack_from("<I", blob, val_start)[0]
            elif vtype == 10:
                alignment = struct.unpack_from("<Q", blob, val_start)[0]
            else:
                return False
            if alignment == 0 or (alignment & (alignment - 1)) != 0 or alignment > 65536:
                return False
        pos = nxt

    tensor_spans: list[tuple[int, int]] = []
    for _ in range(tensor_count):
        if pos + 8 > len(blob):
            return False
        nlen = struct.unpack_from("<Q", blob, pos)[0]
        if nlen == 0 or pos + 8 + nlen + 4 > len(blob):
            return False
        pos += 8 + nlen
        n_dims = struct.unpack_from("<I", blob, pos)[0]
        pos += 4
        if n_dims > 16 or pos + (n_dims * 8) + 12 > len(blob):
            return False
        dims: list[int] = []
        for _d in range(n_dims):
            dim = struct.unpack_from("<Q", blob, pos)[0]
            if dim == 0:
                return False
            dims.append(dim)
            pos += 8
        ggml_type = struct.unpack_from("<I", blob, pos)[0]
        tensor_offset = struct.unpack_from("<Q", blob, pos + 4)[0]
        pos += 12  # uint32 ggml_type + uint64 offset

        spec = _GGML_TYPE_SPEC.get(ggml_type)
        if spec is None:
            return False
        block_size, type_bytes = spec
        elem_count = math.prod(dims) if dims else 1
        if block_size > 1:
            if not dims or (dims[0] % block_size) != 0:
                return False
        tensor_nbytes = (elem_count // block_size) * type_bytes
        if tensor_nbytes <= 0:
            return False
        tensor_spans.append((tensor_offset, tensor_offset + tensor_nbytes))

    # Round 13 P0/P1: Enforce aligned_data_start + offset + tensor_nbytes <= len(blob) & non-overlapping spans!
    aligned_data_start = ((pos + alignment - 1) // alignment) * alignment
    data_avail = len(blob) - aligned_data_start
    if data_avail <= 0:
        return False
    tensor_spans.sort()
    prev_end = 0
    for t_start, t_end in tensor_spans:
        if t_start < prev_end or t_end > data_avail:
            return False
        prev_end = t_end
    return True


_TORCH_TENSOR_CONSTRUCTORS: frozenset[str] = frozenset(
    {
        "_rebuild_tensor",
        "_rebuild_tensor_v2",
        "_rebuild_tensor_v3",
        "_rebuild_parameter",
        "_rebuild_parameter_with_state",
        "_rebuild_qtensor",
        "_rebuild_from_type_v2",
        "_load_from_bytes",
    }
)
_TORCH_STORAGE_SYMBOLS: frozenset[str] = frozenset(
    {
        "UntypedStorage",
        "FloatStorage",
        "DoubleStorage",
        "HalfStorage",
        "BFloat16Storage",
        "ByteStorage",
        "CharStorage",
        "ShortStorage",
        "IntStorage",
        "LongStorage",
        "BoolStorage",
        "storage",
    }
)


def _is_valid_pytorch_pickle(
    pkl_bytes: bytes, *, require_persistent_storage: bool
) -> tuple[bool, set[str]]:
    """Structurally verify a PyTorch state_dict pickle via `pickletools.genops` (zero code execution!)."""
    if not pkl_bytes or len(pkl_bytes) < 6:
        return False, set()
    # Require valid pickle framing (protocol 2..5 starts with 0x80 <proto> and ends with STOP '.')
    if pkl_bytes[0] == 0x80:
        if pkl_bytes[1] not in {2, 3, 4, 5}:
            return False, set()
    elif pkl_bytes[-1:] != b".":
        return False, set()

    saw_stop = False
    saw_tensor_rebuild = False
    saw_torch_module = False
    saw_persid = False
    string_stack: list[str] = []
    persid_keys: set[str] = set()
    try:
        for opcode, arg, _pos in pickletools.genops(pkl_bytes):
            op = opcode.name
            if op == "STOP":
                saw_stop = True
            elif op == "GLOBAL" and isinstance(arg, str):
                parts = arg.split()
                if len(parts) == 2:
                    mod, attr = parts[0], parts[1]
                    if mod.startswith("torch"):
                        saw_torch_module = True
                    if (mod.startswith("torch") and attr in _TORCH_TENSOR_CONSTRUCTORS) or (
                        mod.startswith("torch") and attr in _TORCH_STORAGE_SYMBOLS
                    ):
                        saw_tensor_rebuild = True
            elif op in {"SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "SHORT_BINSTRING", "BINSTRING", "STRING"}:
                if isinstance(arg, str):
                    string_stack.append(arg)
                    if len(string_stack) > 16:
                        string_stack = string_stack[-16:]
            elif op == "STACK_GLOBAL":
                if len(string_stack) >= 2:
                    mod, attr = string_stack[-2], string_stack[-1]
                    if mod.startswith("torch"):
                        saw_torch_module = True
                    if (mod.startswith("torch") and attr in _TORCH_TENSOR_CONSTRUCTORS) or (
                        mod.startswith("torch") and attr in _TORCH_STORAGE_SYMBOLS
                    ):
                        saw_tensor_rebuild = True
            elif op in {"BINPERSID", "PERSID"}:
                saw_persid = True
                # In torch.save ZIP pickles, persistent_id tuple is ('storage', StorageType, '<key>', device, numel)
                for tok in string_stack[-6:]:
                    if tok and tok not in {"storage", "cpu", "cuda"} and not tok.startswith("torch"):
                        persid_keys.add(tok)
    except Exception:
        return False, set()

    if not saw_stop or not saw_torch_module or not saw_tensor_rebuild:
        return False, set()
    if require_persistent_storage and not saw_persid:
        return False, set()
    return True, persid_keys


def _is_valid_lora_weight_blob(rel_path: str, blob: bytes) -> bool:
    """Verify both filename eligibility AND real binary structure for trained model/adapter weights."""
    p = PurePosixPath(rel_path)
    ext = p.suffix.lower()
    fname = p.name.lower()
    if ext not in _LORA_WEIGHT_EXTS:
        return False
    if fname in _LORA_NON_WEIGHT_NAMES or fname.startswith(_LORA_NON_WEIGHT_PREFIXES):
        return False
    if not blob:
        return False

    if ext == ".safetensors":
        if len(blob) < 10:
            return False
        header_len = struct.unpack_from("<Q", blob, 0)[0]
        payload_avail = len(blob) - 8
        if header_len < 2 or header_len > payload_avail or header_len > 100_000_000:
            return False
        try:
            header = json.loads(blob[8 : 8 + header_len].decode("utf-8"))
        except Exception:
            return False
        if not isinstance(header, dict):
            return False
        data_len = payload_avail - header_len
        spans: list[tuple[int, int]] = []
        for key, meta in header.items():
            if key == "__metadata__":
                if not isinstance(meta, dict):
                    return False
                continue
            if not isinstance(meta, dict):
                return False
            dtype = meta.get("dtype")
            shape = meta.get("shape")
            offsets = meta.get("data_offsets")
            if not isinstance(dtype, str) or dtype.upper() not in _SAFETENSORS_DTYPE_BYTES:
                return False
            if (
                not isinstance(shape, list)
                or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape)
            ):
                return False
            if (
                not isinstance(offsets, (list, tuple))
                or len(offsets) != 2
                or any(isinstance(o, bool) or not isinstance(o, int) for o in offsets)
            ):
                return False
            start, end = int(offsets[0]), int(offsets[1])
            elem_count = math.prod(shape) if shape else 1
            expected_nbytes = elem_count * _SAFETENSORS_DTYPE_BYTES[dtype.upper()]
            if (
                expected_nbytes <= 0
                or start < 0
                or end <= start
                or end > data_len
                or (end - start) != expected_nbytes
            ):
                return False
            spans.append((start, end))
        if not spans:
            return False
        # Round 13 P0: Enforce exact contiguous partition (start at 0, zero interior gaps, zero trailing bytes)!
        spans.sort()
        if spans[0][0] != 0:
            return False
        prev_end = 0
        for start, end in spans:
            if start != prev_end:
                return False
            prev_end = end
        return prev_end == data_len

    if ext == ".gguf":
        return _is_valid_gguf_blob(blob)

    # PyTorch .bin / .pt / .pth / .ckpt: ZIP-format TorchScript/state_dict archive OR legacy pickle
    if blob[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(blob), "r") as zf:
                if zf.testzip() is not None:
                    return False
                names = [n.replace("\\", "/") for n in zf.namelist()]
                pkl_names = [n for n in names if n == "data.pkl" or n.endswith("/data.pkl") or n.endswith(".pkl")]
                data_members = {
                    PurePosixPath(n).name: zf.getinfo(n).file_size
                    for n in names
                    if "/data/" in f"/{n}" and zf.getinfo(n).file_size > 0
                }
                if not pkl_names or not data_members:
                    return False
                for pkl_name in pkl_names:
                    pkl_raw = zf.read(pkl_name)
                    ok_pkl, persid_keys = _is_valid_pytorch_pickle(
                        pkl_raw, require_persistent_storage=True
                    )
                    if ok_pkl:
                        if not persid_keys or any(k in data_members for k in persid_keys):
                            return True
                return False
        except Exception:
            return False

    ok_legacy, _ = _is_valid_pytorch_pickle(blob, require_persistent_storage=False)
    return ok_legacy


# Valid PNG (color_type -> (allowed_bit_depths, channels)) per ISO/IEC 15948
_PNG_COLOR_TYPE_SPEC: dict[int, tuple[frozenset[int], int]] = {
    0: (frozenset({1, 2, 4, 8, 16}), 1),  # Greyscale
    2: (frozenset({8, 16}), 3),           # Truecolour RGB
    3: (frozenset({1, 2, 4, 8}), 1),      # Indexed-colour (requires PLTE)
    4: (frozenset({8, 16}), 2),           # Greyscale + Alpha
    6: (frozenset({8, 16}), 4),           # Truecolour + Alpha (RGBA)
}
_PNG_ADAM7_PASSES: tuple[tuple[int, int, int, int], ...] = (
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
)


def _png_paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _verify_png_indexed_pass(
    raw_scanlines: bytes,
    offset: int,
    pw: int,
    ph: int,
    bit_depth: int,
    plte_entries: int,
) -> bool:
    """Unfilter PNG scanlines (None/Sub/Up/Avg/Paeth) and verify every unpacked indexed pixel < plte_entries."""
    row_bytes = (pw * bit_depth + 7) // 8
    stride = 1 + row_bytes
    prev_row = bytearray(row_bytes)
    for r in range(ph):
        row_start = offset + r * stride
        filt = raw_scanlines[row_start]
        if filt > 4:
            return False
        recon = bytearray(row_bytes)
        for i in range(row_bytes):
            x = raw_scanlines[row_start + 1 + i]
            a = recon[i - 1] if i >= 1 else 0  # bpp == 1 for all indexed bit depths (1, 2, 4, 8)
            b = prev_row[i]
            c = prev_row[i - 1] if i >= 1 else 0
            if filt == 0:
                recon[i] = x
            elif filt == 1:
                recon[i] = (x + a) & 0xFF
            elif filt == 2:
                recon[i] = (x + b) & 0xFF
            elif filt == 3:
                recon[i] = (x + ((a + b) >> 1)) & 0xFF
            else:
                recon[i] = (x + _png_paeth_predictor(a, b, c)) & 0xFF

        if bit_depth == 8:
            for col in range(pw):
                if recon[col] >= plte_entries:
                    return False
        elif bit_depth == 4:
            for col in range(pw):
                idx = (recon[col >> 1] >> (4 * (1 - (col & 1)))) & 0x0F
                if idx >= plte_entries:
                    return False
        elif bit_depth == 2:
            for col in range(pw):
                idx = (recon[col >> 2] >> (2 * (3 - (col & 3)))) & 0x03
                if idx >= plte_entries:
                    return False
        elif bit_depth == 1:
            for col in range(pw):
                idx = (recon[col >> 3] >> (7 - (col & 7))) & 0x01
                if idx >= plte_entries:
                    return False
        else:
            return False
        prev_row = recon
    return True


def _is_valid_png_blob(blob: bytes) -> bool:
    """Walk PNG chunks verifying IHDR, strict ISO/IEC 15948 PLTE & indexed pixels, scanlines, zlib IDAT, IEND, CRC32."""
    if len(blob) < 33 or not blob.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    pos = 8
    saw_ihdr = False
    saw_plte = False
    plte_entries = 0
    saw_iend = False
    saw_non_idat_after_idat = False
    idat_chunks: list[bytes] = []
    width = 0
    height = 0
    bit_depth = 0
    color_type = 0
    interlace = 0
    channels = 0
    chunk_index = 0
    while pos < len(blob):
        if pos + 12 > len(blob):
            return False
        chunk_len = struct.unpack_from(">I", blob, pos)[0]
        chunk_type = blob[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + chunk_len
        crc_end = data_end + 4
        if crc_end > len(blob):
            return False
        stored_crc = struct.unpack_from(">I", blob, data_end)[0]
        calc_crc = zlib.crc32(blob[pos + 4 : data_end]) & 0xFFFFFFFF
        if stored_crc != calc_crc:
            return False
        chunk_data = blob[data_start:data_end]
        if chunk_index == 0:
            if chunk_type != b"IHDR" or chunk_len != 13:
                return False
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            spec = _PNG_COLOR_TYPE_SPEC.get(color_type)
            if (
                width == 0
                or height == 0
                or spec is None
                or bit_depth not in spec[0]
                or comp != 0
                or flt != 0
                or interlace not in {0, 1}
            ):
                return False
            channels = spec[1]
            saw_ihdr = True
        elif chunk_type == b"PLTE":
            # ISO/IEC 15948 Section 11.2.3:
            # - Forbidden on grayscale (color_type 0 or 4)
            # - At most ONE PLTE chunk, strictly BEFORE first IDAT
            # - Length must be > 0, divisible by 3, <= 256 entries, and <= 2**bit_depth for color_type 3
            if saw_plte or idat_chunks or color_type in {0, 4}:
                return False
            if chunk_len == 0 or (chunk_len % 3) != 0:
                return False
            plte_entries = chunk_len // 3
            max_entries = (1 << bit_depth) if color_type == 3 else 256
            if plte_entries < 1 or plte_entries > 256 or plte_entries > max_entries:
                return False
            saw_plte = True
        elif chunk_type == b"IDAT":
            if saw_non_idat_after_idat:
                return False
            idat_chunks.append(chunk_data)
        elif chunk_type == b"IEND":
            if chunk_len != 0 or crc_end != len(blob):
                return False
            saw_iend = True
            break
        else:
            if idat_chunks:
                saw_non_idat_after_idat = True
        chunk_index += 1
        pos = crc_end

    if not saw_ihdr or not saw_iend or not idat_chunks:
        return False
    if color_type == 3 and not saw_plte:
        return False
    try:
        raw_scanlines = zlib.decompress(b"".join(idat_chunks))
    except Exception:
        return False

    # Verify exact decompressed byte count, valid scanline filter bytes (0..4), AND valid indexed palette entries!
    if interlace == 0:
        row_bytes = (width * channels * bit_depth + 7) // 8
        stride = 1 + row_bytes
        if len(raw_scanlines) != height * stride:
            return False
        if color_type == 3:
            return _verify_png_indexed_pass(
                raw_scanlines, 0, width, height, bit_depth, plte_entries
            )
        for r in range(height):
            if raw_scanlines[r * stride] > 4:
                return False
        return True

    # Adam7 interlaced scanline validation
    offset = 0
    for x0, y0, dx, dy in _PNG_ADAM7_PASSES:
        pw = (width - x0 + dx - 1) // dx if width > x0 else 0
        ph = (height - y0 + dy - 1) // dy if height > y0 else 0
        if pw <= 0 or ph <= 0:
            continue
        row_bytes = (pw * channels * bit_depth + 7) // 8
        stride = 1 + row_bytes
        if offset + (ph * stride) > len(raw_scanlines):
            return False
        if color_type == 3:
            if not _verify_png_indexed_pass(
                raw_scanlines, offset, pw, ph, bit_depth, plte_entries
            ):
                return False
        else:
            for r in range(ph):
                if raw_scanlines[offset + r * stride] > 4:
                    return False
        offset += ph * stride
    return offset == len(raw_scanlines)


def _is_valid_comfy_output_blob(rel_path: str, blob: bytes) -> bool:
    """Verify real binary format structure/magic for ComfyUI deliverables (rejects plain-text & corrupt PNG!)."""
    ext = PurePosixPath(rel_path).suffix.lower()
    if ext not in _COMFY_OUTPUT_EXTS or not blob:
        return False
    if ext in {".png", ".apng"}:
        return _is_valid_png_blob(blob)
    if ext in {".jpg", ".jpeg"}:
        return len(blob) >= 12 and blob.startswith(b"\xff\xd8\xff")
    if ext == ".webp":
        return len(blob) >= 12 and blob[:4] == b"RIFF" and blob[8:12] == b"WEBP"
    if ext == ".gif":
        return len(blob) >= 10 and blob[:6] in {b"GIF87a", b"GIF89a"}
    if ext in {".mp4", ".mov"}:
        return len(blob) >= 12 and blob[4:8] == b"ftyp"
    if ext in {".webm", ".mkv"}:
        return len(blob) >= 4 and blob[:4] == b"\x1a\x45\xdf\xa3"
    if ext == ".avi":
        return len(blob) >= 12 and blob[:4] == b"RIFF" and blob[8:12] == b"AVI "
    if ext == ".wav":
        return len(blob) >= 12 and blob[:4] == b"RIFF" and blob[8:12] == b"WAVE"
    if ext == ".flac":
        return len(blob) >= 4 and blob[:4] == b"fLaC"
    if ext == ".ogg":
        return len(blob) >= 4 and blob[:4] == b"OggS"
    if ext == ".mp3":
        return len(blob) >= 4 and (
            blob[:3] == b"ID3" or (blob[0] == 0xFF and (blob[1] & 0xE0) == 0xE0)
        )
    if ext in {".safetensors", ".latent"}:
        return _is_valid_lora_weight_blob("output.safetensors", blob)
    if ext == ".pt":
        return _is_valid_lora_weight_blob("output.pt", blob)
    return False


def validate_workload_archive(archive_bytes: bytes, *, job_type: str) -> tuple[bool, str]:
    """Strictly verify a retrieved workload `.tar.gz` bundle (Round 10 P0-02 & R8-NEW-02).

    Enforces:
    1. Complete, non-truncated gzip stream with valid 8-byte CRC32+ISIZE trailer and safe tar paths
       (rejects ZipSlip `..`, absolute paths, Windows drive letters, symlinks/hardlinks).
    2. Presence of valid JSON manifest (`artifact_manifest.json` for LoRA, `comfy_manifest.json` for ComfyUI)
       with a non-empty `files` dict mapping relative paths to 64-hex SHA-256 digests.
    3. Exact 1-to-1 membership: EVERY declared file exists, is non-empty, and matches its SHA-256 digest,
       AND ZERO undeclared extra members exist in the archive.
    4. Workload-specific real binary deliverables:
       - `lora_finetune`: at least one real binary weight file (valid `.safetensors` header+tensors,
         PyTorch ZIP/pickle weights, or GGUF — rejecting plain-text fakes, `trainer_state.json`,
         `scaler.pt`, `rng_state_*.pth`, `optimizer.pt`, `scheduler.pt`, `training_args.bin`).
       - `comfy_batch`: manifest status/completed (when present) must be `success`/`True` AND at least one
         verified real media/latent output file (rejects `log.txt`-only or manifest-only archives!).
    """
    expected_manifest = (
        "artifact_manifest.json" if job_type == "lora_finetune" else "comfy_manifest.json"
    )
    if not archive_bytes or len(archive_bytes) < 18 or archive_bytes[:2] != b"\x1f\x8b":
        return False, "Invalid or truncated gzip workload archive"

    # Full gzip decompression strictly validates the trailing 8-byte CRC32 + ISIZE trailer (rejects truncated trailers!)
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(archive_bytes), mode="rb") as gf:
            raw_tar = gf.read()
    except Exception as exc:
        return False, f"Corrupt or truncated gzip workload archive: {exc}"

    members_by_path: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
            for member in tf.getmembers():
                if member.issym() or member.islnk():
                    return False, f"Unsafe symlink/hardlink entry in workload archive: {member.name!r}"
                raw_unstripped = member.name.replace("\\", "/")
                if (
                    not raw_unstripped
                    or raw_unstripped.startswith("/")
                    or bool(re.match(r"^[a-zA-Z]:", raw_unstripped))
                    or ".." in PurePosixPath(raw_unstripped).parts
                ):
                    return False, f"Unsafe path in workload archive: {member.name!r}"
                raw_name = raw_unstripped
                while raw_name.startswith("./"):
                    raw_name = raw_name[2:]
                p = PurePosixPath(raw_name)
                if not raw_name or p.is_absolute() or ".." in p.parts:
                    return False, f"Unsafe path in workload archive: {member.name!r}"
                if not member.isfile():
                    continue
                norm_key = p.as_posix()
                if norm_key in members_by_path:
                    return False, f"Duplicate member path in workload archive: {norm_key!r}"
                fobj = tf.extractfile(member)
                if fobj is None:
                    return False, f"Unable to extract archive member: {member.name!r}"
                members_by_path[norm_key] = fobj.read()
    except Exception as exc:
        return False, f"Invalid tar workload archive: {exc}"

    manifest_raw = members_by_path.get(expected_manifest)
    if not manifest_raw:
        return False, f"Workload archive is missing required manifest '{expected_manifest}'"

    try:
        manifest = json.loads(manifest_raw.decode("utf-8"))
    except Exception as exc:
        return False, f"Workload manifest '{expected_manifest}' is not valid JSON: {exc}"

    if not isinstance(manifest, dict):
        return False, f"Workload manifest '{expected_manifest}' must be a JSON object"

    if job_type == "comfy_batch":
        if "status" in manifest and manifest.get("status") != "success":
            return False, f"ComfyUI manifest status is not success: {manifest.get('status')!r}"
        if "completed" in manifest and manifest.get("completed") is not True:
            return False, "ComfyUI manifest completed flag is not True"

    files_map = manifest.get("files")
    if not isinstance(files_map, dict) or not files_map:
        return False, f"Workload manifest '{expected_manifest}' declares no verified output files"

    verified_entries: list[tuple[str, bytes]] = []
    declared_member_paths: set[str] = {expected_manifest}
    for raw_rel, expected_hash in files_map.items():
        if not isinstance(raw_rel, str) or not raw_rel.strip():
            return False, "Manifest contains invalid empty file entry"
        if not isinstance(expected_hash, str) or not _SHA256_HEX_RE.match(expected_hash.strip()):
            return False, f"Manifest hash for '{raw_rel}' is not a valid SHA-256 digest"
        rel_unstripped = raw_rel.replace("\\", "/")
        if (
            not rel_unstripped
            or rel_unstripped.startswith("/")
            or bool(re.match(r"^[a-zA-Z]:", rel_unstripped))
            or ".." in PurePosixPath(rel_unstripped).parts
        ):
            return False, f"Manifest declares unsafe file path '{raw_rel}'"
        rel_clean = rel_unstripped
        while rel_clean.startswith("./"):
            rel_clean = rel_clean[2:]
        rel_posix = PurePosixPath(rel_clean)
        if not rel_clean or rel_posix.is_absolute() or ".." in rel_posix.parts:
            return False, f"Manifest declares unsafe file path '{raw_rel}'"
        rel_norm = rel_posix.as_posix()

        resolved_key: str | None = None
        if job_type == "comfy_batch":
            if f"outputs/{rel_norm}" in members_by_path:
                resolved_key = f"outputs/{rel_norm}"
            elif rel_norm in members_by_path:
                resolved_key = rel_norm
        else:
            if rel_norm in members_by_path:
                resolved_key = rel_norm
            elif f"outputs/{rel_norm}" in members_by_path:
                resolved_key = f"outputs/{rel_norm}"

        blob = members_by_path.get(resolved_key) if resolved_key is not None else None
        if not blob or resolved_key is None:
            return False, f"Manifest-declared deliverable '{rel_norm}' is missing or empty in archive"

        actual_hash = hashlib.sha256(blob).hexdigest()
        if actual_hash != expected_hash.strip().lower():
            return (
                False,
                f"SHA-256 digest mismatch for '{rel_norm}' (expected {expected_hash[:12]}..., got {actual_hash[:12]}...)",
            )
        if resolved_key in declared_member_paths:
            return False, f"Duplicate manifest entry resolving to '{resolved_key}'"
        declared_member_paths.add(resolved_key)
        verified_entries.append((rel_norm, blob))

    # Reject ANY undeclared extra member inside the archive (strict 1-to-1 manifest membership!)
    undeclared = sorted(set(members_by_path.keys()) - declared_member_paths)
    if undeclared:
        return (
            False,
            f"Workload archive contains undeclared member(s) not listed in '{expected_manifest}': {undeclared[:5]}",
        )

    if job_type == "lora_finetune":
        has_weight = any(
            _is_valid_lora_weight_blob(rel, blob) for rel, blob in verified_entries
        )
        if not has_weight:
            return (
                False,
                "LoRA archive contains no valid trained weight binaries (valid .safetensors/.bin/.pt/.pth/.gguf required; plain-text fakes and metadata files like trainer_state/scaler/rng_state are rejected)",
            )
    elif job_type == "comfy_batch":
        has_media = any(
            _is_valid_comfy_output_blob(rel, blob)
            for rel, blob in verified_entries
        )
        if not has_media:
            return (
                False,
                "ComfyUI archive contains no verified media/latent output binaries (valid PNG/JPEG/WEBP/GIF/MP4/WEBM/WAV/FLAC/OGG/safetensors magic required)",
            )

    return True, "ok"


def build_lora_training_overrides(
    payload: dict[str, Any],
    *,
    output_dir: str,
    model: str = "",
) -> dict[str, Any]:
    """Translate full v2 ExperimentSpec / JobPayload hyperparameters into LLaMA-Factory config keys.

    Losslessly preserves: model, finetuning_type (lora|full), lora_rank, fractional lora_alpha,
    rs_lora (use_rslora), target_modules (lora_target), quant (quantization_bit + bf16/fp16/fp32),
    seq_len (cutoff_len), batch_size (per_device_train_batch_size), gradient_accumulation_steps,
    learning_rate, num_epochs, lora_dropout, and use_cache=False.
    """
    raw_ft = str(
        payload.get("finetuning_type")
        or payload.get("training_mode")
        or payload.get("mode")
        or payload.get("task_type")
        or "lora"
    ).strip().lower()
    is_full_ft = raw_ft in {"full", "full_finetune"}
    finetuning_type = "full" if is_full_ft else "lora"

    lora_rank = int(payload.get("lora_rank") or payload.get("rank") or 16)
    raw_alpha = payload.get("lora_alpha") if payload.get("lora_alpha") is not None else payload.get("alpha")
    if raw_alpha is not None:
        alpha_f = float(raw_alpha)
        lora_alpha: int | float = int(alpha_f) if alpha_f.is_integer() else alpha_f
    else:
        lora_alpha = lora_rank * 2
    epochs = float(payload.get("num_epochs") or payload.get("epochs") or payload.get("num_train_epochs") or 3.0)
    lr = float(payload.get("learning_rate") or 2e-4)
    rs_lora = bool(payload.get("rs_lora", payload.get("use_rslora", False)))
    seq_len = int(payload.get("seq_len") or payload.get("cutoff_len") or 2048)
    batch_size = int(payload.get("batch_size") or payload.get("per_device_train_batch_size") or 2)
    grad_accum = int(payload.get("gradient_accumulation_steps") or 4)
    raw_targets = payload.get("target_modules") or payload.get("lora_target")
    if isinstance(raw_targets, (list, tuple)):
        lora_target = ",".join(str(m).strip() for m in raw_targets if str(m).strip()) or "q_proj,k_proj,v_proj,o_proj"
    elif isinstance(raw_targets, str) and raw_targets.strip():
        lora_target = raw_targets.strip()
    else:
        lora_target = "q_proj,k_proj,v_proj,o_proj"
    quant = str(payload.get("quant") or ("bf16" if is_full_ft else "nf4")).strip().lower()

    overrides: dict[str, Any] = {
        "stage": "sft",
        "do_train": True,
        "finetuning_type": finetuning_type,
        "output_dir": output_dir,
        "overwrite_output_dir": True,
        "cutoff_len": seq_len,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "num_train_epochs": epochs,
        "learning_rate": lr,
        "use_cache": False,
    }
    if not is_full_ft:
        overrides["lora_rank"] = lora_rank
        overrides["lora_alpha"] = lora_alpha
        overrides["use_rslora"] = rs_lora
        overrides["lora_target"] = lora_target
        if payload.get("lora_dropout") is not None:
            overrides["lora_dropout"] = float(payload["lora_dropout"])
    if model:
        overrides["model_name_or_path"] = model
    if not is_full_ft and quant in {"nf4", "int4", "q4", "fp4"}:
        overrides["quantization_bit"] = 4
        overrides["quantization_method"] = "bitsandbytes"
        overrides["bf16"] = False
        overrides["fp16"] = True
    elif not is_full_ft and quant in {"int8", "fp8"}:
        overrides["quantization_bit"] = 8
        overrides["quantization_method"] = "bitsandbytes"
    elif quant == "bf16":
        overrides["bf16"] = True
        overrides["fp16"] = False
    elif quant == "fp16":
        overrides["fp16"] = True
        overrides["bf16"] = False
    elif quant == "fp32":
        overrides["bf16"] = False
        overrides["fp16"] = False
    return overrides


def build_lora_cli_args(
    cli: str,
    overrides: dict[str, Any],
    *,
    dataset_dir: str | None = None,
    dataset_info_name: str | None = None,
) -> list[str]:
    """Build explicit `llamafactory-cli train` CLI args mirroring ALL ExperimentSpec overrides."""
    ft_type = str(overrides.get("finetuning_type", "lora"))
    args: list[str] = [
        cli,
        "train",
        "--model_name_or_path",
        str(overrides.get("model_name_or_path") or ""),
        "--stage",
        str(overrides.get("stage", "sft")),
        "--do_train",
        "true",
        "--finetuning_type",
        ft_type,
    ]
    if ft_type != "full":
        args.extend(
            [
                "--lora_rank",
                str(overrides["lora_rank"]),
                "--lora_alpha",
                str(overrides["lora_alpha"]),
                "--use_rslora",
                "true" if overrides.get("use_rslora") else "false",
                "--lora_target",
                str(overrides["lora_target"]),
            ]
        )
        if overrides.get("lora_dropout") is not None:
            args.extend(["--lora_dropout", str(overrides["lora_dropout"])])
    args.extend(
        [
            "--cutoff_len",
            str(overrides["cutoff_len"]),
            "--per_device_train_batch_size",
            str(overrides["per_device_train_batch_size"]),
            "--gradient_accumulation_steps",
            str(overrides["gradient_accumulation_steps"]),
            "--num_train_epochs",
            str(overrides["num_train_epochs"]),
            "--learning_rate",
            str(overrides["learning_rate"]),
            "--output_dir",
            str(overrides["output_dir"]),
            "--overwrite_output_dir",
            "true",
        ]
    )
    if overrides.get("quantization_bit") is not None:
        args.extend(["--quantization_bit", str(overrides["quantization_bit"])])
    if overrides.get("bf16"):
        args.extend(["--bf16", "true"])
    elif overrides.get("fp16"):
        args.extend(["--fp16", "true"])
    if dataset_dir and dataset_info_name:
        args.extend(["--dataset_dir", dataset_dir, "--dataset", dataset_info_name])
    return args


def patch_comfy_workflow(
    workflow: dict[str, Any], payload: dict[str, Any]
) -> dict[str, Any]:
    """Inject payload hyperparameters (`steps`, `cfg`, `seed`, `width`, `height`, `frames`, `batch_size`)
    into matching ComfyUI workflow graph nodes before submitting to `/prompt` (BE-P0-15)."""
    patched: dict[str, Any] = json.loads(json.dumps(workflow))
    steps = payload.get("steps") if payload.get("steps") is not None else payload.get("diffusion_steps")
    cfg = payload.get("cfg") if payload.get("cfg") is not None else payload.get("diffusion_cfg")
    seed = payload.get("seed") if payload.get("seed") is not None else payload.get("diffusion_seed")
    width = payload.get("width") if payload.get("width") is not None else payload.get("diffusion_width")
    height = payload.get("height") if payload.get("height") is not None else payload.get("diffusion_height")
    frames = payload.get("frames") if payload.get("frames") is not None else payload.get("diffusion_frames")
    batch_size = payload.get("batch_size")

    for node in patched.values():
        if not isinstance(node, dict):
            continue
        cls_name = str(node.get("class_type") or "")
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        if cls_name in {"KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced"} or "Sampler" in cls_name:
            if steps is not None and ("steps" in inputs or cls_name in {"KSampler", "KSamplerAdvanced"}):
                inputs["steps"] = int(steps)
            if cfg is not None and ("cfg" in inputs or cls_name in {"KSampler", "KSamplerAdvanced"}):
                inputs["cfg"] = float(cfg)
            if seed is not None:
                if "noise_seed" in inputs:
                    inputs["noise_seed"] = int(seed)
                elif "seed" in inputs or cls_name == "KSampler":
                    inputs["seed"] = int(seed)
        if "Latent" in cls_name:
            if width is not None and "width" in inputs:
                inputs["width"] = int(width)
            if height is not None and "height" in inputs:
                inputs["height"] = int(height)
            if frames is not None:
                if "length" in inputs:
                    inputs["length"] = int(frames)
                elif "frames" in inputs:
                    inputs["frames"] = int(frames)
            if batch_size is not None and "batch_size" in inputs:
                inputs["batch_size"] = int(batch_size)
    return patched


class CliColabProvider:
    """Real Google Colab provider aligned with `google-colab-cli 0.8.1` contracts."""

    name: str = "cli"
    is_mock: bool = False

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _build_env(self) -> dict[str, str]:
        """Construct a minimal, allowlisted subprocess environment (strips control-plane secrets)."""
        env: dict[str, str] = {}
        for key in _SAFE_SUBPROCESS_ENV_KEYS:
            val = os.environ.get(key)
            if val is not None:
                env[key] = val
        env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
        env.setdefault("COLAB_CLI_RETRY_BACKOFF", "2")

        if self.settings.http_proxy:
            env["HTTP_PROXY"] = self.settings.http_proxy
            env["http_proxy"] = self.settings.http_proxy
        if self.settings.https_proxy:
            env["HTTPS_PROXY"] = self.settings.https_proxy
            env["https_proxy"] = self.settings.https_proxy
        if self.settings.keyring_backend:
            env["PYTHON_KEYRING_BACKEND"] = self.settings.keyring_backend
        if self.settings.colab_config_dir is not None:
            env["COLAB_CONFIG_DIR"] = str(self.settings.colab_config_dir)
        return env

    def _resolve_cli_binary(self) -> str:
        resolved = shutil.which(self.settings.colab_cli_bin)
        if not resolved:
            raise ConfigError(
                f"Colab CLI executable '{self.settings.colab_cli_bin}' not found in PATH. "
                "Install `google-colab-cli>=0.8.1` or run with COLAB_MOCK_MODE=1."
            )
        return resolved

    async def _run(
        self,
        args: list[str],
        *,
        action: str,
        timeout_s: float | None = None,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
    ) -> ExecResult:
        cli_bin = self._resolve_cli_binary()
        started = time.monotonic()

        spawn_kwargs: dict[str, Any] = {
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "env": self._build_env(),
        }
        if os.name == "posix":
            spawn_kwargs["start_new_session"] = True
        elif hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
            spawn_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        proc = await asyncio.create_subprocess_exec(cli_bin, *args, **spawn_kwargs)
        effective_timeout = timeout_s if timeout_s is not None else self.settings.exec_timeout_s

        async def _kill_tree_and_reap() -> None:
            if proc.returncode is None:
                try:
                    if os.name == "posix" and proc.pid:
                        os.killpg(proc.pid, signal.SIGKILL)
                    elif os.name == "nt" and proc.pid:
                        tk = await asyncio.create_subprocess_exec(
                            "taskkill",
                            "/F",
                            "/T",
                            "/PID",
                            str(proc.pid),
                            stdout=asyncio.subprocess.DEVNULL,
                            stderr=asyncio.subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        )
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(tk.wait(), timeout=4.0)
                        if proc.returncode is None:
                            proc.kill()
                    else:
                        proc.kill()
                except ProcessLookupError:
                    pass
                except Exception:
                    with contextlib.suppress(Exception):
                        proc.kill()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(proc.wait(), timeout=3.0)

        try:
            if on_stdout_line is not None and proc.stdout is not None and proc.stderr is not None:
                async def _emit_out(line: str) -> None:
                    await on_stdout_line(line)

                async def _emit_err(line: str) -> None:
                    await on_stdout_line(f"[stderr] {line}")

                async def _drain_both() -> tuple[str, str]:
                    assert proc.stdout is not None and proc.stderr is not None
                    out_lines, err_lines = await asyncio.gather(
                        ProcessRunner.read_stream_chunked(proc.stdout, on_line=_emit_out),
                        ProcessRunner.read_stream_chunked(proc.stderr, on_line=_emit_err),
                    )
                    await proc.wait()
                    return (
                        "\n".join(out_lines) + ("\n" if out_lines else ""),
                        "\n".join(err_lines) + ("\n" if err_lines else ""),
                    )

                stdout, stderr = await asyncio.wait_for(_drain_both(), timeout=effective_timeout)
            else:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(), timeout=effective_timeout
                )
                stdout = stdout_b.decode("utf-8", errors="replace")
                stderr = stderr_b.decode("utf-8", errors="replace")
        except asyncio.TimeoutError as exc:
            await asyncio.shield(_kill_tree_and_reap())
            if action == "allocate":
                raise AllocationOutcomeUnknownError(
                    f"Colab CLI timed out after {effective_timeout:.1f}s during allocate; verify runtime inventory before retrying",
                    details={
                        "action": action,
                        "timeout_s": effective_timeout,
                        "ambiguous_allocation": True,
                    },
                ) from exc
            raise ProviderTimeoutError(
                f"Colab CLI timed out after {effective_timeout:.1f}s during {action}",
                details={
                    "action": action,
                    "timeout_s": effective_timeout,
                    "ambiguous_allocation": False,
                },
            ) from exc
        except BaseException:
            await asyncio.shield(_kill_tree_and_reap())
            raise

        elapsed_ms = int((time.monotonic() - started) * 1000)
        return ExecResult(
            exit_code=int(proc.returncode or 0),
            stdout=stdout,
            stderr=stderr,
            duration_ms=elapsed_ms,
        )

    async def validate_config(self) -> None:
        self._resolve_cli_binary()
        if self.settings.keyring_backend:
            mod_name = self.settings.keyring_backend.rsplit(".", 1)[0]
            if mod_name and importlib.util.find_spec(mod_name) is None:
                raise ConfigError(
                    f"Configured keyring backend module '{mod_name}' is not installed. "
                    "Install it or unset COLAB_KEYRING_BACKEND / PYTHON_KEYRING_BACKEND."
                )
        res = await self._run(["usage"], action="validate_config", timeout_s=15.0)
        if res.exit_code != 0:
            raise classify_cli_error(res.exit_code, res.stdout, res.stderr, action="validate_config")

    async def get_usage(self) -> UsageInfo:
        res = await self._run(["usage"], action="get_usage", timeout_s=20.0)
        if res.exit_code != 0:
            raise classify_cli_error(res.exit_code, res.stdout, res.stderr, action="get_usage")
        return parse_cli_usage_output(res.stdout)

    async def list_runtimes(self) -> list[RuntimeAssignment]:
        res = await self._run(["sessions"], action="list_runtimes", timeout_s=20.0)
        if res.exit_code != 0:
            raise classify_cli_error(res.exit_code, res.stdout, res.stderr, action="list_runtimes")
        return parse_cli_sessions_output(res.stdout)

    async def allocate(
        self,
        *,
        name: str,
        accelerator: str,
        high_mem: bool = False,
        request_key: str | None = None,
    ) -> RuntimeAssignment:
        acc = accelerator.upper()
        if acc not in GPU_BY_ID:
            raise ConfigError(f"Unsupported accelerator: {accelerator}")

        # Capture pre-allocation inventory snapshot BEFORE `colab start` so endpoint-less
        # `Session READY.` fallback ONLY adopts a unique newly-appeared runtime matching `acc`!
        pre_ids: set[str] | None = None
        try:
            pre_inv = await self.list_runtimes()
            pre_ids = {rt.provider_id for rt in pre_inv}
        except Exception:
            pre_ids = None

        args = ["start", "--session", name, "--gpu", acc]
        if high_mem:
            args.append("--high-mem")
        res = await self._run(
            args, action="allocate", timeout_s=self.settings.allocate_timeout_s
        )
        if res.exit_code != 0:
            combined_out = redact_sensitive(f"{res.stderr}\n{res.stdout}".strip())
            is_deterministic_pre = (
                not _is_signal_termination(res.exit_code)
                and not _AMBIGUOUS_ALLOC_PHRASE_RE.search(combined_out)
                and not _TIMEOUT_PHRASE_RE.search(combined_out)
                and _has_deterministic_pre_dispatch_error(combined_out)
            )
            raise classify_cli_error(
                res.exit_code,
                res.stdout,
                res.stderr,
                action="allocate",
                dispatched=not is_deterministic_pre,
            )

        provider_id: str | None = None
        endpoint: str | None = None
        ssh_host: str | None = None
        ssh_port: int | None = None
        observed_acc: str | None = None

        text = res.stdout.strip()
        if text.startswith("{"):
            try:
                data = json.loads(text)
                if isinstance(data, dict):
                    raw_pid = data.get("id") or data.get("endpoint")
                    pid_clean = raw_pid.strip() if isinstance(raw_pid, str) else ""
                    if pid_clean and _VALID_ENDPOINT_RE.match(pid_clean):
                        provider_id = pid_clean
                        endpoint = str(data.get("endpoint") or provider_id)
                        ssh_host = data.get("ssh_host")
                        ssh_port = data.get("ssh_port")
                        raw_acc = data.get("accelerator") or data.get("gpu") or data.get("hardware")
                        raw_var = str(data.get("variant") or "").strip().upper()
                        if raw_acc:
                            observed_acc = _normalize_hardware_token(str(raw_acc))
                        elif raw_var == "DEFAULT":
                            observed_acc = "CPU"
                        else:
                            observed_acc = "UNKNOWN"
            except json.JSONDecodeError:
                pass
        else:
            # Parse ONLY structured session-grammar lines AND preserve observed hardware (NEVER fabricate requested `acc`!)
            for raw_ln in text.splitlines():
                m = _CLI_081_SESSION_RE.match(raw_ln.strip())
                if m and (m.group("hardware") or m.group("variant")):
                    ep = m.group("endpoint").strip()
                    if ep and _VALID_ENDPOINT_RE.match(ep):
                        provider_id = ep
                        endpoint = ep
                        raw_hw = (m.group("hardware") or "").strip()
                        raw_var = (m.group("variant") or "").strip().upper()
                        if raw_hw:
                            observed_acc = _normalize_hardware_token(raw_hw)
                        elif raw_var == "DEFAULT":
                            observed_acc = "CPU"
                        else:
                            observed_acc = "UNKNOWN"
                        break

        # Standard google-colab-cli 0.8.1 prints `[colab] Session READY.` without endpoint:
        # verify exact NEW endpoint via `colab status --session <name>` then `colab sessions`,
        # strictly requiring pre_ids diff AND exact requested accelerator match (Round 10 P0 NEW-01!).
        if not provider_id:
            if pre_ids is not None:
                try:
                    st_res = await self._run(
                        ["status", "--session", name], action="allocate_verify", timeout_s=15.0
                    )
                    if st_res.exit_code == 0 and st_res.stdout.strip():
                        parsed = parse_cli_sessions_output(st_res.stdout)
                        matches = [
                            rt
                            for rt in parsed
                            if rt.name == name
                            and rt.provider_id not in pre_ids
                            and rt.accelerator.strip().upper() == acc
                        ]
                        if len(matches) == 1:
                            return matches[0]
                except Exception:
                    pass

                try:
                    active = await self.list_runtimes()
                    matches = [
                        rt
                        for rt in active
                        if rt.name == name
                        and rt.provider_id not in pre_ids
                        and rt.accelerator.strip().upper() == acc
                    ]
                    if len(matches) == 1:
                        return matches[0]
                except Exception:
                    pass

            # Signal ambiguous post-allocation identity so SessionService persists CLEANUP_PENDING!
            raise ProviderError(
                f"Colab start exited 0 for '{name}' but a newly created {acc} runtime identity could not be verified.",
                code="allocation_identity_missing",
                status_code=502,
                retryable=False,
                details={
                    "session": name,
                    "accelerator": acc,
                    "ambiguous_allocation": True,
                },
            )

        # Round 11 P0: If endpoint-bearing output omitted Hardware metadata (`UNKNOWN`),
        # attempt to verify real observed hardware for THIS exact provider_id via status/inventory;
        # NEVER substitute requested `acc` (prevents billing L4 at 1.10 CU/hr)!
        if not observed_acc or observed_acc == "UNKNOWN":
            try:
                st_res = await self._run(
                    ["status", "--session", name], action="allocate_verify_hw", timeout_s=15.0
                )
                if st_res.exit_code == 0 and st_res.stdout.strip():
                    parsed = parse_cli_sessions_output(st_res.stdout)
                    for rt in parsed:
                        if rt.provider_id == provider_id and rt.accelerator.strip().upper() not in {"", "UNKNOWN"}:
                            observed_acc = rt.accelerator.strip().upper()
                            break
            except Exception:
                pass

        if not observed_acc or observed_acc == "UNKNOWN":
            try:
                active = await self.list_runtimes()
                for rt in active:
                    if rt.provider_id == provider_id and rt.accelerator.strip().upper() not in {"", "UNKNOWN"}:
                        observed_acc = rt.accelerator.strip().upper()
                        break
            except Exception:
                pass

        final_acc = observed_acc or "UNKNOWN"
        final_spec = GPU_BY_ID.get(final_acc)
        return RuntimeAssignment(
            provider_id=str(provider_id),
            name=name,
            accelerator=final_acc,
            high_mem=high_mem,
            status="RUNNING",
            endpoint=endpoint,
            ssh_host=ssh_host,
            ssh_port=ssh_port,
            created_at=now_ms(),
            rate_per_hour=final_spec.rate_per_hour if final_spec else 0.0,
            vram_total_mb=float(final_spec.vram_gb * 1024) if final_spec else 0.0,
        )

    async def terminate(self, provider_id: str, *, name: str | None = None) -> None:
        # ALWAYS prefer immutable endpoint/provider_id over mutable session name (`colab stop -s <endpoint>`!)
        target = (provider_id or "").strip() or (name or "").strip()
        res = await self._run(
            ["stop", "--session", target],
            action="terminate",
            timeout_s=self.settings.stop_timeout_s,
        )
        if res.exit_code != 0:
            err = classify_cli_error(res.exit_code, res.stdout, res.stderr, action="terminate")
            if isinstance(err, NotFoundError):
                return
            if not isinstance(err, (AuthError, ConfigError)):
                raise TerminationError(err.message, details=err.details)
            raise err

    async def probe_telemetry(
        self, provider_id: str, *, name: str | None = None
    ) -> TelemetrySample | None:
        try:
            res = await self.exec_command(
                provider_id, NVIDIA_SMI_QUERY, name=name, timeout_s=15.0
            )
        except Exception:
            return None
        if res.exit_code != 0:
            return None
        return parse_nvidia_smi_csv(res.stdout)

    async def exec_command(
        self,
        provider_id: str,
        command: str,
        *,
        name: str | None = None,
        timeout_s: float = 60.0,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
    ) -> ExecResult:
        target = name or provider_id
        res = await self._run(
            ["ssh", "--session", target, "--", "bash", "-lc", command],
            action="exec",
            timeout_s=timeout_s,
            on_stdout_line=on_stdout_line,
        )
        return res

    @staticmethod
    def _validate_content_path(remote_path: str, *, allow_root: bool = True) -> str:
        raw = str(remote_path or "")
        if not raw or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw) or "\\" in raw:
            raise ConfigError(f"Invalid remote path: {remote_path!r}")
        if not raw.startswith("/"):
            raise ConfigError(f"Remote path must start with '/content': {remote_path!r}")
        raw_parts = raw.split("/")
        if ".." in raw_parts:
            raise ConfigError(f"Path traversal ('..') is forbidden: {remote_path!r}")
        normalized = str(PurePosixPath(raw))
        if normalized != "/content" and not normalized.startswith("/content/"):
            raise ConfigError(f"Remote path must reside under '/content': {remote_path!r}")
        if not allow_root and normalized == "/content":
            raise ConfigError("Refusing destructive operation on '/content' root directory")
        return normalized

    @staticmethod
    def _validate_transfer_path(remote_path: str) -> str:
        raw = str(remote_path or "")
        if (
            not raw
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw)
            or "\\" in raw
            or raw.startswith("-")
        ):
            raise ConfigError(f"Invalid remote transfer path: {remote_path!r}")
        if ".." in raw.split("/"):
            raise ConfigError(f"Path traversal ('..') is forbidden: {remote_path!r}")
        if raw.startswith("/"):
            if raw != "/content" and not raw.startswith("/content/"):
                raise ConfigError(
                    f"Remote transfer path must reside under '/content': {remote_path!r}"
                )
            normalized = str(PurePosixPath(raw))
            if normalized != "/content" and not normalized.startswith("/content/"):
                raise ConfigError(
                    f"Remote transfer path must reside under '/content': {remote_path!r}"
                )
            return normalized
        if raw != "content" and not raw.startswith("content/"):
            raise ConfigError(
                f"Remote transfer path must reside under 'content' or '/content': {remote_path!r}"
            )
        normalized = str(PurePosixPath(raw))
        if normalized != "content" and not normalized.startswith("content/"):
            raise ConfigError(
                f"Remote transfer path must reside under 'content' or '/content': {remote_path!r}"
            )
        return normalized

    @staticmethod
    def _validate_local_path(local_path: Path | str) -> Path:
        raw = str(local_path)
        if (
            not raw
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw)
            or raw.startswith("-")
        ):
            raise ConfigError(f"Invalid local transfer path: {local_path!r}")
        abs_path = os.path.abspath(raw)
        if abs_path.startswith("-"):
            raise ConfigError(f"Invalid local transfer path: {local_path!r}")
        return Path(abs_path)

    async def list_files(
        self,
        provider_id: str,
        path: str = "/content",
        *,
        name: str | None = None,
    ) -> list[dict[str, Any]]:
        clean_path = self._validate_content_path(path, allow_root=True)
        py_code = (
            "import json, os, stat, sys\n"
            f"target = {json.dumps(clean_path)}\n"
            "real = os.path.realpath(target)\n"
            "if real != '/content' and not real.startswith('/content/'):\n"
            "    sys.stderr.write(f'Symlink escape outside /content blocked: {target}\\n')\n"
            "    sys.exit(3)\n"
            "if not os.path.isdir(real):\n"
            "    sys.stderr.write(f'Directory not found: {target}\\n')\n"
            "    sys.exit(2)\n"
            "entries = []\n"
            "with os.scandir(real) as it:\n"
            "    for e in it:\n"
            "        try:\n"
            "            st = e.stat(follow_symlinks=False)\n"
            "            is_dir = stat.S_ISDIR(st.st_mode)\n"
            "            size = 0 if is_dir else int(st.st_size)\n"
            "            mtime_ms = int(st.st_mtime * 1000)\n"
            "        except OSError:\n"
            "            continue\n"
            "        entries.append({'name': e.name, 'path': os.path.join(target, e.name), "
            "'is_dir': is_dir, 'size': size, 'mtime_ms': mtime_ms})\n"
            "entries.sort(key=lambda x: (0 if x['is_dir'] else 1, x['name'].lower()))\n"
            "print(json.dumps(entries))\n"
        )
        res = await self.exec_command(
            provider_id,
            f"python3 -c {shlex.quote(py_code)}",
            name=name,
            timeout_s=30.0,
        )
        if res.exit_code != 0:
            raise classify_cli_error(res.exit_code, res.stdout, res.stderr, action="list_files")
        raw_out = (res.stdout or "").strip()
        try:
            data = json.loads(raw_out)
        except json.JSONDecodeError as exc:
            raise ProviderError(
                f"Remote file listing returned invalid JSON for '{clean_path}'",
                code="invalid_response",
                status_code=502,
                retryable=True,
                details={"path": clean_path},
            ) from exc
        if not isinstance(data, list):
            raise ProviderError(
                f"Remote file listing returned unexpected payload type for '{clean_path}'",
                code="invalid_response",
                status_code=502,
                retryable=True,
                details={"path": clean_path},
            )
        normalized_items: list[dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            normalized_items.append(
                {
                    "name": str(item.get("name", "")),
                    "path": str(item.get("path", "")),
                    "is_dir": bool(item.get("is_dir", False)),
                    "size": int(item.get("size", 0) or 0),
                    "mtime_ms": int(item.get("mtime_ms", 0) or 0),
                }
            )
        normalized_items.sort(key=lambda x: (0 if x["is_dir"] else 1, x["name"].lower()))
        return normalized_items

    async def upload_file(
        self,
        provider_id: str,
        local_path: Path | str,
        remote_path: str,
        *,
        name: str | None = None,
    ) -> None:
        clean_remote = self._validate_transfer_path(remote_path)
        clean_local = self._validate_local_path(local_path)
        target = (name or "").strip() or (provider_id or "").strip()
        res = await self._run(
            ["upload", "--session", target, str(clean_local), clean_remote],
            action="upload",
            timeout_s=180.0,
        )
        if res.exit_code != 0:
            raise classify_cli_error(res.exit_code, res.stdout, res.stderr, action="upload")

    async def download_file(
        self,
        provider_id: str,
        remote_path: str,
        local_path: Path | str,
        *,
        name: str | None = None,
        read_bytes: bool = True,
    ) -> bytes | None:
        clean_remote = self._validate_transfer_path(remote_path)
        dst = self._validate_local_path(local_path)
        target = (name or "").strip() or (provider_id or "").strip()
        dst.parent.mkdir(parents=True, exist_ok=True)
        res = await self._run(
            ["download", "--session", target, clean_remote, str(dst)],
            action="download",
            timeout_s=180.0,
        )
        if res.exit_code != 0 or not dst.is_file():
            with contextlib.suppress(OSError):
                dst.unlink(missing_ok=True)
            return None
        if not read_bytes:
            return b""
        return dst.read_bytes()

    async def delete_file(
        self,
        provider_id: str,
        remote_path: str,
        *,
        name: str | None = None,
    ) -> None:
        clean_remote = self._validate_content_path(remote_path, allow_root=False)
        target = (name or "").strip() or (provider_id or "").strip()
        res = await self._run(
            ["rm", "--session", target, clean_remote],
            action="delete_file",
            timeout_s=30.0,
        )
        if res.exit_code != 0:
            raise classify_cli_error(res.exit_code, res.stdout, res.stderr, action="delete_file")

    async def deploy_recipe(
        self,
        provider_id: str,
        recipe_id: str,
        *,
        name: str | None = None,
        on_stage: Callable[[str, str, int], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        if on_stage:
            await on_stage("preflight", f"Preparing remote bootstrap for {recipe_id}", 15)
        bootstrap_path = self.settings.resolve_bootstrap_script()
        if bootstrap_path is None or not bootstrap_path.exists():
            raise ConfigError(
                f"Bootstrap script 'remote_bootstrap_webui.py' not found (checked {self.settings.recipes_dir})."
            )

        target = name or provider_id
        if on_stage:
            await on_stage("uploading", "Uploading remote bootstrap script to Colab VM", 35)
        # Align with colab_cli/commands/automation.py:344-346: Contents API path `content/...` -> VM shell `/content/...`!
        bootstrap_contents_path = "content/colab_easy2use/remote_bootstrap_webui.py"
        bootstrap_shell_path = f"/{bootstrap_contents_path}"
        await self.exec_command(
            provider_id,
            "mkdir -p /content/colab_easy2use",
            name=target,
            timeout_s=30.0,
        )
        await self.upload_file(provider_id, bootstrap_path, bootstrap_contents_path, name=target)

        if on_stage:
            await on_stage("installing", f"Launching {recipe_id} on remote VM", 65)
        cmd = f"python3 {shlex.quote(bootstrap_shell_path)} --tool {shlex.quote(recipe_id)}"
        exec_res = await self.exec_command(provider_id, cmd, name=target, timeout_s=600.0)
        if exec_res.exit_code != 0:
            raise ProviderError(
                f"Recipe {recipe_id} bootstrap failed (exit {exec_res.exit_code}).",
                details={"recipe_id": recipe_id, "exit_code": exec_res.exit_code},
            )

        if on_stage:
            await on_stage("ready", f"{recipe_id} is running on remote Colab VM", 100)
        return {"recipe_id": recipe_id, "status": "running", "output": exec_res.stdout[-2000:]}

    async def run_job(
        self,
        provider_id: str,
        job: dict[str, Any],
        *,
        name: str | None = None,
        on_progress: Callable[[float, str], Awaitable[None]] | None = None,
    ) -> ExecResult:
        job_id = str(job.get("id") or "job")
        job_type = str(job.get("job_type", "custom_python"))
        payload = job.get("payload") or {}
        timeout_s = float(payload.get("timeout_s") or (self.settings.default_max_runtime_minutes * 60))
        remote_artifact_path: str | None = None
        artifact_required: bool = False
        artifact_archive_required: bool = False

        if on_progress:
            await on_progress(10.0, f"Dispatching {job_type} job to Colab runtime")

        if job_type == "custom_python":
            script = str(payload.get("script") or payload.get("command_or_target") or "").strip()
            if not script:
                raise ConfigError("custom_python job requires payload.script")
            cmd = f"python3 -c {shlex.quote(script)}"
            if payload.get("artifact_path"):
                raw_ap = str(payload["artifact_path"]).strip().lstrip("/")
                remote_artifact_path = raw_ap
                artifact_required = True

        elif job_type == "hf_download":
            repo_id = str(payload.get("repo_id") or payload.get("command_or_target") or "").strip()
            if not repo_id:
                raise ConfigError("hf_download job requires payload.repo_id")
            remote_artifact_path = f"content/colab_easy2use/artifacts/{job_id}_hf_manifest.json"
            manifest_shell_path = f"/{remote_artifact_path}"
            artifact_required = True
            py_code = (
                "import hashlib, json, pathlib; "
                "from huggingface_hub import snapshot_download; "
                f"out = pathlib.Path(snapshot_download({json.dumps(repo_id)})); "
                "files = sorted(str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()); "
                f"mp = pathlib.Path({json.dumps(manifest_shell_path)}); mp.parent.mkdir(parents=True, exist_ok=True); "
                "mp.write_text(json.dumps({'repo': str(out), 'files': files}, sort_keys=True), encoding='utf-8'); "
                "print(str(out))"
            )
            cmd = f"python3 -c {shlex.quote(py_code)}"

        elif job_type == "lora_finetune":
            model = str(
                payload.get("model")
                or payload.get("model_id")
                or payload.get("command_or_target")
                or ""
            ).strip()
            config_path = str(payload.get("config_path") or "").strip()
            inline_yaml = str(payload.get("llamafactory_yaml") or "").strip()
            if not model and not config_path and not inline_yaml:
                raise ConfigError("lora_finetune job requires payload.model or payload.config_path")

            remote_dataset_shell_path = ""
            dataset_content = job.get("_dataset_content")
            dataset_name = str(job.get("_dataset_name") or job.get("dataset_id") or "custom_ds")
            dataset_fmt = str(job.get("_dataset_format") or "alpaca").strip().lower()
            if isinstance(dataset_content, str) and dataset_content.strip():
                # Prepare exact VM path `/content/colab_easy2use/datasets` matching Contents API `content/colab_easy2use/datasets`!
                await self.exec_command(
                    provider_id,
                    "mkdir -p /content/colab_easy2use/datasets /content/colab_easy2use/outputs",
                    name=name,
                    timeout_s=30.0,
                )
                contents_ds_path = f"content/colab_easy2use/datasets/{job_id}.jsonl"
                remote_dataset_shell_path = f"/{contents_ds_path}"
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".jsonl", encoding="utf-8", delete=False
                ) as tf:
                    tf.write(dataset_content)
                    tmp_ds_path = Path(tf.name)
                try:
                    await self.upload_file(provider_id, tmp_ds_path, contents_ds_path, name=name)
                finally:
                    tmp_ds_path.unlink(missing_ok=True)

            output_dir = f"/content/colab_easy2use/outputs/{job_id}"
            overrides_dict = build_lora_training_overrides(
                payload, output_dir=output_dir, model=model
            )
            manifest_shell_path = f"{output_dir}/artifact_manifest.json"
            remote_artifact_path = f"content/colab_easy2use/outputs/{job_id}/adapter_artifacts.tar.gz"
            archive_shell_path = f"/{remote_artifact_path}"
            merged_cfg_path = f"{output_dir}/merged_train_config.yaml"
            artifact_required = True
            artifact_archive_required = True

            # Pinned LLaMA-Factory parser.py:55-70 ONLY loads YAML config when supplied as the SOLE arg!
            # Losslessly inject ALL v2 ExperimentSpec hyperparams (finetuning_type, lora_rank, fractional
            # lora_alpha, use_rslora, lora_target, quantization_bit stripping on bf16/fp16/fp32, jsonl columns).
            py_code = "\n".join(
                [
                    "import hashlib, json, pathlib, shutil, subprocess, sys, tarfile",
                    "cli = shutil.which('llamafactory-cli')",
                    "if not cli:",
                    "    sys.exit('llamafactory-cli not installed on runtime')",
                    f"cfg = {json.dumps(config_path)}",
                    f"inline_yaml = {json.dumps(inline_yaml)}",
                    f"model = {json.dumps(model)}",
                    f"ds_path = {json.dumps(remote_dataset_shell_path)}",
                    f"ds_name = {json.dumps(dataset_name)}",
                    f"ds_fmt = {json.dumps(dataset_fmt)}",
                    f"out_dir = pathlib.Path({json.dumps(output_dir)})",
                    "out_dir.mkdir(parents=True, exist_ok=True)",
                    f"overrides = json.loads({json.dumps(json.dumps(overrides_dict))})",
                    f"merged_yaml = pathlib.Path({json.dumps(merged_cfg_path)})",
                    "ds_dir = None",
                    "ds_info_name = None",
                    "if ds_path:",
                    "    ds_dir = str(pathlib.Path(ds_path).parent)",
                    "    ds_info_name = 'colab_ds'",
                    "    entry = {'file_name': pathlib.Path(ds_path).name}",
                    "    if ds_fmt == 'sharegpt':",
                    "        entry['formatting'] = 'sharegpt'",
                    "    elif ds_fmt == 'jsonl':",
                    "        first_obj = None",
                    "        for raw_ln in pathlib.Path(ds_path).read_text(encoding='utf-8').splitlines():",
                    "            if raw_ln.strip():",
                    "                try:",
                    "                    first_obj = json.loads(raw_ln)",
                    "                except Exception:",
                    "                    first_obj = None",
                    "                break",
                    "        if isinstance(first_obj, dict):",
                    "            if 'messages' in first_obj:",
                    "                entry['formatting'] = 'sharegpt'",
                    "                entry['columns'] = {'messages': 'messages'}",
                    "            elif 'conversations' in first_obj:",
                    "                entry['formatting'] = 'sharegpt'",
                    "                entry['columns'] = {'messages': 'conversations'}",
                    "            elif 'instruction' in first_obj:",
                    "                entry['formatting'] = 'alpaca'",
                    "            elif 'prompt' in first_obj and 'response' in first_obj:",
                    "                entry['columns'] = {'prompt': 'prompt', 'response': 'response'}",
                    "            elif 'text' in first_obj:",
                    "                entry['columns'] = {'prompt': 'text'}",
                    "    pathlib.Path(ds_dir, 'dataset_info.json').write_text(json.dumps({ds_info_name: entry}), encoding='utf-8')",
                    "if cfg or inline_yaml:",
                    "    import yaml",
                    "    base_cfg = yaml.safe_load(pathlib.Path(cfg).read_text(encoding='utf-8')) if cfg else yaml.safe_load(inline_yaml)",
                    "    base_cfg = base_cfg or {}",
                    "    if overrides.get('quantization_bit') is None:",
                    "        base_cfg.pop('quantization_bit', None)",
                    "        base_cfg.pop('quantization_method', None)",
                    "    if overrides.get('finetuning_type') == 'full':",
                    "        for lk in ('lora_rank', 'lora_alpha', 'use_rslora', 'lora_target', 'lora_dropout'):",
                    "            base_cfg.pop(lk, None)",
                    "    base_cfg.update(overrides)",
                    "    if ds_dir and ds_info_name:",
                    "        base_cfg['dataset_dir'] = ds_dir",
                    "        base_cfg['dataset'] = ds_info_name",
                    "    merged_yaml.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding='utf-8')",
                    "    args = [cli, 'train', str(merged_yaml)]",
                    "else:",
                    "    ft_type = str(overrides.get('finetuning_type', 'lora'))",
                    "    args = [",
                    "        cli, 'train',",
                    "        '--model_name_or_path', str(overrides.get('model_name_or_path', model)),",
                    "        '--stage', str(overrides.get('stage', 'sft')), '--do_train', 'true', '--finetuning_type', ft_type,",
                    "    ]",
                    "    if ft_type != 'full':",
                    "        args.extend([",
                    "            '--lora_rank', str(overrides['lora_rank']),",
                    "            '--lora_alpha', str(overrides['lora_alpha']),",
                    "            '--use_rslora', 'true' if overrides.get('use_rslora') else 'false',",
                    "            '--lora_target', str(overrides['lora_target']),",
                    "        ])",
                    "        if overrides.get('lora_dropout') is not None:",
                    "            args.extend(['--lora_dropout', str(overrides['lora_dropout'])])",
                    "    args.extend([",
                    "        '--cutoff_len', str(overrides['cutoff_len']),",
                    "        '--per_device_train_batch_size', str(overrides['per_device_train_batch_size']),",
                    "        '--gradient_accumulation_steps', str(overrides['gradient_accumulation_steps']),",
                    "        '--num_train_epochs', str(overrides['num_train_epochs']),",
                    "        '--learning_rate', str(overrides['learning_rate']),",
                    "        '--output_dir', str(out_dir), '--overwrite_output_dir', 'true',",
                    "    ])",
                    "    if overrides.get('quantization_bit') is not None:",
                    "        args.extend(['--quantization_bit', str(overrides['quantization_bit'])])",
                    "    if overrides.get('bf16'):",
                    "        args.extend(['--bf16', 'true'])",
                    "    elif overrides.get('fp16'):",
                    "        args.extend(['--fp16', 'true'])",
                    "    if ds_dir and ds_info_name:",
                    "        args.extend(['--dataset_dir', ds_dir, '--dataset', ds_info_name])",
                    "subprocess.run(args, check=True)",
                    "skip_names = {'merged_train_config.yaml', 'artifact_manifest.json', 'adapter_artifacts.tar.gz'}",
                    "non_weight_prefixes = ('training_args', 'optimizer', 'scheduler', 'scaler', 'rng_state', 'trainer_state')",
                    "weight_exts = {'.safetensors', '.bin', '.pt', '.pth', '.gguf', '.ckpt'}",
                    "real_paths = [p for p in sorted(out_dir.rglob('*')) if p.is_file() and p.name not in skip_names and p.stat().st_size > 0]",
                    "weight_paths = [p for p in real_paths if p.suffix.lower() in weight_exts and not p.name.lower().startswith(non_weight_prefixes)]",
                    "if not weight_paths:",
                    "    sys.exit('LoRA training produced no trained model/adapter weight files (*.safetensors/*.bin/*.pt)')",
                    "files = {p.relative_to(out_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in real_paths}",
                    f"manifest_p = pathlib.Path({json.dumps(manifest_shell_path)})",
                    "manifest_p.write_text(json.dumps({'model': model, 'dataset': ds_name, 'finetuning_type': overrides.get('finetuning_type'), 'lora_rank': overrides.get('lora_rank'), 'lora_alpha': overrides.get('lora_alpha'), 'use_rslora': overrides.get('use_rslora'), 'lora_target': overrides.get('lora_target'), 'cutoff_len': overrides.get('cutoff_len'), 'per_device_train_batch_size': overrides.get('per_device_train_batch_size'), 'files': files}, sort_keys=True), encoding='utf-8')",
                    f"archive_p = pathlib.Path({json.dumps(archive_shell_path)})",
                    "with tarfile.open(archive_p, 'w:gz') as tf:",
                    "    tf.add(manifest_p, arcname='artifact_manifest.json')",
                    "    for p in real_paths:",
                    "        tf.add(p, arcname=p.relative_to(out_dir).as_posix())",
                    "if not archive_p.is_file() or archive_p.stat().st_size == 0:",
                    "    sys.exit('Failed to package LoRA adapter_artifacts.tar.gz')",
                ]
            )
            cmd = f"python3 -c {shlex.quote(py_code)}"

        elif job_type == "comfy_batch":
            workflow = payload.get("workflow") or payload.get("workflow_json")
            workflow_path = str(payload.get("workflow_path") or "").strip()
            if not workflow and not workflow_path:
                raise ConfigError("comfy_batch job requires payload.workflow (JSON object) or payload.workflow_path")
            if isinstance(workflow, dict):
                workflow = patch_comfy_workflow(workflow, payload)
            workflow_str = json.dumps(workflow) if workflow is not None else ""
            comfy_patch_params = {
                k: payload.get(k)
                for k in (
                    "steps",
                    "cfg",
                    "seed",
                    "width",
                    "height",
                    "frames",
                    "batch_size",
                    "diffusion_steps",
                    "diffusion_cfg",
                    "diffusion_seed",
                    "diffusion_width",
                    "diffusion_height",
                    "diffusion_frames",
                )
                if payload.get(k) is not None
            }
            manifest_shell_path = f"/content/colab_easy2use/artifacts/{job_id}_comfy_manifest.json"
            remote_artifact_path = f"content/colab_easy2use/artifacts/{job_id}_comfy_outputs.tar.gz"
            archive_shell_path = f"/{remote_artifact_path}"
            artifact_required = True
            artifact_archive_required = True
            poll_limit = max(30, int(min(timeout_s, 3600)))
            py_code = "\n".join(
                [
                    "import hashlib, io, json, os, pathlib, sys, tarfile, time, urllib.parse, urllib.request",
                    f"wf_str = {json.dumps(workflow_str)}",
                    f"wf_path = {json.dumps(workflow_path)}",
                    f"patch_p = json.loads({json.dumps(json.dumps(comfy_patch_params))})",
                    "wf = json.loads(wf_str) if wf_str else json.loads(pathlib.Path(wf_path).read_text(encoding='utf-8'))",
                    "if patch_p and isinstance(wf, dict):",
                    "    p_steps = patch_p.get('steps') if patch_p.get('steps') is not None else patch_p.get('diffusion_steps')",
                    "    p_cfg = patch_p.get('cfg') if patch_p.get('cfg') is not None else patch_p.get('diffusion_cfg')",
                    "    p_seed = patch_p.get('seed') if patch_p.get('seed') is not None else patch_p.get('diffusion_seed')",
                    "    p_w = patch_p.get('width') if patch_p.get('width') is not None else patch_p.get('diffusion_width')",
                    "    p_h = patch_p.get('height') if patch_p.get('height') is not None else patch_p.get('diffusion_height')",
                    "    p_f = patch_p.get('frames') if patch_p.get('frames') is not None else patch_p.get('diffusion_frames')",
                    "    p_bs = patch_p.get('batch_size')",
                    "    for _node in wf.values():",
                    "        if not isinstance(_node, dict) or not isinstance(_node.get('inputs'), dict): continue",
                    "        _cls, _inp = str(_node.get('class_type') or ''), _node['inputs']",
                    "        if _cls in {'KSampler', 'KSamplerAdvanced', 'SamplerCustom', 'SamplerCustomAdvanced'} or 'Sampler' in _cls:",
                    "            if p_steps is not None and ('steps' in _inp or _cls in {'KSampler', 'KSamplerAdvanced'}): _inp['steps'] = int(p_steps)",
                    "            if p_cfg is not None and ('cfg' in _inp or _cls in {'KSampler', 'KSamplerAdvanced'}): _inp['cfg'] = float(p_cfg)",
                    "            if p_seed is not None:",
                    "                if 'noise_seed' in _inp: _inp['noise_seed'] = int(p_seed)",
                    "                elif 'seed' in _inp or _cls == 'KSampler': _inp['seed'] = int(p_seed)",
                    "        if 'Latent' in _cls:",
                    "            if p_w is not None and 'width' in _inp: _inp['width'] = int(p_w)",
                    "            if p_h is not None and 'height' in _inp: _inp['height'] = int(p_h)",
                    "            if p_f is not None:",
                    "                if 'length' in _inp: _inp['length'] = int(p_f)",
                    "                elif 'frames' in _inp: _inp['frames'] = int(p_f)",
                    "            if p_bs is not None and 'batch_size' in _inp: _inp['batch_size'] = int(p_bs)",
                    "save_classes = {'SaveImage', 'SaveLatent', 'SaveAnimatedWEBP', 'SaveAnimatedPNG', 'SaveVideo', 'VHS_VideoCombine', 'SaveAudio'}",
                    "expected_nodes = [nid for nid, node in wf.items() if isinstance(node, dict) and (str(node.get('class_type', '')) in save_classes or str(node.get('class_type', '')).startswith('Save'))]",
                    "if not expected_nodes:",
                    "    sys.exit('ComfyUI workflow defines no durable Save nodes (PreviewImage alone is not permitted)')",
                    "req = urllib.request.Request('http://127.0.0.1:8188/prompt', data=json.dumps({'prompt': wf}).encode('utf-8'), headers={'Content-Type': 'application/json'})",
                    "submitted = json.loads(urllib.request.urlopen(req, timeout=30).read().decode('utf-8'))",
                    "pid = submitted.get('prompt_id')",
                    "if not pid:",
                    "    sys.exit('ComfyUI did not return prompt_id')",
                    f"deadline = time.time() + {poll_limit}",
                    "result = None",
                    "while time.time() < deadline:",
                    "    hist = json.loads(urllib.request.urlopen(f'http://127.0.0.1:8188/history/{pid}', timeout=15).read().decode('utf-8'))",
                    "    entry = hist.get(pid)",
                    "    if isinstance(entry, dict):",
                    "        st = entry.get('status') or {}",
                    "        if st.get('status_str') == 'error' or st.get('completed') is True:",
                    "            result = entry",
                    "            break",
                    "    time.sleep(2)",
                    "if result is None:",
                    "    sys.exit('Timed out awaiting ComfyUI terminal completion')",
                    "st = result.get('status') or {}",
                    "status_str = st.get('status_str')",
                    "completed = bool(st.get('completed') is True)",
                    "if status_str != 'success' or not completed:",
                    "    sys.exit(f'ComfyUI failed: {status_str} (completed={completed})')",
                    "outputs = result.get('outputs') or {}",
                    "valid_files = [item for nid in expected_nodes for k in ('images', 'gifs', 'videos', 'audio') for item in ((outputs.get(nid) or {}).get(k) or []) if isinstance(item, dict) and isinstance(item.get('filename'), str) and item['filename'].strip() and str(item.get('type') or 'output').strip().lower() == 'output']",
                    "if not valid_files:",
                    "    sys.exit('ComfyUI completed without concrete durable Save output files')",
                    "raw_roots = [os.environ.get('COMFYUI_OUTPUT_DIR', ''), '/content/colab_easy2use/ComfyUI/output', '/content/colab_workspace/ComfyUI/output', '/content/ComfyUI/output', '/tmp/ComfyUI/output', str(pathlib.Path.cwd() / 'output')]",
                    "out_roots = [pathlib.Path(r).resolve() for r in raw_roots if r]",
                    "verified_blobs = []",
                    "verified_hashes = {}",
                    "for item in valid_files:",
                    "    fname = str(item['filename']).strip()",
                    "    sub = str(item.get('subfolder') or '').strip()",
                    "    if ('..' in fname) or ('..' in sub) or fname.startswith(('/', '\\\\')) or sub.startswith(('/', '\\\\')):",
                    "        sys.exit(f'Unsafe ComfyUI output path rejected: {sub}/{fname}')",
                    "    rel = pathlib.PurePosixPath(sub, fname) if sub else pathlib.PurePosixPath(fname)",
                    "    blob = None",
                    "    for root in out_roots:",
                    "        cand = (root / pathlib.Path(*rel.parts)).resolve()",
                    "        if (cand == root or root in cand.parents) and cand.is_file() and cand.stat().st_size > 0:",
                    "            blob = cand.read_bytes()",
                    "            break",
                    "    if blob is None:",
                    "        qs = urllib.parse.urlencode({'filename': fname, 'subfolder': sub, 'type': 'output'})",
                    "        try:",
                    "            with urllib.request.urlopen(f'http://127.0.0.1:8188/view?{qs}', timeout=20) as resp:",
                    "                if getattr(resp, 'status', 200) == 200:",
                    "                    fetched = resp.read()",
                    "                    if fetched:",
                    "                        blob = fetched",
                    "        except Exception:",
                    "            blob = None",
                    "    if not blob:",
                    "        sys.exit(f'ComfyUI output file missing or empty on disk and /view: {rel}')",
                    "    arc = str(rel)",
                    "    verified_hashes[arc] = hashlib.sha256(blob).hexdigest()",
                    "    verified_blobs.append((arc, blob))",
                    f"mp = pathlib.Path({json.dumps(manifest_shell_path)})",
                    "mp.parent.mkdir(parents=True, exist_ok=True)",
                    "manifest_bytes = json.dumps({'prompt_id': pid, 'completed': completed, 'status': status_str, 'expected_nodes': expected_nodes, 'files': verified_hashes, 'outputs': outputs}, sort_keys=True).encode('utf-8')",
                    "mp.write_bytes(manifest_bytes)",
                    f"ap = pathlib.Path({json.dumps(archive_shell_path)})",
                    "ap.parent.mkdir(parents=True, exist_ok=True)",
                    "with tarfile.open(ap, 'w:gz') as tf:",
                    "    mi = tarfile.TarInfo(name='comfy_manifest.json')",
                    "    mi.size = len(manifest_bytes)",
                    "    tf.addfile(mi, io.BytesIO(manifest_bytes))",
                    "    for arc, blob in verified_blobs:",
                    "        ti = tarfile.TarInfo(name=f'outputs/{arc}')",
                    "        ti.size = len(blob)",
                    "        tf.addfile(ti, io.BytesIO(blob))",
                    "if not ap.is_file() or ap.stat().st_size == 0:",
                    "    sys.exit('Failed to package ComfyUI outputs tar.gz archive')",
                    "print(json.dumps({'prompt_id': pid, 'status': status_str, 'completed': completed, 'file_count': len(verified_blobs)}))",
                ]
            )
            cmd = f"python3 -c {shlex.quote(py_code)}"
        else:
            raise ConfigError(f"Unsupported job_type for CLI provider: {job_type}")

        lines_seen = 0

        async def _stream_line(line: str) -> None:
            nonlocal lines_seen
            lines_seen += 1
            if on_progress:
                pct = min(95.0, 15.0 + lines_seen * 2.0)
                await on_progress(pct, line)

        res = await self.exec_command(
            provider_id,
            cmd,
            name=name,
            timeout_s=timeout_s,
            on_stdout_line=_stream_line if on_progress else None,
        )

        # Retrieve & verify durable remote artifact bundle; fail job if required artifact retrieval
        # or archive payload verification fails (Product P0-02: reject manifest-only downloads!).
        res.artifact_bytes = None
        if res.exit_code == 0 and remote_artifact_path:
            durable_art = (
                self.settings.data_dir
                / "artifacts"
                / f"{job_id}_{Path(remote_artifact_path).name}"
            )
            try:
                res.artifact_bytes = await self.download_file(
                    provider_id, remote_artifact_path, durable_art, name=name
                )
            except Exception as exc:
                res.artifact_bytes = None
                durable_art.unlink(missing_ok=True)
                if artifact_required:
                    res.exit_code = 1
                    res.stderr = (
                        (res.stderr + "\n" if res.stderr else "")
                        + f"Required remote artifact download failed: {exc}"
                    )

            if artifact_required and res.exit_code == 0 and not res.artifact_bytes:
                durable_art.unlink(missing_ok=True)
                res.exit_code = 1
                res.stderr = (
                    (res.stderr + "\n" if res.stderr else "")
                    + f"Required remote artifact '{remote_artifact_path}' was missing or empty."
                )

            if artifact_archive_required and res.exit_code == 0 and res.artifact_bytes:
                # Round 9 Product P0-02 & Backend P1-NEW-02: Require valid manifest, matching SHA-256
                # digests, AND real workload deliverables (weight files for LoRA, media outputs for ComfyUI)!
                valid_archive, archive_err = validate_workload_archive(
                    res.artifact_bytes, job_type=job_type
                )
                if not valid_archive:
                    durable_art.unlink(missing_ok=True)
                    res.artifact_bytes = None
                    res.exit_code = 1
                    res.stderr = (
                        (res.stderr + "\n" if res.stderr else "")
                        + f"Required workload artifact verification failed: {archive_err}"
                    )
                elif not durable_art.is_file():
                    durable_art.parent.mkdir(parents=True, exist_ok=True)
                    durable_art.write_bytes(res.artifact_bytes)

        if on_progress and res.exit_code == 0:
            await on_progress(100.0, "Remote job finished cleanly")
        return res

    def build_ssh_tunnel_command(
        self,
        provider_id: str,
        port_forwards: dict[int, int],
        *,
        name: str | None = None,
    ) -> list[str] | None:
        """Build OpenSSH local-forward argv aligned with google-colab-cli 0.8.1 (existing-session-only, root@colab-runtime)."""
        cli_bin = shutil.which(self.settings.colab_cli_bin)
        ssh_bin = shutil.which("ssh")
        if not cli_bin or not ssh_bin:
            return None
        target = name or provider_id
        if (
            not target
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in target)
            or not self._INTERACTIVE_SSH_TARGET_RE.match(target)
        ):
            raise ConfigError(f"Invalid SSH tunnel target: {target!r}")
        if "%" in cli_bin or any(ord(ch) < 32 or ord(ch) == 127 for ch in cli_bin):
            raise ConfigError(f"Resolved colab_cli_bin contains disallowed characters: {cli_bin!r}")
        # `--colab-internal-mode cmd` resolves an existing session ONLY (never auto-creates a paid GPU!)
        proxy_cmd = (
            f"{shlex.quote(cli_bin)} ssh --proxy-mode --colab-internal-mode cmd "
            f"--session {shlex.quote(target)}"
        )
        argv = [
            ssh_bin,
            "-N",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"ProxyCommand={proxy_cmd}",
        ]
        for local_port, remote_port in sorted(port_forwards.items()):
            argv.extend(["-L", f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}"])
        argv.append("root@colab-runtime")
        return argv

    _INTERACTIVE_SSH_TARGET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

    def build_interactive_ssh_argv(self, target: str) -> list[str]:
        """Build interactive PTY SSH argv aligned with google-colab-cli 0.8.1 proxy-mode."""
        raw_target = target or ""
        if (
            not raw_target
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_target)
            or not self._INTERACTIVE_SSH_TARGET_RE.match(raw_target)
        ):
            raise ConfigError(f"Invalid interactive SSH target: {target!r}")
        raw_cli_bin = self.settings.colab_cli_bin or ""
        if (
            not raw_cli_bin
            or "%" in raw_cli_bin
            or "\r" in raw_cli_bin
            or "\n" in raw_cli_bin
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_cli_bin)
        ):
            raise ConfigError(f"Invalid colab_cli_bin for interactive SSH: {raw_cli_bin!r}")
        ssh_bin = shutil.which("ssh") or "ssh"
        cli_bin = shutil.which(raw_cli_bin) or raw_cli_bin
        if "%" in cli_bin or any(ord(ch) < 32 or ord(ch) == 127 for ch in cli_bin):
            raise ConfigError(f"Resolved colab_cli_bin contains disallowed characters: {cli_bin!r}")
        proxy_cmd = (
            f"{shlex.quote(cli_bin)} ssh --proxy-mode --colab-internal-mode cmd "
            f"--session {shlex.quote(raw_target)}"
        )
        return [
            ssh_bin,
            "-tt",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "ConnectTimeout=10",
            "-o",
            f"ProxyCommand={proxy_cmd}",
            "root@colab-runtime",
        ]
