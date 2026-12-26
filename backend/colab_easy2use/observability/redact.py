"""Log, telemetry, and error payload redaction utilities (zero secret/token/OTP leaks)."""

from __future__ import annotations

import re
from typing import Any

REDACTED_MARKER: str = "[REDACTED]"
DEFAULT_LOG_RING_BYTES: int = 256 * 1024  # 256 KiB ring tail per job

_SENSITIVE_KEY_FRAGMENTS: tuple[str, ...] = (
    "secret",
    "token",
    "password",
    "passwd",
    "cookie",
    "authorization",
    "api_key",
    "apikey",
    "private_key",
    "client_secret",
    "otp",
    "passcode",
    "session_jti",
    "refresh_token",
    "access_token",
    "id_token",
    "smtp_pass",
    "dsn",
)

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Authorization / Bearer / Basic headers
    (
        re.compile(
            r"(?i)(\bauthorization\s*[:=]\s*(?:bearer|basic|token)\s+)[^\s\"',;]+"
        ),
        r"\1" + REDACTED_MARKER,
    ),
    (
        re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
        r"\1" + REDACTED_MARKER,
    ),
    # Cookies & Set-Cookie headers
    (
        re.compile(r"(?i)(\b(?:set-cookie|cookie)\s*[:=]\s*)[^\r\n]+"),
        r"\1" + REDACTED_MARKER,
    ),
    # Common secret query params or env assignments
    (
        re.compile(
            r"(?i)(\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|id[_-]?token|"
            r"client[_-]?secret|session[_-]?secret|auth[_-]?token|password|passwd|"
            r"smtp[_-]?pass(?:word)?|hf[_-]?token|otp(?:_code)?)\s*[:=]\s*[\"']?)[^\s\"',;&\r\n]+"
        ),
        r"\1" + REDACTED_MARKER,
    ),
    # Well-known token prefixes (GitHub, HuggingFace, OpenAI, Google OAuth/Refresh/API, JWT)
    (
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{12,}\b"),
        REDACTED_MARKER,
    ),
    (
        re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
        REDACTED_MARKER,
    ),
    (
        re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
        REDACTED_MARKER,
    ),
    (
        re.compile(r"\bya29\.[A-Za-z0-9._-]{20,}\b"),
        REDACTED_MARKER,
    ),
    (
        re.compile(r"1//[A-Za-z0-9_-]{12,}"),
        REDACTED_MARKER,
    ),
    (
        re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
        REDACTED_MARKER,
    ),
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        REDACTED_MARKER,
    ),
    # Internal SQLite driver errors & local user filesystem paths
    (
        re.compile(r"\bsqlite3\.[A-Za-z0-9_.]+"),
        "[REDACTED_DB_ERROR]",
    ),
    (
        re.compile(r"(?i)[A-Za-z]:\\Users\\[^\\\s\"']+"),
        r"C:\\Users\\[REDACTED]",
    ),
    (
        re.compile(r"/home/[^/\s\"']+"),
        "/home/[REDACTED]",
    ),
    # Embedded credentials in URLs (http(s)://user:pass@host)
    (
        re.compile(r"(?i)(https?://[^/\s:@]+:)[^/\s@]+(@)"),
        r"\1" + REDACTED_MARKER + r"\2",
    ),
    # PEM private key blocks
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        REDACTED_MARKER,
    ),
)


def redact_sensitive(text: str | None) -> str:
    """Scrub tokens, cookies, passwords, JWTs, URL credentials, and OTPs from text."""
    if not text:
        return ""
    out = str(text)
    for pattern, replacement in _PATTERNS:
        out = pattern.sub(replacement, out)
    return out


def _is_sensitive_key(key: str) -> bool:
    lowered = key.strip().lower()
    return any(frag in lowered for frag in _SENSITIVE_KEY_FRAGMENTS)


def redact_payload(obj: Any, *, max_depth: int = 8) -> Any:
    """Recursively redact sensitive fields and string values in structured JSON payloads."""
    if max_depth <= 0:
        return REDACTED_MARKER
    if isinstance(obj, dict):
        result: dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            if _is_sensitive_key(key_str):
                result[key_str] = REDACTED_MARKER
            else:
                result[key_str] = redact_payload(v, max_depth=max_depth - 1)
        return result
    if isinstance(obj, list):
        return [redact_payload(item, max_depth=max_depth - 1) for item in obj]
    if isinstance(obj, tuple):
        return tuple(redact_payload(item, max_depth=max_depth - 1) for item in obj)
    if isinstance(obj, str):
        return redact_sensitive(obj)
    return obj


def redact_log_tail(text: str | None, *, max_bytes: int = DEFAULT_LOG_RING_BYTES) -> str:
    """Redact sensitive tokens and keep at most `max_bytes` UTF-8 trailing bytes."""
    cleaned = redact_sensitive(text)
    if max_bytes <= 0:
        return ""
    encoded = cleaned.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return cleaned
    trimmed = encoded[-max_bytes:]
    return trimmed.decode("utf-8", errors="ignore")
