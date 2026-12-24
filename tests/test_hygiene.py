"""Automated Secret, Credential, Privacy & Zero-CDN Hygiene Gate.

Uses strictly generic, privacy-safe detection rules (zero personal identifiers,
usernames, handles, or private IP literals embedded in this test module).
"""

from __future__ import annotations

import ipaddress
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "_local_swarm",
        "playwright-report",
        "test-results",
    }
)

BINARY_SUFFIXES: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
        ".otf",
        ".pdf",
        ".zip",
        ".gz",
        ".tar",
        ".db",
        ".db-wal",
        ".db-shm",
        ".sqlite",
        ".sqlite3",
        ".pyc",
        ".pyo",
        ".so",
        ".dll",
        ".exe",
    }
)

FORBIDDEN_EXACT_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".env.local",
        ".env.production",
        ".env.development",
        "credentials.json",
        "token.json",
        "cookies.txt",
        "storagestate.json",
        "id_rsa",
        "id_rsa.pub",
        "id_ed25519",
        "id_ed25519.pub",
        "id_ecdsa",
        "id_ecdsa.pub",
        "id_dsa",
        "id_dsa.pub",
    }
)

FORBIDDEN_FILE_SUFFIXES: frozenset[str] = frozenset(
    {".pem", ".key", ".har", ".p12", ".pfx", ".sqlite3-wal", ".sqlite3-shm"}
)

# Standard RFC 5737 documentation/test ranges and well-known public resolver examples
_EXEMPT_PUBLIC_IPV4_NETS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("192.0.2.0/24"),
    ipaddress.IPv4Network("198.51.100.0/24"),
    ipaddress.IPv4Network("203.0.113.0/24"),
    ipaddress.IPv4Network("1.1.1.1/32"),
    ipaddress.IPv4Network("8.8.8.8/32"),
)
_CGNAT_NET = ipaddress.IPv4Network(((100 << 24) | (64 << 16), 10))

_IPV4_RE = re.compile(r"(?<![0-9A-Za-z._-])((?:\d{1,3}\.){3}\d{1,3})(?![0-9A-Za-z._-])")
_HOME_PATH_RE = re.compile(
    r"(?i)(?:[a-z]:\\users\\|/users/|/home/)"
    r"(?!your[-_]?user\b|user\b|username\b|runner\b|colabuser\b|ubuntu\b|vscode\b|app\b|alice\b|bob\b|example\b)"
    r"[a-z0-9._-]+(?:[\\/]|$)"
)


def _build_generic_secret_patterns() -> list[tuple[str, re.Pattern[str]]]:
    """Generic credential, cookie, secret-assignment, and personal-data regexes."""
    patterns: list[tuple[str, str]] = [
        (
            "personal_email",
            r"(?i)\b[a-z0-9._%+-]+@(?:gmail|qq|163|126|outlook|hotmail|icloud|proton|protonmail)\.[a-z]{2,}\b",
        ),
        ("google_api_key", "".join(["AI", "za", r"[0-9A-Za-z_-]{35}"])),
        ("google_oauth_access", "".join(["ya", "29", r"\.[0-9A-Za-z._-]+"])),
        ("google_oauth_refresh", "".join(["1/", "/", r"[0-9A-Za-z_-]{20,}"])),
        ("github_token", "".join(["gh", r"[pousr]_", r"[A-Za-z0-9]{20,}"])),
        ("github_pat", "".join(["github_", "pat_", r"[A-Za-z0-9_]{20,}"])),
        ("api_sk_token", "".join(["s", "k-", r"[A-Za-z0-9_-]{20,}"])),
        ("aws_access_key", "".join(["AK", "IA", r"[0-9A-Z]{16}"])),
        (
            "private_key_pem",
            "".join(["-----BEG", "IN ", r"([A-Z0-9 ]+ )?", "PRIVATE ", "KEY-----"]),
        ),
        (
            "bearer_token_literal",
            "".join([r"(?i)Bea", r"rer\s+[A-Za-z0-9._~+/-]{16,}"]),
        ),
        (
            "google_session_cookie",
            "".join(
                [
                    r"(?i)(S",
                    r"ID|HS",
                    r"ID|SS",
                    r"ID|SAPIS",
                    r"ID|__Secure-1PS",
                    r"ID)=[^;\s]{8,}",
                ]
            ),
        ),
        (
            "hardcoded_secret_assignment",
            "".join(
                [
                    r"(?i)[\"']?(access_",
                    r"token|refresh_",
                    r"token|client_",
                    r"secret|api_",
                    r"key|pass",
                    r"word)[\"']?\s*[:=]\s*[\"'][^\"']{8,}[\"']",
                ]
            ),
        ),
    ]
    return [(name, re.compile(expr)) for name, expr in patterns]


def _iter_repo_files() -> list[Path]:
    files: list[Path] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(part in SKIP_DIR_NAMES for part in rel_parts):
            continue
        files.append(path)
    return sorted(files)


def _is_forbidden_ip_literal(raw_ip: str) -> bool:
    try:
        addr = ipaddress.IPv4Address(raw_ip)
    except ValueError:
        return False
    if addr.is_loopback or addr.is_private or addr.is_link_local or addr.is_unspecified or addr.is_multicast:
        return False
    if addr in _CGNAT_NET:
        return True
    if any(addr in net for net in _EXEMPT_PUBLIC_IPV4_NETS):
        return False
    # Ignore synthetic 0.x.x.x or small version-like quads unless routable global IPv4
    if not addr.is_global:
        return False
    return True


@pytest.mark.hygiene
def test_no_forbidden_repository_artifacts() -> None:
    """Zero secret/cookie/key/env/SSH/PKCS12 files may exist anywhere in the repository."""
    violations: list[str] = []
    for path in _iter_repo_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        name_lower = path.name.lower()
        suffix_lower = path.suffix.lower()
        if name_lower in FORBIDDEN_EXACT_FILENAMES:
            violations.append(f"{rel} (forbidden filename)")
        elif suffix_lower in FORBIDDEN_FILE_SUFFIXES:
            violations.append(f"{rel} (forbidden suffix {suffix_lower})")
        elif name_lower.endswith(".sqlite3-wal") or name_lower.endswith(".sqlite3-shm"):
            violations.append(f"{rel} (forbidden sqlite sidecar)")
    assert not violations, "Forbidden sensitive artifacts detected:\n" + "\n".join(violations)


@pytest.mark.hygiene
def test_no_secrets_or_personal_data_in_source() -> None:
    """Generic scanner across all source, docs, notebooks, recipes, tests, and built text assets."""
    compiled = _build_generic_secret_patterns()
    violations: list[str] = []

    ip_scan_suffixes = {".py", ".ts", ".tsx", ".md", ".yml", ".yaml", ".toml", ".sql", ".sh", ".ps1"}

    for path in _iter_repo_files():
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        check_ips = (
            (path.suffix.lower() in ip_scan_suffixes or path.name == "Dockerfile")
            and "static_dist/" not in rel
            and path.name != "package-lock.json"
        )

        for line_no, line in enumerate(text.splitlines(), start=1):
            for pat_name, regex in compiled:
                if regex.search(line):
                    violations.append(f"{rel}:{line_no} matched [{pat_name}]")
            if _HOME_PATH_RE.search(line):
                violations.append(f"{rel}:{line_no} matched [personal_filesystem_path]")
            if check_ips:
                for m in _IPV4_RE.finditer(line):
                    candidate = m.group(1)
                    if _is_forbidden_ip_literal(candidate):
                        violations.append(f"{rel}:{line_no} matched [unexempt_public_or_cgnat_ip]")

    assert not violations, (
        f"Secret/personal-data hygiene gate failed ({len(violations)} hit(s)):\n"
        + "\n".join(violations[:50])
    )


@pytest.mark.hygiene
def test_no_hardcoded_qr_auth_in_core() -> None:
    """Core package must stay generic: zero hardcoded QR login routes or logic."""
    core_root = REPO_ROOT / "backend" / "colab_easy2use"
    if not core_root.exists():
        pytest.fail("backend/colab_easy2use directory missing")

    qr_pattern = re.compile(r"(?i)(/auth/qr|qr_login|qrcode|qr_code_auth)")
    hits: list[str] = []
    for path in sorted(core_root.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if qr_pattern.search(line):
                hits.append(f"{rel}:{line_no}")
    assert not hits, "Hardcoded QR auth logic found in core:\n" + "\n".join(hits)


@pytest.mark.hygiene
def test_gitignore_covers_sensitive_artifacts() -> None:
    """Verify .gitignore protects secrets, keys, PKCS12, SSH keys, cookies, DBs, and swarm dirs."""
    gitignore = REPO_ROOT / ".gitignore"
    assert gitignore.is_file(), ".gitignore missing at repository root"
    entries = {
        line.strip()
        for line in gitignore.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    required = {
        ".env",
        "*.key",
        "*.pem",
        "*.p12",
        "*.pfx",
        "*.har",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "cookies.txt",
        "storageState.json",
        "token.json",
        "credentials.json",
        "_local_swarm/",
        "*.db",
        "*.sqlite3-wal",
        "*.sqlite3-shm",
    }
    # Accept either explicit *.sqlite3-wal/*.sqlite3-shm or wildcard *.sqlite3-*
    if "*.sqlite3-*" in entries:
        required.discard("*.sqlite3-wal")
        required.discard("*.sqlite3-shm")
    missing = sorted(required - entries)
    assert not missing, f".gitignore is missing required safety entries: {missing}"


@pytest.mark.hygiene
def test_no_external_cdn_dependencies() -> None:
    """Enforce Invariant #8: zero external CDN script/font/badge URLs in frontend, HTML, or README."""
    cdn_re = re.compile(
        r"(?i)https?://(?:cdn\.jsdelivr\.net|unpkg\.com|cdnjs\.cloudflare\.com|"
        r"fonts\.googleapis\.com|fonts\.gstatic\.com|cdn\.tailwindcss\.com|img\.shields\.io)"
    )
    roots = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "frontend" / "index.html",
        REPO_ROOT / "frontend" / "src",
        REPO_ROOT / "backend" / "colab_easy2use",
    ]
    hits: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        targets = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in targets:
            if not path.is_file() or path.suffix.lower() in BINARY_SUFFIXES:
                continue
            if any(part in SKIP_DIR_NAMES for part in path.relative_to(REPO_ROOT).parts):
                continue
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for line_no, line in enumerate(content.splitlines(), start=1):
                if cdn_re.search(line):
                    hits.append(f"{path.relative_to(REPO_ROOT).as_posix()}:{line_no}")
    assert not hits, "External CDN / remote badge URLs forbidden by Invariant #8:\n" + "\n".join(hits)


@pytest.mark.hygiene
async def test_no_swagger_or_redoc_cdn_html(app_context_factory) -> None:
    """Verify FastAPI Swagger/ReDoc docs are disabled or serve zero external CDN assets."""
    cdn_re = re.compile(
        r"(?i)https?://(?:cdn\.jsdelivr\.net|unpkg\.com|cdnjs\.cloudflare\.com|"
        r"fonts\.googleapis\.com|fonts\.gstatic\.com|fastapi\.tiangolo\.com)"
    )
    async with app_context_factory() as ctx:
        for path in ("/docs", "/redoc", "/api/v1/docs", "/api/v1/redoc", "/api/v1/openapi.json"):
            resp = await ctx.client.get(path)
            assert resp.status_code == 404, (
                f"Expected {path} disabled (404) for zero-CDN posture, got {resp.status_code}"
            )
            assert not cdn_re.search(resp.text), f"External CDN URL leaked in {path} response"


@pytest.mark.hygiene
def test_wheel_packaged_bootstrap_script_parity() -> None:
    """Round 6: Wheel-packaged bootstrap script MUST stay byte-identical to recipes/remote_bootstrap_webui.py."""
    import hashlib

    repo_copy = REPO_ROOT / "recipes" / "remote_bootstrap_webui.py"
    wheel_copy = REPO_ROOT / "backend" / "colab_easy2use" / "recipes" / "remote_bootstrap_webui.py"
    assert repo_copy.is_file(), f"Missing {repo_copy}"
    assert wheel_copy.is_file(), f"Missing wheel-packaged copy {wheel_copy}"
    h1 = hashlib.sha256(repo_copy.read_bytes()).hexdigest()
    h2 = hashlib.sha256(wheel_copy.read_bytes()).hexdigest()
    assert h1 == h2, "Wheel-packaged remote_bootstrap_webui.py drifted from recipes/remote_bootstrap_webui.py!"
