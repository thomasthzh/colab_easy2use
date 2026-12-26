"""Automated Secret, Credential, Privacy, License, Anti-Slop & Zero-CDN Hygiene Gate (Track A L1).

Uses strictly generic, structural, and privacy-safe detection rules (ZERO private exact
identifiers, usernames, handles, hostnames, or private IP literals embedded in this module;
private exact token scanning lives exclusively in Track B's release gate per P0-07).
"""

from __future__ import annotations

import hashlib
import ipaddress
import math
import os
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
THIS_FILE_REL = "tests/test_hygiene.py"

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
        ".br",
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
    for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIR_NAMES)
        base = Path(dirpath)
        for fname in sorted(filenames):
            files.append(base / fname)
    return files


def _iter_files_under(roots: list[Path]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            if root.suffix.lower() not in BINARY_SUFFIXES:
                files.append(root)
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIR_NAMES)
            base = Path(dirpath)
            for fname in sorted(filenames):
                path = base / fname
                if path.suffix.lower() not in BINARY_SUFFIXES:
                    files.append(path)
    return files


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
def test_no_host_paths_or_ops_commands_in_runtime_code() -> None:
    """Track A L1 gate (Section 2.4): ZERO host absolute user paths, sudo, or systemctl in runtime code."""
    ops_cmd_re = re.compile(r"(?i)(?:\bsudo\s+|\bsystemctl\b)")
    roots = [
        REPO_ROOT / "backend" / "colab_easy2use",
        REPO_ROOT / "frontend" / "src",
        REPO_ROOT / "frontend" / "index.html",
        REPO_ROOT / "frontend" / "public",
        REPO_ROOT / "recipes",
    ]
    violations: list[str] = []
    for path in _iter_files_under(roots):
        rel = path.relative_to(REPO_ROOT).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            if _HOME_PATH_RE.search(line):
                violations.append(f"{rel}:{line_no} matched [host_user_path]")
            if ops_cmd_re.search(line):
                violations.append(f"{rel}:{line_no} matched [runtime_ops_command]")
    assert not violations, (
        f"Runtime host-path / ops-command leakage detected ({len(violations)} hit(s)):\n"
        + "\n".join(violations[:50])
    )


# Note (BP-AUTH-MAJ-07): Private identifier & historical-balance literal denylists
# reside exclusively in Track B's private_hygiene_audit.py so zero private literals
# or balance fragments are embedded in public Track A source or tests.


@pytest.mark.hygiene
def test_no_agpl_gpl_or_deprecated_upstream_imports() -> None:
    """Track A L1 license gate (Section 2.4): ZERO AGPL/GPL source headers, vendored unsloth, or old ComfyUI URL.

    Wave 0 contract gate: ComfyUI URL clears when w2 migrates remote_bootstrap_webui.py to Comfy-Org/ComfyUI.
    """
    patterns: list[tuple[str, re.Pattern[str]]] = [
        ("agpl_or_gpl_license_header", re.compile(r"(?i)\b(?:A?GPL-3\.0|GNU\s+Affero\s+General\s+Public\s+License)\b")),
        (
            "vendored_agpl_unsloth_import",
            re.compile(r"(?i)(?:^\s*(?:from|import)\s+unsloth\b|\bunsloth_studio\b)"),
        ),
        ("deprecated_comfyui_repo_url", re.compile(r"(?i)github\.com/comfyanonymous/")),
    ]
    roots = [
        REPO_ROOT / "backend" / "colab_easy2use",
        REPO_ROOT / "frontend" / "src",
        REPO_ROOT / "recipes",
        REPO_ROOT / "notebooks",
        REPO_ROOT / "tests",
    ]
    violations: list[str] = []
    for path in _iter_files_under(roots):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel == THIS_FILE_REL:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            for name, regex in patterns:
                if regex.search(line):
                    violations.append(f"{rel}:{line_no} matched [{name}]")
    assert not violations, (
        f"License / deprecated-upstream hygiene gate failed ({len(violations)} hit(s)):\n"
        + "\n".join(violations[:50])
    )


@pytest.mark.hygiene
def test_no_banned_ai_slop_in_frontend() -> None:
    """Track A L1 anti-slop gate (Section 2.4 & G3): ZERO banned colors, blur/transition-all, marketing hype, or prod testid queries.

    Wave 0 contract gate: baseline v1 frontend/src hits clear as w3/w4 land v2 precision-instrument UI in Wave 1.
    """
    banned_colors = "|".join(
        [
            "".join(["#", "090D14"]),
            "".join(["#", "111823"]),
            "".join(["#", "22D3EE"]),
            "".join(["#", "0891B2"]),
        ]
    )
    fe_patterns: list[tuple[str, re.Pattern[str]]] = [
        ("banned_ai_slop_color", re.compile(rf"(?i)(?:{banned_colors})\b")),
        ("banned_transition_all", re.compile(r"\b" + "".join(["transition", "-", "all"]) + r"\b")),
        ("banned_backdrop_blur", re.compile(r"\b" + "".join(["backdrop", "-", "blur"]) + r"(?:-[a-z0-9]+)?\b")),
        ("banned_hover_scale", re.compile(r"\bhover:scale-")),
        ("banned_gradient_bg_or_btn", re.compile(r"(?i)\b(?:radial|linear)-gradient\(")),
        ("prod_data_testid_query", re.compile(r"querySelector(?:All)?\([^)]*data-testid")),
        (
            "banned_marketing_or_unit_copy",
            re.compile(
                "|".join(
                    [
                        "".join(["榨汁", "机"]),
                        "".join(["发射", "台"]),
                        "".join(["高", "星"]),
                        "".join(["已布", "防"]),
                        "".join(["黑", "曜"]),
                        r"\[simulated\]",
                        r"\bCU/hr\b",
                    ]
                )
            ),
        ),
    ]
    roots = [
        REPO_ROOT / "frontend" / "src",
        REPO_ROOT / "frontend" / "index.html",
        REPO_ROOT / "frontend" / "public",
    ]
    violations: list[str] = []
    for path in _iter_files_under(roots):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if "/__tests__/" in rel:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            stripped = line.lstrip()
            is_comment = stripped.startswith(("//", "/*", "*"))
            for name, regex in fe_patterns:
                if name == "prod_data_testid_query" and is_comment:
                    continue
                if regex.search(line):
                    violations.append(f"{rel}:{line_no} matched [{name}]")

    assert not violations, (
        f"Frontend anti-slop / visual-discipline hygiene gate failed ({len(violations)} hit(s)):\n"
        + "\n".join(violations[:60])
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
    for path in _iter_files_under(roots):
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
    repo_copy = REPO_ROOT / "recipes" / "remote_bootstrap_webui.py"
    wheel_copy = REPO_ROOT / "backend" / "colab_easy2use" / "recipes" / "remote_bootstrap_webui.py"
    assert repo_copy.is_file(), f"Missing {repo_copy}"
    assert wheel_copy.is_file(), f"Missing wheel-packaged copy {wheel_copy}"
    h1 = hashlib.sha256(repo_copy.read_bytes()).hexdigest()
    h2 = hashlib.sha256(wheel_copy.read_bytes()).hexdigest()
    assert h1 == h2, "Wheel-packaged remote_bootstrap_webui.py drifted from recipes/remote_bootstrap_webui.py!"


@pytest.mark.hygiene
def test_static_dist_decompressed_assets_and_no_sourcemaps() -> None:
    """QA-04 / BP-FE-MAJ-06 hygiene: forbid .map/.vite manifest, verify every .br/.gz decodes byte-identical, scan contents."""
    import gzip

    static_dist = REPO_ROOT / "backend" / "colab_easy2use" / "static_dist"
    if not static_dist.is_dir():
        pytest.skip("static_dist not built yet in this checkout")

    assert not (static_dist / ".vite").exists(), "static_dist/.vite/ build metadata MUST NOT ship in runtime assets"
    assert not (static_dist / ".vite-manifest.json").exists(), "static_dist/.vite-manifest.json MUST NOT ship"

    _brotli = None
    for mod_name in ("brotli", "brotlicffi"):
        try:
            _brotli = __import__(mod_name)
            break
        except ImportError:
            continue

    compiled = _build_generic_secret_patterns()
    cdn_re = re.compile(
        r"(?i)https?://(?:cdn\.jsdelivr\.net|unpkg\.com|cdnjs\.cloudflare\.com|"
        r"fonts\.googleapis\.com|fonts\.gstatic\.com|cdn\.tailwindcss\.com|img\.shields\.io)"
    )
    text_exts = {".js", ".mjs", ".css", ".html", ".json", ".svg"}
    violations: list[str] = []
    br_decoded_count = 0
    gz_decoded_count = 0

    for path in sorted(static_dist.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        suf = path.suffix.lower()
        if suf == ".map":
            violations.append(f"{rel} (forbidden sourcemap)")
            continue

        raw_text: str | None = None
        if suf == ".gz":
            raw_bytes = gzip.decompress(path.read_bytes())
            sibling = path.with_suffix("")
            if sibling.is_file() and raw_bytes != sibling.read_bytes():
                violations.append(f"{rel} (.gz decompressed bytes differ from {sibling.name})")
            gz_decoded_count += 1
            raw_text = raw_bytes.decode("utf-8", errors="ignore")
        elif suf == ".br":
            if _brotli is not None:
                raw_bytes = _brotli.decompress(path.read_bytes())
                sibling = path.with_suffix("")
                if sibling.is_file() and raw_bytes != sibling.read_bytes():
                    violations.append(f"{rel} (.br decompressed bytes differ from {sibling.name})")
                br_decoded_count += 1
                raw_text = raw_bytes.decode("utf-8", errors="ignore")
            elif os.environ.get("COLAB_RELEASE_HYGIENE", "0") == "1":
                violations.append(f"{rel} (brotli unavailable for .br hygiene inspection)")
                continue
        elif suf in text_exts:
            raw_text = path.read_text(encoding="utf-8", errors="ignore")

        if raw_text is None:
            continue
        for pat_name, regex in compiled:
            if regex.search(raw_text):
                violations.append(f"{rel} matched [{pat_name}]")
        if _HOME_PATH_RE.search(raw_text):
            violations.append(f"{rel} matched [personal_filesystem_path]")
        if cdn_re.search(raw_text):
            violations.append(f"{rel} matched [external_cdn_url]")

    if os.environ.get("COLAB_RELEASE_HYGIENE", "0") == "1":
        assert _brotli is not None, "COLAB_RELEASE_HYGIENE=1 requires brotli/brotlicffi to decode .br assets"
        assert br_decoded_count > 0, "Expected at least one precompressed .br asset in static_dist"
        assert gz_decoded_count > 0, "Expected at least one precompressed .gz asset in static_dist"

    assert not violations, "static_dist structural hygiene gate failed:\n" + "\n".join(violations[:50])


def _read_png_chunks(raw: bytes) -> list[tuple[str, int]]:
    import struct

    assert raw[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG signature"
    pos = 8
    chunks: list[tuple[str, int]] = []
    while pos + 12 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8].decode("latin-1")
        chunks.append((ctype, length))
        pos += 12 + length
    return chunks


_FORBIDDEN_PNG_METADATA_CHUNKS: frozenset[str] = frozenset(
    {"tEXt", "iTXt", "zTXt", "eXIf", "tIME", "pHYs", "iCCP", "gAMA", "cHRM", "sRGB"}
)


@pytest.mark.hygiene
def test_favicon_32_png_antialiased_alpha_and_parity() -> None:
    """BP-FE-MIN-01: favicon-32.png must be <1500 B, 32x32 RGBA, 0 metadata chunks, alpha==0 corners & edge AA."""
    from PIL import Image

    pub_png = REPO_ROOT / "frontend" / "public" / "favicon-32.png"
    dist_png = REPO_ROOT / "backend" / "colab_easy2use" / "static_dist" / "favicon-32.png"
    assert pub_png.is_file(), f"Missing {pub_png}"
    pub_bytes = pub_png.read_bytes()
    assert len(pub_bytes) < 1500, f"favicon-32.png size {len(pub_bytes)} B >= 1500 B"

    if dist_png.is_file():
        assert hashlib.sha256(pub_bytes).hexdigest() == hashlib.sha256(dist_png.read_bytes()).hexdigest(), (
            "static_dist/favicon-32.png drifted from frontend/public/favicon-32.png"
        )

    chunks = _read_png_chunks(pub_bytes)
    bad_chunks = [ctype for ctype, _ in chunks if ctype in _FORBIDDEN_PNG_METADATA_CHUNKS]
    assert not bad_chunks, f"favicon-32.png contains forbidden metadata chunks: {bad_chunks}"

    with Image.open(pub_png) as img:
        assert img.size == (32, 32), f"Expected 32x32 favicon-32.png, got {img.size}"
        rgba = img.convert("RGBA")
        corners = [
            rgba.getpixel((0, 0))[3],
            rgba.getpixel((31, 0))[3],
            rgba.getpixel((0, 31))[3],
            rgba.getpixel((31, 31))[3],
        ]
        assert corners == [0, 0, 0, 0], f"favicon-32.png corners must be transparent (alpha==0), got {corners}"
        intermediate_alpha = sum(
            1 for y in range(32) for x in range(32) if 0 < rgba.getpixel((x, y))[3] < 255
        )
        assert intermediate_alpha > 0, "favicon-32.png must preserve antialiased intermediate edge alpha (0 < a < 255)"


@pytest.mark.hygiene
def test_docs_assets_visual_kit_hygiene() -> None:
    """BP-FE-MIN-02: Validate Markdown/HTML image refs, SVG zero external/embedded payloads, PNG 0 metadata & size caps."""
    md_files = [
        p
        for p in (
            REPO_ROOT / "README.md",
            REPO_ROOT / "DESIGN.md",
            REPO_ROOT / "CONTRIBUTING.md",
            REPO_ROOT / "SECURITY.md",
            *sorted((REPO_ROOT / "docs").glob("*.md")),
        )
        if p.is_file()
    ]
    md_img_re = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
    html_src_re = re.compile(r"""<(?:img|source)\b[^>]*?\b(?:src|srcset)=["']([^"']+)["']""", re.IGNORECASE)

    ref_violations: list[str] = []
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        rel_md = md_path.relative_to(REPO_ROOT).as_posix()
        candidates: list[str] = []
        for m in md_img_re.finditer(text):
            candidates.append(m.group(1).strip().split()[0])
        for m in html_src_re.finditer(text):
            for entry in m.group(1).split(","):
                tok = entry.strip().split()[0] if entry.strip() else ""
                if tok:
                    candidates.append(tok)
        for target in candidates:
            if target.startswith(("http://", "https://", "//", "data:")):
                ref_violations.append(f"{rel_md}: forbidden non-local image ref {target!r}")
                continue
            clean = target.split("#", 1)[0].split("?", 1)[0]
            if not clean:
                continue
            resolved = (md_path.parent / clean).resolve()
            if not resolved.is_relative_to(REPO_ROOT.resolve()) or not resolved.is_file():
                ref_violations.append(f"{rel_md}: broken repo-relative image ref {target!r}")

    assert not ref_violations, "Documentation image-link hygiene failed:\n" + "\n".join(ref_violations)

    assets_dir = REPO_ROOT / "docs" / "assets"
    if not assets_dir.is_dir():
        if os.environ.get("COLAB_RELEASE_HYGIENE", "0") == "1":
            pytest.fail("docs/assets/ visual kit directory missing under COLAB_RELEASE_HYGIENE=1")
        return

    asset_files = sorted(p for p in assets_dir.rglob("*") if p.is_file())
    if os.environ.get("COLAB_RELEASE_HYGIENE", "0") == "1":
        assert asset_files, "docs/assets/ visual kit is empty"

    total_bytes = 0
    violations: list[str] = []
    svg_forbidden_re = re.compile(
        r"(?i)(?:https?://|data:image/|<script\b|\bon(?:load|error|click)\s*=|foreignObject\b)"
    )

    for path in asset_files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        raw = path.read_bytes()
        size = len(raw)
        total_bytes += size
        suf = path.suffix.lower()

        if suf == ".png":
            if size > 220_000:
                violations.append(f"{rel}: PNG size {size} B exceeds 220,000 B cap")
            try:
                chunks = _read_png_chunks(raw)
                bad = [c for c, _ in chunks if c in _FORBIDDEN_PNG_METADATA_CHUNKS]
                if bad:
                    violations.append(f"{rel}: forbidden PNG metadata chunks {bad}")
            except AssertionError as exc:
                violations.append(f"{rel}: {exc}")
        elif suf == ".svg":
            if size > 24_000:
                violations.append(f"{rel}: SVG size {size} B exceeds 24,000 B cap")
            svg_text = raw.decode("utf-8", errors="replace")
            # Strip standard XML/SVG namespace URIs before scanning for external URLs
            scrubbed = (
                svg_text.replace("http://www.w3.org/2000/svg", "")
                .replace("http://www.w3.org/1999/xlink", "")
            )
            if svg_forbidden_re.search(scrubbed):
                violations.append(f"{rel}: SVG contains forbidden external ref, data URI, or script payload")
        else:
            violations.append(f"{rel}: unexpected file type in docs/assets/ ({suf})")

    if total_bytes > 1_200_000:
        violations.append(f"docs/assets/ total size {total_bytes} B exceeds 1,200,000 B cap")

    assert not violations, "docs/assets/ visual kit hygiene failed:\n" + "\n".join(violations)


@pytest.mark.hygiene
def test_design_md_solid_cut_ce_core_sync() -> None:
    """QA-03/05 drift guard: DESIGN.md stays synced to Solid-Cut C-E Core, 108/156px shell, Cookie-First & --ink-*."""
    design_text = (REPO_ROOT / "DESIGN.md").read_text(encoding="utf-8")
    assert "M18.53 5.58" in design_text, "DESIGN.md missing canonical Solid-Cut C-E Core SVG path"
    assert "size >= 32px" in design_text, "DESIGN.md missing >= 32px halo threshold (BP-FE-MIN-01)"
    assert "/favicon-32.png" in design_text, "DESIGN.md missing PNG-first /favicon-32.png reference"
    assert "108px" in design_text and "156px" in design_text, "DESIGN.md missing 108/156px mobile shell spec"
    assert "colab_theme" in design_text and "colab_lang" in design_text, "DESIGN.md missing Cookie-First precedence"
    assert "#F97316" in design_text, "DESIGN.md missing canonical Dark Active #F97316 token"
    assert "lab-brand-halo" in design_text, "DESIGN.md missing @keyframes lab-brand-halo"
    for sig_hex in ("#5548B8", "#B4ACFF", "#137333", "#B53808"):
        assert sig_hex in design_text, f"DESIGN.md missing synced signal hex {sig_hex}"
    for ink_hex in (
        "#43389C",
        "#0D5C28",
        "#932C05",
        "#1740B0",
        "#774400",
        "#961C29",
        "#C4BDFF",
        "#4ADE80",
        "#FB923C",
        "#93C5FD",
        "#F6C978",
        "#FF858B",
    ):
        assert ink_hex in design_text, f"DESIGN.md missing calibrated --ink-* token {ink_hex}"


def _extract_css_theme_block(css: str, theme: str) -> str:
    marker = f'html[data-theme="{theme}"]'
    idx = css.find(marker)
    assert idx != -1, f"Missing {marker} block in design-tokens.css"
    open_brace = css.find("{", idx)
    assert open_brace != -1, f"Missing opening brace for {marker}"
    depth = 0
    for pos in range(open_brace, len(css)):
        ch = css[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return css[open_brace + 1 : pos]
    raise AssertionError(f"Unclosed CSS block for {marker}")


def _parse_hex_rgb(raw: str) -> tuple[float, float, float]:
    val = raw.strip().lstrip("#")
    assert len(val) == 6, f"Expected 6-digit hex color, got {raw!r}"
    return (int(val[0:2], 16), int(val[2:4], 16), int(val[4:6], 16))


def _parse_rgba(raw: str) -> tuple[float, float, float, float]:
    m = re.match(
        r"rgba\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)",
        raw.strip(),
    )
    assert m is not None, f"Expected rgba(...) color, got {raw!r}"
    return (float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)))


def _composite_over(
    fg_rgba: tuple[float, float, float, float], bg_rgb: tuple[float, float, float]
) -> tuple[float, float, float]:
    fr, fg, fb, a = fg_rgba
    br, bg, bb = bg_rgb
    return (fr * a + br * (1.0 - a), fg * a + bg * (1.0 - a), fb * a + bb * (1.0 - a))


def _wcag_contrast(fg: tuple[float, float, float], bg: tuple[float, float, float]) -> float:
    def _lum(rgb: tuple[float, float, float]) -> float:
        def _lin(ch: float) -> float:
            s = ch / 255.0
            return s / 12.92 if s <= 0.03928 else math.pow((s + 0.055) / 1.055, 2.4)

        return 0.2126 * _lin(rgb[0]) + 0.7152 * _lin(rgb[1]) + 0.0722 * _lin(rgb[2])

    l1, l2 = _lum(fg), _lum(bg)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.hygiene
def test_wcag_48_pair_badge_ink_contrast_gate() -> None:
    """P1-20[QA]: Verify all 6 --ink-* tokens, .lab-badge-* bindings, DESIGN.md sync, and 48/48 WCAG contrast."""
    tokens_css = (REPO_ROOT / "frontend" / "public" / "assets" / "design-tokens.css").read_text(
        encoding="utf-8"
    )
    primitives_css = (REPO_ROOT / "frontend" / "public" / "assets" / "lab-primitives.css").read_text(
        encoding="utf-8"
    )
    design_md = (REPO_ROOT / "DESIGN.md").read_text(encoding="utf-8")

    signals = ("sim", "live", "active", "notice", "warn", "danger")
    surfaces = ("--bg-canvas", "--bg-surface", "--bg-elevated", "--bg-subtle")

    # 1) Verify every .lab-badge-{sig} binds foreground to var(--ink-{sig})
    for sig in signals:
        m_rule = re.search(rf"\.lab-badge-{sig}\s*\{{([^}}]*)\}}", primitives_css, re.DOTALL)
        assert m_rule is not None, f"Missing .lab-badge-{sig} rule in lab-primitives.css"
        assert re.search(rf"color\s*:\s*var\(--ink-{sig}\)\s*;", m_rule.group(1)), (
            f".lab-badge-{sig} must bind color: var(--ink-{sig});"
        )

    # 2) Verify all 48 composited pairs (6 signals x 4 surfaces x 2 themes) >= 4.5:1
    #    and Light live/active >= 5.0:1, plus exact hex sync with DESIGN.md.
    checked_pairs = 0
    failures: list[str] = []
    for theme in ("light", "dark"):
        block = _extract_css_theme_block(tokens_css, theme)
        var_map = {
            k.strip(): v.strip()
            for k, v in re.findall(r"(--[a-z0-9-]+)\s*:\s*([^;]+);", block)
        }
        for surf in surfaces:
            assert surf in var_map, f"Missing {surf} in {theme} block of design-tokens.css"
        for sig in signals:
            ink_key = f"--ink-{sig}"
            soft_key = f"--sig-{sig}-soft"
            assert ink_key in var_map, f"Missing {ink_key} in {theme} block of design-tokens.css"
            assert soft_key in var_map, f"Missing {soft_key} in {theme} block of design-tokens.css"
            ink_hex = var_map[ink_key]
            assert ink_hex.upper() in design_md.upper(), (
                f"DESIGN.md out of sync with design-tokens.css for {theme} {ink_key}={ink_hex}"
            )
            fg_rgb = _parse_hex_rgb(ink_hex)
            soft_rgba = _parse_rgba(var_map[soft_key])
            min_ratio = 5.0 if (theme == "light" and sig in ("live", "active")) else 4.5
            for surf in surfaces:
                bg_rgb = _parse_hex_rgb(var_map[surf])
                comp_bg = _composite_over(soft_rgba, bg_rgb)
                ratio = _wcag_contrast(fg_rgb, comp_bg)
                checked_pairs += 1
                if ratio < min_ratio:
                    failures.append(
                        f"{theme} {ink_key} ({ink_hex}) over {soft_key} on {surf}: "
                        f"{ratio:.2f}:1 < {min_ratio:.1f}:1"
                    )

    assert checked_pairs == 48, f"Expected 48 badge contrast pairs, checked {checked_pairs}"
    assert not failures, "WCAG 48-pair badge contrast gate failed:\n" + "\n".join(failures)


@pytest.mark.hygiene
def test_release_candidate_has_no_local_swarm_dir() -> None:
    """When COLAB_RELEASE_HYGIENE=1 (CI / release candidate), _local_swarm/ must not exist."""
    if os.environ.get("COLAB_RELEASE_HYGIENE", "0") != "1":
        return
    assert not (REPO_ROOT / "_local_swarm").exists(), "_local_swarm/ must be absent in release candidates"
