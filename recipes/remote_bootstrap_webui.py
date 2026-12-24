#!/usr/bin/env python3
"""Generic remote bootstrapper for GPU tools running inside a Google Colab VM.

Designed to be uploaded/executed by colab_easy2use over SSH.
- Preserves native Colab CUDA PyTorch (never replaces GPU torch with CPU wheels).
- Binds every tool strictly to 127.0.0.1 so traffic flows exclusively through
  authenticated SSH loopback tunnels.
- Installs bare WebUI stacks (`files`, `llama`, `comfy`, `webui`, `tb`) without
  bundling third-party model weights or separate inference engines.
- Verifies independently pinned SHA-256 digests on BOTH FileBrowser archives AND
  extracted executables (zero trust in mutable local markers or same-source checksums).
- Pins immutable 40-char Git commit SHAs (with clean working-tree verification),
  checks exact installed tool versions, and passes minimal allowlisted environments
  to every child process.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import os
import platform
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

FILEBROWSER_VERSION = os.environ.get("COLAB_FILEBROWSER_VERSION", "v2.32.0")

# Independently reviewed SHA-256 digests for FileBrowser v2.32.0 release tarballs
PINNED_FILEBROWSER_TARBALL_SHA256: dict[tuple[str, str], str] = {
    ("v2.32.0", "linux-amd64-filebrowser.tar.gz"): (
        "32b6f0d5321917420bbdb139db7c4182a42a52dc32604a076d7f87afd18b25f6"
    ),
    ("v2.32.0", "linux-arm64-filebrowser.tar.gz"): (
        "1d45a0ea437ab23ffa9fac0f52064ca5e91e4e43828a4e29f0d5bcbf60fdbf03"
    ),
}

# Independently reviewed SHA-256 digests for the extracted `filebrowser` v2.32.0 executables
PINNED_FILEBROWSER_BINARY_SHA256: dict[tuple[str, str], str] = {
    ("v2.32.0", "amd64"): (
        "613cb6d45539155691dd7160d61d15e48fe974708330ebe7fed4682b161f59b9"
    ),
    ("v2.32.0", "arm64"): (
        "1ec062ba9f0a59e5e93d3f98c1aaca6ec73a8751812705cdb3d1881905e02825"
    ),
}

# Pinned immutable 40-char Git commit SHAs for reproducible tool checkouts
LLAMA_FACTORY_COMMIT = os.environ.get(
    "COLAB_LLAMA_FACTORY_COMMIT", "57354fc9904fe36daa6ddd9010d4936d84188ddb"
)
LLAMA_FACTORY_VERSION = os.environ.get("COLAB_LLAMA_FACTORY_VERSION", "0.9.1")
COMFYUI_COMMIT = os.environ.get(
    "COLAB_COMFYUI_COMMIT", "ee9547ba31f5f2c1de0211a09c3fb829bd8e25e6"
)
OPEN_WEBUI_SPEC = os.environ.get("COLAB_OPEN_WEBUI_SPEC", "open-webui==0.5.20")
TENSORBOARD_SPEC = os.environ.get("COLAB_TENSORBOARD_SPEC", "tensorboard==2.18.0")

WORKSPACE_DIR = Path(os.environ.get("COLAB_WORKSPACE", "/content/colab_easy2use"))
LOG_DIR = Path(os.environ.get("COLAB_TOOL_LOG_DIR", "/tmp/colab_easy2use"))

_ALLOWED_BASE_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "LC_ALL",
    "TERM",
    "TMPDIR",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "LD_LIBRARY_PATH",
    "VIRTUAL_ENV",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
)


def _minimal_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build a minimal allowlisted subprocess environment (prevents leaking unrelated credentials)."""
    env: dict[str, str] = {}
    for key in _ALLOWED_BASE_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    env.setdefault("PYTHONUNBUFFERED", "1")
    if extra_env:
        env.update(extra_env)
    return env


def _ensure_dirs() -> None:
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (WORKSPACE_DIR / "logs").mkdir(parents=True, exist_ok=True)
    (WORKSPACE_DIR / "datasets").mkdir(parents=True, exist_ok=True)
    (WORKSPACE_DIR / "outputs").mkdir(parents=True, exist_ok=True)


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _http_ready(port: int, path: str = "/") -> bool:
    """Require an actual healthy 2xx/3xx HTTP response (never accept 404 or 5xx)."""
    url = f"http://127.0.0.1:{port}{path}"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            return 200 <= resp.status < 400
    except urllib.error.HTTPError as exc:
        return 200 <= exc.code < 400
    except Exception:
        return False


def _run(cmd: list[str], *, cwd: Path | None = None, extra_env: dict[str, str] | None = None) -> None:
    print(f"[bootstrap] $ {' '.join(cmd)}", flush=True)
    subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=_minimal_env(extra_env),
        check=True,
    )


def _spawn_daemon(
    name: str,
    cmd: list[str],
    *,
    port: int,
    health_path: str = "/",
    warmup_timeout_s: float = 20.0,
    cwd: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> None:
    if _port_open(port) and _http_ready(port, health_path):
        print(f"[bootstrap] {name} already healthy on 127.0.0.1:{port}", flush=True)
        return

    log_file = LOG_DIR / f"{name}.log"
    pid_file = LOG_DIR / f"{name}.pid"
    env = _minimal_env(extra_env)

    print(f"[bootstrap] Starting {name} on 127.0.0.1:{port} (log: {log_file})", flush=True)
    with log_file.open("ab") as fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_file.write_text(str(proc.pid), encoding="utf-8")

    deadline = time.monotonic() + warmup_timeout_s
    while time.monotonic() < deadline:
        if _port_open(port) and _http_ready(port, health_path):
            print(f"[bootstrap] {name} HTTP-ready on 127.0.0.1:{port} (pid={proc.pid})", flush=True)
            return
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited early with code {proc.returncode}; inspect {log_file}")
        time.sleep(0.5)
    raise RuntimeError(
        f"{name} (pid={proc.pid}) did not become HTTP-ready on 127.0.0.1:{port}{health_path} "
        f"within {warmup_timeout_s:.0f}s; inspect {log_file}"
    )


def _report_native_torch() -> None:
    try:
        import torch  # type: ignore

        cuda_ok = torch.cuda.is_available()
        device_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
        print(
            f"[bootstrap] Native PyTorch {torch.__version__} | CUDA={cuda_ok} | Device={device_name}",
            flush=True,
        )
    except Exception as exc:
        print(f"[bootstrap] Warning: PyTorch probe skipped ({exc})", flush=True)


def _is_pinned_package_installed(dist_name: str, pinned_spec: str) -> bool:
    """Verify the installed distribution matches the exact pinned version (when == is specified)."""
    try:
        installed_ver = importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return False
    if "==" in pinned_spec:
        expected_ver = pinned_spec.split("==", 1)[1].strip()
        return installed_ver == expected_ver
    return True


def _requirements_satisfied(requirement_lines: list[str]) -> bool:
    """Verify every listed requirement distribution is installed (replaces mutable marker files)."""
    for raw in requirement_lines:
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        # Strip environment markers and extras
        base = line.split(";", 1)[0].strip()
        for sep in ("==", ">=", "<=", "~=", "!=", ">", "<", "@"):
            if sep in base:
                dist_name = base.split(sep, 1)[0].split("[", 1)[0].strip()
                expected = base.split("==", 1)[1].strip() if sep == "==" else None
                break
        else:
            dist_name = base.split("[", 1)[0].strip()
            expected = None
        if not dist_name:
            continue
        try:
            installed_ver = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            return False
        if expected is not None and installed_ver != expected:
            return False
    return True


def _pip_install_preserving_torch(
    packages: list[str],
    *,
    cwd: Path | None = None,
    hash_lockfile_env: str | None = None,
) -> None:
    """Install Python packages while pinning/preserving native Colab torch/CUDA wheels.

    Resolves tool-specific `hash_lockfile_env` first, then falls back to global
    `COLAB_PIP_HASH_REQUIREMENTS`. If `COLAB_REQUIRE_HASH_LOCKS=1` is set and no
    lockfile is configured, fails closed.
    """
    tool_lock = os.environ.get(hash_lockfile_env, "").strip() if hash_lockfile_env else ""
    global_lock = os.environ.get("COLAB_PIP_HASH_REQUIREMENTS", "").strip()
    lockfile = tool_lock or global_lock

    require_hashes = os.environ.get("COLAB_REQUIRE_HASH_LOCKS", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if lockfile:
        lock_path = Path(lockfile).expanduser().resolve()
        if not lock_path.is_file():
            raise RuntimeError(f"Configured hash-locked requirements file not found: {lock_path}")
        _run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-input",
                "-q",
                "--require-hashes",
                "-r",
                str(lock_path),
            ],
            cwd=cwd,
        )
        return

    if require_hashes:
        raise RuntimeError(
            f"COLAB_REQUIRE_HASH_LOCKS=1 requires {hash_lockfile_env or 'COLAB_PIP_HASH_REQUIREMENTS'} "
            "to point to a hash-locked requirements file"
        )

    constraints_file = LOG_DIR / "torch_constraints.txt"
    lines: list[str] = []
    for pkg in ("torch", "torchvision", "torchaudio"):
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "")
            if ver:
                lines.append(f"{pkg}=={ver}")
        except Exception:
            continue
    base_cmd = [sys.executable, "-m", "pip", "install", "--no-input", "-q"]
    if lines:
        constraints_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cmd = [*base_cmd, "-c", str(constraints_file), *packages]
    else:
        cmd = [*base_cmd, *packages]
    _run(cmd, cwd=cwd)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _detect_linux_arch() -> str:
    machine = platform.machine().lower()
    if machine in {"aarch64", "arm64"}:
        return "arm64"
    if machine in {"x86_64", "amd64"}:
        return "amd64"
    raise RuntimeError(f"Unsupported architecture for pinned FileBrowser verification: {machine!r}")


def _validate_hex_sha256(digest: str, label: str) -> str:
    cleaned = digest.strip().lower()
    if len(cleaned) != 64 or any(c not in "0123456789abcdef" for c in cleaned):
        raise RuntimeError(f"Invalid {label} format (expected 64-char hex SHA-256)")
    return cleaned


def _resolve_pinned_filebrowser_digests(arch: str) -> tuple[str, str]:
    """Resolve independently pinned (tarball_sha256, binary_sha256); fail closed for unknown versions."""
    asset_name = f"linux-{arch}-filebrowser.tar.gz"
    env_tar = os.environ.get("COLAB_FILEBROWSER_SHA256", "").strip()
    env_bin = os.environ.get("COLAB_FILEBROWSER_BIN_SHA256", "").strip()

    pinned_tar = PINNED_FILEBROWSER_TARBALL_SHA256.get((FILEBROWSER_VERSION, asset_name))
    pinned_bin = PINNED_FILEBROWSER_BINARY_SHA256.get((FILEBROWSER_VERSION, arch))

    tar_digest = _validate_hex_sha256(env_tar, "COLAB_FILEBROWSER_SHA256") if env_tar else pinned_tar
    bin_digest = _validate_hex_sha256(env_bin, "COLAB_FILEBROWSER_BIN_SHA256") if env_bin else pinned_bin

    if not tar_digest or not bin_digest:
        raise RuntimeError(
            f"Unpinned FileBrowser version/arch ({FILEBROWSER_VERSION}, {arch}): "
            "refusing unverified same-source checksums. Use pinned v2.32.0 or set both "
            "COLAB_FILEBROWSER_SHA256 and COLAB_FILEBROWSER_BIN_SHA256."
        )
    return tar_digest, bin_digest


def _verify_existing_filebrowser_binary(bin_path: Path, expected_bin_sha256: str) -> bool:
    """Verify existing FileBrowser binary directly against independently pinned executable SHA-256."""
    if not bin_path.is_file():
        return False
    return _sha256_file(bin_path) == expected_bin_sha256


def _install_pinned_filebrowser(dest_path: Path, arch: str, expected_tar_sha256: str, expected_bin_sha256: str) -> Path:
    """Download pinned FileBrowser release tarball and verify BOTH archive and executable SHA-256."""
    asset_name = f"linux-{arch}-filebrowser.tar.gz"
    url = f"https://github.com/filebrowser/filebrowser/releases/download/{FILEBROWSER_VERSION}/{asset_name}"

    print(f"[bootstrap] Downloading pinned FileBrowser {FILEBROWSER_VERSION} ({arch})...", flush=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        archive = Path(tmpdir) / asset_name
        urllib.request.urlretrieve(url, archive)
        actual_tar_sha256 = _sha256_file(archive)
        if actual_tar_sha256 != expected_tar_sha256:
            raise RuntimeError(
                f"FileBrowser tarball SHA-256 mismatch for {asset_name}: "
                f"expected {expected_tar_sha256}, got {actual_tar_sha256}"
            )
        with tarfile.open(archive, "r:gz") as tf:
            member = next((m for m in tf.getmembers() if Path(m.name).name == "filebrowser"), None)
            if member is None:
                raise RuntimeError("filebrowser binary not found in release archive")
            extracted = tf.extractfile(member)
            if extracted is None:
                raise RuntimeError("Unable to read filebrowser binary from release archive")
            binary_bytes = extracted.read()

        actual_bin_sha256 = hashlib.sha256(binary_bytes).hexdigest().lower()
        if actual_bin_sha256 != expected_bin_sha256:
            raise RuntimeError(
                f"FileBrowser executable SHA-256 mismatch: "
                f"expected {expected_bin_sha256}, got {actual_bin_sha256}"
            )
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(binary_bytes)
    dest_path.chmod(0o755)
    print(f"[bootstrap] FileBrowser archive & binary SHA-256 verified ({actual_bin_sha256[:16]}...)", flush=True)
    return dest_path


def _clone_pinned_commit(repo_url: str, repo_dir: Path, commit_sha: str) -> None:
    """Clone and verify an immutable 40-char Git commit SHA AND clean working tree (fail closed)."""
    clean_sha = commit_sha.strip().lower()
    if len(clean_sha) != 40 or any(c not in "0123456789abcdef" for c in clean_sha):
        raise RuntimeError(f"Expected 40-char immutable git commit SHA, got {commit_sha!r}")
    if not repo_dir.exists():
        repo_dir.mkdir(parents=True, exist_ok=True)
        _run(["git", "init", str(repo_dir)])
        _run(["git", "remote", "add", "origin", repo_url], cwd=repo_dir)
        _run(["git", "fetch", "--depth", "1", "origin", clean_sha], cwd=repo_dir)
        _run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=repo_dir)
    actual = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(repo_dir), env=_minimal_env(), text=True
    ).strip().lower()
    if actual != clean_sha:
        raise RuntimeError(f"Repository {repo_dir} HEAD {actual} != pinned commit {clean_sha}")
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=str(repo_dir), env=_minimal_env(), text=True
    ).strip()
    if dirty:
        raise RuntimeError(
            f"Repository {repo_dir} has unexpected local modifications; refusing to launch untrusted working tree"
        )


def launch_files() -> None:
    """Launch FileBrowser on 127.0.0.1:8080 with --baseurl /files."""
    arch = _detect_linux_arch()
    expected_tar_sha256, expected_bin_sha256 = _resolve_pinned_filebrowser_digests(arch)
    dest = Path("/usr/local/bin/filebrowser")
    if not _verify_existing_filebrowser_binary(dest, expected_bin_sha256):
        _install_pinned_filebrowser(dest, arch, expected_tar_sha256, expected_bin_sha256)

    db_path = LOG_DIR / "filebrowser.db"
    _spawn_daemon(
        "files",
        [
            str(dest),
            "--address",
            "127.0.0.1",
            "--port",
            "8080",
            "--baseurl",
            "/files",
            "--root",
            str(WORKSPACE_DIR),
            "--database",
            str(db_path),
            "--noauth",
        ],
        port=8080,
        health_path="/files/",
        cwd=WORKSPACE_DIR,
    )


def launch_llama() -> None:
    """Install pinned LLaMA-Factory WebUI (preserving CUDA PyTorch) on 127.0.0.1:7860."""
    repo_dir = WORKSPACE_DIR / "LLaMA-Factory"
    _clone_pinned_commit("https://github.com/hiyouga/LLaMA-Factory.git", repo_dir, LLAMA_FACTORY_COMMIT)
    if not _is_pinned_package_installed("llamafactory", f"llamafactory=={LLAMA_FACTORY_VERSION}"):
        _pip_install_preserving_torch(
            ["-e", ".[metrics]"],
            cwd=repo_dir,
            hash_lockfile_env="COLAB_LLAMA_HASH_LOCKFILE",
        )

    cli_bin = shutil.which("llamafactory-cli")
    cmd = [cli_bin, "webui"] if cli_bin else [sys.executable, "-m", "llamafactory.cli", "webui"]
    _spawn_daemon(
        "llama",
        cmd,
        port=7860,
        health_path="/",
        warmup_timeout_s=45.0,
        cwd=repo_dir,
        extra_env={
            "GRADIO_ROOT_PATH": "/llama",
            "GRADIO_SERVER_NAME": "127.0.0.1",
            "GRADIO_SERVER_PORT": "7860",
            "USE_MODELSCOPE_HUB": "0",
        },
    )


def launch_comfy() -> None:
    """Install bare ComfyUI WebUI at pinned commit (no bundled checkpoints/LTX-2 weights)."""
    repo_dir = WORKSPACE_DIR / "ComfyUI"
    _clone_pinned_commit("https://github.com/comfyanonymous/ComfyUI.git", repo_dir, COMFYUI_COMMIT)
    req_file = repo_dir / "requirements.txt"
    if req_file.exists():
        raw_lines = req_file.read_text(encoding="utf-8").splitlines()
        kept = [
            ln
            for ln in raw_lines
            if ln.strip() and not ln.strip().lower().startswith(("torch", "torchvision", "torchaudio"))
        ]
        if not _requirements_satisfied(kept):
            filtered = LOG_DIR / "comfy_requirements_notorch.txt"
            filtered.write_text("\n".join(kept) + "\n", encoding="utf-8")
            _pip_install_preserving_torch(
                ["-r", str(filtered)],
                cwd=repo_dir,
                hash_lockfile_env="COLAB_COMFY_HASH_LOCKFILE",
            )

    _spawn_daemon(
        "comfy",
        [
            sys.executable,
            "main.py",
            "--listen",
            "127.0.0.1",
            "--port",
            "8188",
            "--highvram",
        ],
        port=8188,
        health_path="/",
        warmup_timeout_s=45.0,
        cwd=repo_dir,
    )


def launch_webui() -> None:
    """Launch bare Open WebUI (exact pinned version; connect inference backend separately)."""
    if not _is_pinned_package_installed("open-webui", OPEN_WEBUI_SPEC):
        _pip_install_preserving_torch(
            [OPEN_WEBUI_SPEC],
            hash_lockfile_env="COLAB_OPEN_WEBUI_HASH_LOCKFILE",
        )
    bin_path = shutil.which("open-webui") or "open-webui"
    _spawn_daemon(
        "webui",
        [bin_path, "serve", "--host", "127.0.0.1", "--port", "3000"],
        port=3000,
        health_path="/",
        warmup_timeout_s=45.0,
        cwd=WORKSPACE_DIR,
        extra_env={
            "DATA_DIR": str(WORKSPACE_DIR / "open_webui_data"),
            "WEBUI_AUTH": os.environ.get("COLAB_OPEN_WEBUI_AUTH", "False"),
        },
    )


def launch_tb() -> None:
    """Launch TensorBoard on 127.0.0.1:6006 with --path_prefix /tb."""
    if not _is_pinned_package_installed("tensorboard", TENSORBOARD_SPEC):
        _pip_install_preserving_torch(
            [TENSORBOARD_SPEC],
            hash_lockfile_env="COLAB_TENSORBOARD_HASH_LOCKFILE",
        )
    tb_bin = shutil.which("tensorboard") or "tensorboard"
    _spawn_daemon(
        "tb",
        [
            tb_bin,
            "--host",
            "127.0.0.1",
            "--port",
            "6006",
            "--logdir",
            str(WORKSPACE_DIR / "logs"),
            "--path_prefix",
            "/tb",
        ],
        port=6006,
        health_path="/tb/",
        warmup_timeout_s=25.0,
        cwd=WORKSPACE_DIR,
    )


LAUNCHERS = {
    "files": launch_files,
    "llama": launch_llama,
    "comfy": launch_comfy,
    "webui": launch_webui,
    "tb": launch_tb,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bootstrap AI WebUIs inside a Colab GPU VM.")
    parser.add_argument(
        "--tool",
        choices=[*LAUNCHERS.keys(), "all"],
        required=True,
        help="Tool recipe to install and start on loopback.",
    )
    args = parser.parse_args(argv)

    _ensure_dirs()
    _report_native_torch()

    if args.tool == "all":
        for name in ("files", "tb", "llama", "comfy", "webui"):
            LAUNCHERS[name]()
    else:
        LAUNCHERS[args.tool]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
