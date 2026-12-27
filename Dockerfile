# syntax=docker/dockerfile:1.7
# colab_easy2use v2.1 — 3-Stage Deterministic BuildKit Container Build
# All base images are pinned by immutable @sha256 digest (zero floating :latest tags).

# ---------------------------------------------------------------------------
# Stage 1: Frontend Builder (Node 22 Alpine, locked npm ci --ignore-scripts)
# ---------------------------------------------------------------------------
FROM node:22.14.0-alpine3.21@sha256:9bef0ef1e268f60627da9ba7d7605e8831d5b56ad07487d24d1aa386336d1944 AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm \
    npm ci --ignore-scripts --no-audit --no-fund
COPY frontend/ ./
COPY tests/fixtures/golden_math_v2.json /build/tests/fixtures/
RUN npm run build && node scripts/check-budget.mjs \
    && rm -rf /build/frontend/.vite-manifest.json /build/backend/colab_easy2use/static_dist/.vite

# ---------------------------------------------------------------------------
# Stage 2: Python Wheel & Dependency Builder (Python 3.12 Slim Bookworm)
# ---------------------------------------------------------------------------
FROM python:3.12.9-slim-bookworm@sha256:48a11b7ba705fd53bf15248d1f94d36c39549903c5d59edcfa2f3f84126e7b44 AS python-builder
ARG INSTALL_COLAB_CLI=1
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY locks ./locks

RUN --mount=type=cache,target=/root/.cache/pip <<'SH'
set -eu
python -m venv /opt/venv
cat <<'REQ' > /tmp/requirements-build.txt
setuptools==75.8.0 \
    --hash=sha256:e3982f444617239225d675215d51f6ba05f845d4eec313da4418fdbb56fb27e3
wheel==0.45.1 \
    --hash=sha256:708e7481cc80179af0e556bbf0cc00b8444c7321e2700b8d8580231d13017248
REQ
/opt/venv/bin/pip install --only-binary=:all: --require-hashes -r /tmp/requirements-build.txt
if [ "${INSTALL_COLAB_CLI}" = "1" ]; then
  /opt/venv/bin/pip install --require-hashes -r locks/requirements-cli.txt
else
  /opt/venv/bin/pip install --require-hashes -r locks/requirements-core.txt
fi
rm -f /tmp/requirements-build.txt
SH

COPY backend ./backend
COPY recipes ./recipes
COPY notebooks ./notebooks
COPY --from=frontend-builder /build/frontend/package-lock.json ./frontend/package-lock.json
COPY --from=frontend-builder /build/backend/colab_easy2use/static_dist ./backend/colab_easy2use/static_dist

RUN <<'SH'
set -eu
/opt/venv/bin/pip install --no-cache-dir --no-build-isolation --no-deps .
/opt/venv/bin/pip uninstall -y setuptools wheel
/opt/venv/bin/python - <<'PY'
import hashlib, sqlite3, subprocess
from pathlib import Path

lines = ["=== colab_easy2use v2.1 BUILD MANIFEST ==="]
lines.append("\n[sqlite_runtime]")
conn = sqlite3.connect(":memory:")
try:
    src_id = conn.execute("SELECT sqlite_source_id()").fetchone()[0]
finally:
    conn.close()
lines.append(f"sqlite_version={sqlite3.sqlite_version}")
lines.append(f"sqlite_source_id={src_id}")

lines.append("\n[lockfile_sha256]")
for rel in ("uv.lock", "locks/requirements-core.txt", "locks/requirements-cli.txt", "frontend/package-lock.json"):
    p = Path("/build") / rel
    assert p.is_file(), f"Missing required lockfile for BUILD_MANIFEST.txt: {p}"
    lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}")

lines.append("\n[pip_freeze]")
freeze = subprocess.check_output(["/opt/venv/bin/pip", "freeze"], text=True)
lines.extend(sorted(line.strip() for line in freeze.splitlines() if line.strip()))

lines.append("\n[frontend_static_dist_sha256]")
dist_root = Path("/build/backend/colab_easy2use/static_dist")
assert not (dist_root / ".vite").exists(), "Forbidden .vite metadata inside static_dist"
dist_files = sorted(p for p in dist_root.rglob("*") if p.is_file())
assert dist_files, "Built frontend static_dist is empty"
for f in dist_files:
    rel = f.relative_to(dist_root).as_posix()
    lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  static_dist/{rel}")

Path("/opt/venv/BUILD_MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
SH

# ---------------------------------------------------------------------------
# Stage 3: Minimal Non-Root Runtime (Python 3.12 Slim Bookworm)
# ---------------------------------------------------------------------------
FROM python:3.12.9-slim-bookworm@sha256:48a11b7ba705fd53bf15248d1f94d36c39549903c5d59edcfa2f3f84126e7b44 AS runtime
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    COLAB_HOST=0.0.0.0 \
    COLAB_PORT=8000 \
    COLAB_DATA_DIR=/data \
    COLAB_CONFIG_DIR=/data/colab-cli \
    XDG_DATA_HOME=/data/xdg-data \
    XDG_CONFIG_HOME=/data/xdg-config \
    COLAB_DEPLOYMENT_ROLE=active \
    COLAB_EXPOSE_ACCOUNT_BALANCE_TO_USERS=0 \
    COLAB_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring \
    PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring \
    HOME=/home/colabuser

WORKDIR /app
RUN set -eu; \
    apt-get update && apt-get install -y --no-install-recommends \
      openssh-client curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin colabuser \
    && mkdir -p /data /data/colab-cli /data/xdg-data /data/xdg-config /run/colab-easy2use /home/colabuser/.config /home/colabuser/.ssh \
    && ln -sfn /data/colab-cli /home/colabuser/.config/colab-cli

COPY --chown=root:root --from=python-builder /opt/venv /opt/venv
COPY --chown=root:root --from=python-builder /opt/venv/BUILD_MANIFEST.txt /app/BUILD_MANIFEST.txt
COPY --chown=root:root recipes ./recipes
COPY --chown=root:root notebooks ./notebooks

RUN set -eu; \
    printf '\n[runtime_dpkg_packages]\n' >> /app/BUILD_MANIFEST.txt; \
    dpkg-query -W -f='${Package}=${Version}\n' | sort >> /app/BUILD_MANIFEST.txt; \
    chown -R colabuser:colabuser /data /run/colab-easy2use /home/colabuser; \
    chmod 700 /data/colab-cli /data/xdg-data /data/xdg-config /home/colabuser/.ssh

USER colabuser
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health/live && curl -fsS http://127.0.0.1:8000/health/ready || exit 1

CMD ["colab-easy2use", "serve"]
