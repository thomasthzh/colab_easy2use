# Stage 1: Build React 19 SPA with Vite (zero CDN dependencies, locked install)
FROM node:22-alpine AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: FastAPI Runtime (non-root colabuser, read-only app source)
FROM python:3.12-slim
ARG INSTALL_COLAB_CLI=1
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    COLAB_HOST=0.0.0.0 \
    COLAB_PORT=8000 \
    COLAB_DATA_DIR=/data \
    COLAB_CONFIG_DIR=/data/colab-cli \
    XDG_DATA_HOME=/data/xdg-data \
    XDG_CONFIG_HOME=/data/xdg-config \
    COLAB_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring \
    PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring \
    HOME=/home/colabuser

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    openssh-client curl ca-certificates && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY backend ./backend
COPY recipes ./recipes
COPY notebooks ./notebooks
COPY --from=frontend-builder /build/backend/colab_easy2use/static_dist ./backend/colab_easy2use/static_dist

RUN pip install --no-cache-dir --upgrade pip \
    && if [ "${INSTALL_COLAB_CLI}" = "1" ]; then pip install --no-cache-dir ".[cli]"; else pip install --no-cache-dir .; fi \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin colabuser \
    && mkdir -p /data /data/colab-cli /data/xdg-data /data/xdg-config /home/colabuser/.config /home/colabuser/.ssh \
    && ln -sfn /data/colab-cli /home/colabuser/.config/colab-cli \
    && chown -R root:root /app \
    && chown -R colabuser:colabuser /data /home/colabuser \
    && chmod 700 /data/colab-cli /data/xdg-data /data/xdg-config /home/colabuser/.ssh

USER colabuser
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/api/v1/health/live || exit 1

CMD ["colab-easy2use", "serve"]
