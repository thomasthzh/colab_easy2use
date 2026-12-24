# colab_easy2use

**Self-hosted visual control plane, 0-CU AI Learning Studio, and Compute Unit (CU) Juicer for Google Colab.**

**自托管 Google Colab 可视化控制平面、零算力消耗（0-CU）AI 学习实验室与算力榨汁机（CU Juicer）。**

`License: MIT` · `Python 3.11+` · `React 19 + Vite + Tailwind v4` · `Zero External CDN`

---

## Overview / 项目简介

`colab_easy2use` turns `google-colab-cli` into a fast, budget-safe, self-hosted web workbench. It prevents accidental Compute Unit (CU) burn with atomic SQLite budget guards and a dual-signal GPU watchdog, automates multi-port SSH tunneling for popular AI WebUIs, schedules overnight batch jobs that shut down the GPU when drained, and includes an interactive **0-CU AI Learning Studio** so beginners can master LoRA, quantization, diffusion, and JSONL datasets before spending a single Compute Unit.

`colab_easy2use` 将 `google-colab-cli` 封装为安全、可控、开箱即用的自托管 Web 工作台：通过 SQLite 原子预算闸门与双信号智能看门狗防止算力空烧，一键托管热门 AI 工具的 SSH 反向代理隧道，提供支持队列排空自动关机的过夜批处理调度器，并内置 **0-CU AI 学习实验室**，让你在不消耗任何算力单位的前提下直观掌握 LoRA、量化显存估算、扩散采样与数据集校验。

---

## Architecture / 系统架构

```text
+-----------------------------------------------------------------------------+
|  Browser SPA (React 19 + TS + Tailwind v4, Dark/Light, ZH/EN, Zero CDN)     |
|  Cockpit (/) | Tools (/tools) | Queue (/queue) | Learn (/learn) | Analytics |
+------------------------------------+----------------------------------------+
                                     | REST / SSE / WebSocket
                                     v
+-----------------------------------------------------------------------------+
|  FastAPI Control Plane (`colab_easy2use`)                                   |
|  +-----------------------------------------------------------------------+  |
|  | Pluggable Auth Middleware: none | token | forward_auth | plugin       |  |
|  |   - HTTP Auth + Pre-Accept WebSocket Auth (4401 / 4403)               |  |
|  +-----------------------------------------------------------------------+  |
|  | Core Services & Guardrails                                            |  |
|  |   - Instant Cached State (<30ms) + Background Refresh                 |  |
|  |   - Atomic Budget Guard (SQLite WAL + BEGIN IMMEDIATE)                |  |
|  |   - Session Lifecycle (Idempotency-Key + 503 Auto-Fallback)           |  |
|  |   - Dual-Signal Smart Watchdog (Activity + Fresh nvidia-smi Util)     |  |
|  |   - Persistent Batch Scheduler (Auto-Stop on Queue Drain)             |  |
|  |   - Allowlisted Reverse Proxy (/marimo /llama /comfy /webui /files/tb)|  |
|  +----------------------+---------------------------------+--------------+  |
|                         |                                 |                 |
|                         v                                 v                 |
|        +--------------------------------+   +----------------------------+  |
|        | SQLite (WAL, 6-table ledger)   |   | SSH Multi-Port Tunnel Sup. |  |
|        +--------------------------------+   +-------------+--------------+  |
+-------------------------+---------------------------------+-----------------+
                          |                                 |
          +---------------+----------------+                | Loopback Only
          v                                v                v (18781-18786)
+--------------------+          +----------------------+  +-------------------+
| MockColabProvider  |          | CliColabProvider     |  | Colab GPU Runtime |
| (COLAB_MOCK_MODE=1 |          | (google-colab-cli +  |  | T4/L4/A100/G4/H100|
|  0 Real CU Burned) |          |  Proxy / Keyring)    |  | Remote WebUIs     |
+--------------------+          +----------------------+  +-------------------+
```

For the full schema and REST/SSE/WS contract, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## 6 Core Capabilities / 六大核心特性

1. **Instant GPU Cockpit & CU Juicer Outcome Translator / 极速 GPU 驾驶舱与算力榨汁机**
   - `GET /api/v1/state` returns cached balance, active sessions, and 60s telemetry sparklines in `<30ms` while refreshing in the background.
   - Translates remaining CU balance into tangible outputs (estimated LoRA runs, video clips, image generations, and hours per GPU) across `Economy / Balanced / Fastest` profiles.
2. **Atomic Budget Guard & Dual-Signal Smart Watchdog / 原子预算防线与双信号智能看门狗**
   - Zero auto-start on boot; paid launches require explicit confirmation (`confirmed: true`) and support `Idempotency-Key` deduplication.
   - Daily and per-session CU caps are validated atomically inside SQLite `BEGIN IMMEDIATE` transactions before any provider allocation.
   - Auto-stop triggers only when **both** HTTP/WS/job inactivity exceeds the threshold **and** fresh `nvidia-smi` GPU utilization stays below `gpu_busy_pct` (stale telemetry resets idle eligibility; active jobs veto shutdown).
3. **Capacity 503 Auto-Fallback / 503 算力紧缺自动降级切换**
   - Automatically falls back across compatible GPU tiers (`T4 16GB`, `L4 24GB`, `A100 40GB`, `G4 96GB`, `H100 80GB`) within budget on capacity `503` errors with bounded retries.
   - Never retries on authentication (`401/403`) or configuration errors.
4. **High-Star Tool Launchpad with Pre-Flight VRAM Fit / 热门 AI 工具一键部署与显存预检**
   - Curated catalog for **Marimo** (optional local 0-CU server on `COLAB_MARIMO_PORT`), **LLaMA-Factory**, **ComfyUI** (base WebUI; add LTX-2/custom models & workflows post-launch), **Open WebUI** (base WebUI; pair with your chosen inference backend), **FileBrowser**, and **TensorBoard**.
   - Computes live Pre-Flight VRAM compatibility (`Fits / Tight / Insufficient / Unknown`) against your selected or active GPU and proxies each tool through allowlisted loopback ports.
5. **Overnight CU Juicer Batch Queue / 过夜批处理队列与排空自动关机**
   - SQLite-backed job queue (`lora_finetune`, `comfy_batch`, `hf_download`, `custom_python`) with priority controls, bounded retries, live log streaming, SHA-256 artifact checksums, and **Auto-Stop GPU When Queue Drains**.
6. **0-CU AI Learning Studio & Visual Dataset Studio / 零算力 AI 学习实验室与数据集工坊**
   - Interactive LoRA parameter lab, FP16/BF16/INT8/NF4 VRAM calculator, diffusion denoising simulator, and line-by-line Alpaca/ShareGPT/JSONL visual dataset editor — plus two local Marimo notebooks under `notebooks/` that burn **0 CU**.

---

## Quick Start / 快速开始

### 1. Instant Zero-CU Demo (Mock Mode) / 零算力本地体验（模拟模式）

Test every UI screen, GPU lifecycle flow, watchdog veto, batch queue, and learning simulator locally without a Google Colab account or any real CU spend:

```bash
git clone <repository-url> colab_easy2use
cd colab_easy2use

# 1. Build the frontend SPA (Node 22+)
cd frontend
npm ci
npm run build
cd ..

# 2. Install the Python backend (Python 3.11+)
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"

# 3. Start in deterministic mock mode (2499.11 simulated CU, bound to 127.0.0.1:8000)
colab-easy2use serve --mock
```

Open `http://127.0.0.1:8000` in your browser. Press `Ctrl+K` / `⌘K` anytime for the command palette, or toggle **Dark / Light** and **ZH / EN** in the header.

### 2. Real Google Colab Mode / 连接真实 Google Colab

```bash
# google-colab-cli 0.8.x requires Python 3.12+
pip install -e ".[cli]"

# Verify CLI installation and complete one-time OAuth2 login (0 GPU allocated)
colab version
colab usage

# Launch bound to loopback (or configure COLAB_AUTH_MODE=token|forward_auth|plugin for remote access)
colab-easy2use serve
```

> **Headless / Linux Server Note:** `pip install -e ".[cli]"` includes `keyrings.alt` for headless file-based OAuth credential storage when no OS desktop keyring daemon is available. Set `COLAB_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring` (or another `keyring` backend), `COLAB_CONFIG_DIR=/path/to/colab-cli` (`0700` permissions), and optional `COLAB_PROXY` (or `COLAB_HTTP_PROXY` / `COLAB_HTTPS_PROXY`) if your host requires an outbound proxy to reach Google APIs. Run `colab logout` to clear local OAuth2 credentials.

### 3. Docker Compose / 容器化部署

```bash
# Quick zero-CU preview in Docker (host port published strictly to 127.0.0.1:8000, token-authenticated)
export COLAB_AUTH_TOKEN="<your-local-preview-token>"
COLAB_MOCK_MODE=1 COLAB_AUTH_MODE=token docker compose up --build

# Production deployment with bearer token + signed HttpOnly cookie auth (explicit real mode).
# Exporting COLAB_AUTH_TOKEN (or storing it in an untracked .env file) keeps it set for subsequent `docker compose exec` calls:
export COLAB_AUTH_TOKEN="<your-strong-random-token>"
COLAB_MOCK_MODE=0 COLAB_AUTH_MODE=token COLAB_COOKIE_SECURE=1 docker compose up -d --build

# One-time headless SSH keypair + OAuth2 provisioning inside the container (0 GPU allocated).
# Credentials, CLI config, and SSH keys persist across restarts in the 0700 named Docker volumes
# (`colab_easy2use_cli_state`, `colab_easy2use_keyring`, `colab_easy2use_ssh`):
docker compose exec colab-easy2use sh -c 'test -f /home/colabuser/.ssh/id_ed25519 || ssh-keygen -t ed25519 -N "" -f /home/colabuser/.ssh/id_ed25519'
docker compose exec -it colab-easy2use colab version
docker compose exec -it colab-easy2use colab usage
```

---

## Pluggable Authentication / 可插拔认证体系

`colab_easy2use` keeps all personal or proprietary login flows strictly outside this open-source repository and supports four authentication modes via `COLAB_AUTH_MODE`:

| `COLAB_AUTH_MODE` | Behavior / 行为说明 | Typical Use Case / 适用场景 |
| :--- | :--- | :--- |
| `none` *(default)* | Grants local admin principal; CLI defaults bind host to `127.0.0.1` | Single-user localhost workbench |
| `token` | Constant-time `hmac.compare_digest` bearer-token header (`Authorization`) + `/api/v1/auth/login` issuing a signed `HttpOnly; SameSite=Lax` cookie | Self-hosted VPS or remote single-user access |
| `forward_auth` | Trusts `COLAB_FORWARD_AUTH_HEADER` (default `X-Forwarded-User`) **only** when peer IP matches `COLAB_TRUSTED_PROXIES` CIDRs | Reverse proxies (Caddy, Nginx, Traefik, Authelia, Authentik, Cloudflare Access) |
| `plugin` | Dynamically loads `COLAB_AUTH_PLUGIN` (`pkg.mod:register_auth` or `/abs/path/plugin.py:register_auth`) at startup | Private OAuth, SSO, Passkey, or custom login providers kept outside the repo |

See [`docs/AUTH_PLUGIN.md`](docs/AUTH_PLUGIN.md) for the complete `AuthBackend` contract, WebSocket pre-accept rules (`4401`/`4403`), and a copy-paste plugin template.

---

## Configuration Reference / 环境变量配置

| Variable | Default | Description |
| :--- | :--- | :--- |
| `COLAB_HOST` | `127.0.0.1` (`none`) / `0.0.0.0` (auth enabled) | Server bind address |
| `COLAB_PORT` | `8000` | Server bind port |
| `COLAB_DATA_DIR` | `~/.colab_easy2use` | Persistent data directory |
| `COLAB_DB_PATH` | `<COLAB_DATA_DIR>/colab_easy2use.db` (`-mock.db` when mock mode) | SQLite database path (WAL mode, isolated by mode by default) |
| `COLAB_MOCK_MODE` | `0` | Set `1` to run with `MockColabProvider` (0 real CU) |
| `COLAB_AUTH_MODE` | `none` | `none \| token \| forward_auth \| plugin` |
| `COLAB_AUTH_TOKEN` | *(unset)* | Required secret when `COLAB_AUTH_MODE=token` |
| `COLAB_FORWARD_AUTH_HEADER` | `X-Forwarded-User` | Identity header for `forward_auth` |
| `COLAB_FORWARD_AUTH_ADMIN_USERS` | *(unset)* | Comma-separated admin identities granted `admin` role in `forward_auth` |
| `COLAB_TRUSTED_PROXIES` | `127.0.0.1/32,::1/128` | Comma-separated trusted proxy CIDRs for `forward_auth` |
| `COLAB_COOKIE_SECURE` | `1` (`COLAB_ENV=production`) / auto | Enforce `Secure` attribute on auth session cookies |
| `COLAB_ENV` | *(unset)* | Set `production` to enforce `Secure` auth cookies by default |
| `COLAB_TOOL_PROXY_ORIGIN` | *(unset)* | Optional dedicated origin (e.g. `https://tools.example.com`) isolating proxied tool WebUIs from gateway `/api/*` browser origin |
| `COLAB_PROXY_FORWARD_COOKIES` | *(unset)* | Explicit cookie-name allowlist forwarded through reverse proxy in `forward_auth` mode |
| `COLAB_AUTH_PLUGIN` | *(unset)* | `module.path:register_auth` or `/abs/path/plugin.py:register_auth` |
| `COLAB_CLI_BIN` | `colab` | Path or name of the `google-colab-cli` executable |
| `COLAB_CONFIG_DIR` | *(CLI default)* / `/data/colab-cli` (Docker) | Persistent `google-colab-cli` config & session cache directory |
| `COLAB_KEYRING_BACKEND` | *(OS keyring)* / `keyrings.alt.file.PlaintextKeyring` (Docker) | Headless `PYTHON_KEYRING_BACKEND` class passed to `google-colab-cli` |
| `COLAB_PROXY` / `COLAB_HTTP_PROXY` / `COLAB_HTTPS_PROXY` | *(unset)* | Outbound HTTP(S) proxy for provider CLI calls |
| `COLAB_ALLOW_INSECURE_BIND` | `0` | Set `1` only for isolated dev when binding non-loopback with `auth_mode=none` |
| `COLAB_DAILY_CU_CAP` | `100.0` | Atomic daily CU budget cap (`none` to disable) |
| `COLAB_SESSION_CU_CAP` | `40.0` | Atomic per-session CU budget cap (`none` to disable) |
| `COLAB_IDLE_MINUTES` | `45` | Dual-signal watchdog inactivity threshold (minutes) |
| `COLAB_GPU_BUSY_PCT` | `5` | Watchdog GPU utilization veto threshold (%) |
| `COLAB_FALLBACK_CHAIN` | `G4,A100,L4,T4` | Default capacity-503 fallback accelerator order |
| `COLAB_MARIMO_PORT` .. `COLAB_TB_PORT` | `18781` .. `18786` | Allowlisted loopback ports for proxied tools |

---

## Security & Privacy Invariants / 安全与隐私原则

- **Zero Secrets or Personal Data:** No personal domains, IP addresses, usernames, OAuth tokens, cookies, or proprietary login code exist anywhere in the repository.
- **Loopback-Safe Default:** With `COLAB_AUTH_MODE=none`, the CLI defaults to `127.0.0.1` and warns loudly if bound to a non-loopback interface without authentication.
- **Pre-Accept WebSocket Enforcement:** Both HTTP and WebSocket connections are authenticated before upgrade (`4401` unauthenticated, `4403` forbidden).
- **SSRF, Origin & Traversal Protection:** Reverse proxy endpoints (`/marimo/*`, `/llama/*`, `/comfy/*`, `/webui/*`, `/files/*`, `/tb/*`) forward exclusively to allowlisted loopback ports with normalized path checks, gateway auth-cookie blocking, path-scoped upstream cookies, relative redirect rewriting, and hop-by-hop header stripping. For multi-user deployments, configure `COLAB_TOOL_PROXY_ORIGIN` AND terminate your external reverse proxy (Caddy/Nginx/Traefik) so the tool hostname routes ONLY `/marimo|/llama|/comfy|/webui|/files|/tb` (returning `404`/`403` on `/api/*` at the proxy edge) while the gateway hostname routes `/api/*` and SPA pages.
- **Zero External CDN Dependencies:** All UI styles, icons, and SVG telemetry charts are bundled locally — no third-party fonts, trackers, or remote scripts.

---

## Roadmap / 路线图

- [x] Instant cached GPU Cockpit, CU Juicer Outcome Translator & 60s SVG telemetry sparklines
- [x] Atomic SQLite budget guard, `Idempotency-Key` deduplication & Capacity 503 auto-fallback
- [x] Dual-signal Smart Watchdog (`nvidia-smi` + activity veto) & Emergency Stop All
- [x] Pluggable Auth (`none`, `token`, `forward_auth`, external `plugin`) with pre-accept WS auth
- [x] High-Star Tool Launchpad with Pre-Flight VRAM Fit & allowlisted HTTP/WS reverse proxy
- [x] Persistent Batch Queue with Auto-Stop-on-Drain & 0-CU AI Learning / Dataset Studio
- [ ] Multi-account Colab profile switching & per-project CU cost allocation tags
- [ ] Webhook / Slack / Discord budget threshold and batch completion notifications
- [ ] Exportable reproducible training recipe bundles (YAML/JSON)

---

## Contributing & License / 参与贡献与开源协议

Contributions are welcome! Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) before opening a pull request.

Licensed under the [MIT License](LICENSE).
