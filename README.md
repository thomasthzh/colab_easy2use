# colab_easy2use

**Understand first. Compute with intent.**  
**Self-hosted visual control plane, 0-CU AI Learning Studio, and integer-μCU Compute Unit Planner for Google Colab.**

**先理解，再计算；每一次算力消费，都有明确的实验理由。**  
**自托管 Google Colab 可视化控制平面、零算力消耗（0-CU）AI 学习实验室与整数 μCU 算力成本规划工作台。**

`Version: 2.2.0` · `License: MIT` · `Python 3.12+` · `React 19 + Vite + Tailwind v4` · `Zero External CDN`

---

## 30-Second Quick Start (Zero-CU Mock Mode) / 30 秒零算力快速启动

Try the entire workbench — Cockpit, 0-CU AI Learning Studio (LoRA / VRAM / Diffusion / JSONL), Tools, Batch Queue, and Analytics — locally with **0 real GPU allocations** and **0 real CU spent**:

```bash
git clone <repository-url> colab_easy2use
cd colab_easy2use

# 1. Install backend (Python 3.12+ via uv or pip) and build frontend SPA (Node 22+)
uv sync --frozen --extra dev --extra e2e
# Or with pip:
# python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
# pip install -e ".[dev]"
(cd frontend && npm ci --ignore-scripts && npm run build:budget)

# 2. Launch in deterministic mock mode (1,000.00 simulated CU, isolated mock DB, 127.0.0.1:8000)
colab-easy2use serve --mock
```

Open **`http://127.0.0.1:8000`** in your browser (`Ctrl+K` / `⌘K` opens the Command Palette; toggle **Light / Dark** and **ZH / EN** in the header).

---

## Visual Tour (100% Mock Mode · 0 Real CU) / 界面预览

### GPU Cockpit & Integer-μCU Quote Planner
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cockpit-dark.png">
  <img alt="colab_easy2use v2.1 GPU Cockpit and Integer microCU Quote Planner" src="docs/assets/cockpit-light.png" width="100%">
</picture>

### 0-CU AI Learning Studio (LoRA · GiB VRAM · DDIM · JSONL)
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/learn-studio-dark.png">
  <img alt="colab_easy2use v2.1 0-CU AI Learning Studio" src="docs/assets/learn-studio-light.png" width="100%">
</picture>

---

## Why `colab_easy2use`? / 方案对比

| Dimension | Raw Colab Notebook UI | `google-colab-cli` Only | Hosted Notebook Clouds | `colab_easy2use v2.1` (Self-Hosted) |
| :--- | :--- | :--- | :--- | :--- |
| **0-CU Pre-Flight Learning** | None | None | Limited | Built-in 4-Lab 0-CU Studio (LoRA, GiB VRAM, DDIM, JSONL) + `compile` |
| **Budget & Stop Safety** | Manual tab close (easy burn) | Manual CLI commands | Per-platform billing | Integer μCU atomic SQLite guard, 90s buffer, 3-loop Watchdog, `StopOperation` |
| **AI WebUI Tunneling** | Ad-hoc ngrok / Cloudflare | Manual SSH port-forward | Vendor-locked | Isolated per-session loopback pool (`20000-29999`), 0 static loopback fallback |
| **Privacy & Auth** | Google session only | Local OAuth keyring | Third-party SaaS | Pluggable `none \| token \| forward_auth \| plugin`, Zero CDN, Cookie-First |

---

## Architecture / 系统架构

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img alt="colab_easy2use v2.1 Self-Hosted Control Plane Architecture" src="docs/assets/architecture-light.svg" width="100%">
</picture>

- Architecture, Schema v3, `StopOperation`, and API contracts: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Pluggable v2.0 auth & offline backup-participant protocol: [`docs/AUTH_PLUGIN.md`](docs/AUTH_PLUGIN.md)
- Design System (Solid-Cut C-E Core, WCAG AA, 108/156px Mobile Shell): [`DESIGN.md`](DESIGN.md)
- Operations, L1/L2 backup/restore transaction log, and 10-code CLI diagnostics: [`docs/RUNBOOK.md`](docs/RUNBOOK.md)
- Security Policy & Disclosure: [`SECURITY.md`](SECURITY.md)

---

## 6 Core Capabilities / 六大核心特性

1. **Instant GPU Cockpit & Integer-μCU Quote Planner / 极速 GPU 驾驶舱与整数 μCU 算力规划**
   - `GET /api/v1/state` returns cached balance (redacted for non-admins when `COLAB_EXPOSE_ACCOUNT_BALANCE_TO_USERS=0`), active sessions, and 60s telemetry sparklines in `<30ms`.
   - `POST /api/v1/gpu/quote` computes exact integer `microCU` (`1 CU = 1,000,000 μCU`) run budget + `stop_buffer_seconds` (default `90s`) with `expected_access_epoch` / `expected_quota_revision` preconditions so **Displayed Quote == Actual Reserved**.
2. **Atomic Budget Guard, 3-Loop Watchdog Gate & `StopOperation` Truthfulness**
   - Zero auto-start on boot; paid launches require explicit confirmation (`confirmed: true`) and pass the 3-loop Watchdog health gate (`idle_guard`, `budget_guard`, `cleanup`).
   - `POST /api/v1/gpu/stop` accepts optional `session_id` (falling back to `session_name`), optional `expected_generation` (returning `409 revision_conflict` when supplied and mismatched), and optional `Idempotency-Key`, returning canonical `StopOperation` (`VERIFIED_STOPPED` only when `all_confirmed_stopped === true && billing_may_continue === false && cleanup_pending_count === 0`).
3. **Capacity 503 Auto-Fallback (3-State `fallback_chain` + Mode A/B)**
   - `fallback_chain: null` uses server default policy; `fallback_chain: []` explicitly rejects all fallback GPUs; `auto_fallback: false` disables automatic substitution.
   - Mode A enforces non-increasing hourly rates (`r_{i+1} <= r_i`); Mode B requires explicit `max_rate_per_hour` cap across `T4 16GB`, `L4 24GB`, `A100 40GB`, `G4 96GB`, and `H100 80GB`.
4. **Curated AI Tool Workbench with Pre-Flight GiB VRAM Fit**
   - Curated catalog for **Marimo** (local 0-CU server on `COLAB_MARIMO_PORT`, never forces GPU start), **LLaMA-Factory**, **ComfyUI**, **Open WebUI**, **FileBrowser**, and **TensorBoard**.
   - GPU-dependent tools fail closed (`503` / WS `1013`) when unbound — zero static loopback fallback.
5. **Overnight 13-State Batch Queue with Immutable Snapshots**
   - SQLite-backed job queue (`lora_finetune`, `comfy_batch`, `hf_download`, `custom_python`) with exact 13 persisted states, SHA-256 immutable dataset snapshot binding (`dataset_snapshots`), redacted SSE/incremental log streaming, and **Auto-Stop GPU When Queue Drains**.
6. **0-CU AI Learning Studio & Visual Dataset Studio**
   - Interactive heterogeneous LoRA/rsLoRA lab (`Qwen2.5-7B = 7,615,616,512` exact integer params across 6 canonical models), GiB-calibrated FP32/FP16/BF16/FP8/INT8/NF4/Q4_K_M VRAM & 1% outlier simulator, VP log-SNR DDIM & Wan2.1 video lab, and strict line-by-line Alpaca/ShareGPT/JSONL visual dataset editor — all verified by **58 cross-language Golden Math scenarios**.
7. **Interactive Web Terminal, SSH / VS Code Remote-SSH & Session Files (`v2.2.0`)**
   - **Web Terminal**: Authenticated per-session WebSocket terminal (`Origin`-checked, owner-isolated, `RUNNING`-gated) supporting interactive shell commands (`pwd`, `ls`, `nvidia-smi`), resize frames, and clean teardown on `exit` or revocation.
   - **SSH & VS Code Remote-SSH**: Read-only connection helper generating escaped `ssh_command`, `ssh_config_snippet`, and `vscode_uri` using optional `COLAB_SSH_BASTION_HOST` (e.g. `bastion.example`) and `COLAB_SSH_REMOTE_CLI_BIN` (e.g. `colab`), with zero secrets exposed.
   - **Session Files Upload & Browse**: Per-session upload, directory listing, byte-exact download, and delete under `/content` with strict path-traversal protection (`400`) and cross-owner isolation (`403`).
   - **Multi-Session Concurrency & Proxy Pinning**: Run multiple concurrent GPU sessions via `COLAB_MAX_CONCURRENT_SESSIONS`, each assigned distinct loopback port slots in `MultiSlotTunnelRegistry`. `GET /api/v1/state` exposes `active_sessions` and `tunnels_by_session`; `GET /api/v1/recipes?session_id=<id>` scopes recipes per session; proxied tool URLs accepting `?session_id=<id>` pin access via `colab_tool_sid_<tool>` (`HttpOnly; SameSite=Lax`) with cross-owner denial (`403`).

---

## Real Google Colab & Docker Deployment / 真实 Colab 与容器部署

### Real Google Colab Mode
```bash
# google-colab-cli 0.8.1 requires Python 3.12+
pip install -e ".[cli]"
colab version && colab usage   # One-time OAuth2 login (0 GPU allocated)
colab-easy2use serve
```

> **Headless / Linux Server Note:** `pip install -e ".[cli]"` includes `keyrings.alt` for headless file-based OAuth credential storage. Configure `COLAB_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring`, `COLAB_CONFIG_DIR=/path/to/colab-cli` (`0700`), and optional `COLAB_PROXY`.

### Docker Compose (BuildKit Required)
> **Build Requirement:** The production `Dockerfile` uses BuildKit cache mounts (`--mount=type=cache`). Enable `DOCKER_BUILDKIT=1` (default on Docker 23+ / Compose v2).
```bash
# Zero-CU preview in Docker (published strictly to 127.0.0.1:8000)
export DOCKER_BUILDKIT=1
export COLAB_AUTH_TOKEN="<your-local-preview-token>"
export COLAB_SESSION_SECRET="$(openssl rand -hex 32)"
COLAB_MOCK_MODE=1 COLAB_AUTH_MODE=token docker compose up --build

# Production deployment (explicit real mode, HTTPS origin, Secure cookies)
export DOCKER_BUILDKIT=1
export COLAB_AUTH_TOKEN="<your-strong-random-token>"
export COLAB_SESSION_SECRET="$(openssl rand -hex 32)"
export COLAB_PUBLIC_ORIGIN="https://colab.example.com"
COLAB_ENV=production COLAB_MOCK_MODE=0 COLAB_AUTH_MODE=token COLAB_COOKIE_SECURE=1 docker compose up -d --build
```

### Read-Only 0-CU Marimo Dual Labs (`marimo==0.26.1`)
```bash
# Runs read-only ASGI dual labs (/marimo/lora & /marimo/diffusion, include_code=False) on 127.0.0.1:18781
python notebooks/marimo_asgi.py
```

### Operational Maintenance (0 CU)
```bash
colab-easy2use ops doctor --json
colab-easy2use ops backup --level L2 --out-dir ~/.colab_easy2use/backups
colab-easy2use ops verify-backup ~/.colab_easy2use/backups/L2_<epoch>/manifest.json
```

---

## Pluggable Authentication / 可插拔认证体系

| `COLAB_AUTH_MODE` | Behavior | Typical Use Case |
| :--- | :--- | :--- |
| `none` *(default)* | Local admin principal; CLI defaults bind host to `127.0.0.1` | Single-user localhost workbench |
| `token` | Constant-time `hmac.compare_digest` bearer token + `/api/v1/auth/login` signed `HttpOnly; SameSite=Lax` cookie | Self-hosted VPS / remote single-user |
| `forward_auth` | Trusts `COLAB_FORWARD_AUTH_HEADER` **only** when peer IP matches `COLAB_TRUSTED_PROXIES` CIDRs | Caddy / Nginx / Traefik / Authelia / Authentik |
| `plugin` | Loads `COLAB_AUTH_PLUGIN` (`plugin_api_version == "2.0"`) + offline backup participant discovery | External OIDC / SSO / Passkey portals kept outside repo |

---

## Configuration Reference / 核心环境变量

| Variable | Default | Description |
| :--- | :--- | :--- |
| `COLAB_HOST` / `COLAB_PORT` | `127.0.0.1` (`none`) / `8000` | Server bind address & port |
| `COLAB_DATA_DIR` / `COLAB_DB_PATH` | `~/.colab_easy2use` / auto-isolated `-mock.db` | Persistent data dir & SQLite WAL path (`serve --mock` refuses prod DB collision) |
| `COLAB_MOCK_MODE` | `0` | `1` runs deterministic `MockColabProvider` (0 real CU) |
| `COLAB_DEPLOYMENT_ROLE` | `active` | `active` or `preview` (non-payable dry-run role) |
| `COLAB_AUTH_MODE` | `none` | `none \| token \| forward_auth \| plugin` |
| `COLAB_SESSION_SECRET` | *(random in dev)* | Required (`>= 32` bytes) in `production` or non-mock authenticated deployments |
| `COLAB_PUBLIC_ORIGIN` | *(unset)* | Strict `https://<host>` origin (required in `production`) |
| `COLAB_EXPOSE_ACCOUNT_BALANCE_TO_USERS` | `0` | Keep `0` to redact global CU balance from non-admin users |
| `COLAB_MAX_CONCURRENT_SESSIONS` | `1` | Atomic global concurrent GPU session cap (distinct loopback tunnel slots via `MultiSlotTunnelRegistry`) |
| `COLAB_SSH_BASTION_HOST` | *(unset)* | Optional SSH bastion host (e.g. `bastion.example`) used for generated SSH / VS Code Remote-SSH snippets |
| `COLAB_SSH_REMOTE_CLI_BIN` | *(unset)* | Optional remote CLI binary path/name (e.g. `colab`) used in bastion SSH proxy commands |
| `COLAB_DAILY_CU_CAP` / `COLAB_SESSION_CU_CAP` | `100.0` / `40.0` | Atomic daily & per-session CU caps (`none` to disable) |
| `COLAB_OWNER_FLOOR_CU` | *(unset / `None`)* | Optional shared-account balance floor protecting owner headroom from non-admin starts (zero numeric leakage to non-admins) |
| `COLAB_STOP_BUFFER_SECONDS` | `90` | Unified non-guarantee release risk buffer (seconds) |
| `COLAB_IDLE_MINUTES` / `COLAB_HIGH_TIER_IDLE_MINUTES` | `15` / `10` | Dual-signal watchdog idle thresholds (`T4/L4` vs `A100/G4/H100`) |
| `COLAB_FALLBACK_CHAIN` | `G4,A100,L4,T4` | Default capacity-503 fallback accelerator order |
| `COLAB_TOOL_PROXY_ORIGIN` | *(unset)* | Optional dedicated origin isolating proxied tool WebUIs from `/api/*` |

---

## Security & Privacy Invariants

- **Zero Secrets or Personal Data**: No personal domains, IP addresses, usernames, OAuth tokens, cookies, or proprietary login code exist in this repository.
- **Zero External CDN Dependencies**: All styles, icons, and visualizations are bundled locally; CSP blocks external script/font origins.
- **Full-Chain Redaction**: All exceptions and logs pass through `observability/redact.py` with structured `{ diag_code, billing_impact, remediation }` envelopes.

---

## Contributing & License

Please read [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CHANGELOG.md`](CHANGELOG.md), and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) before opening a pull request.

Licensed under the [MIT License](LICENSE).
