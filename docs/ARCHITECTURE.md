# `colab_easy2use` — Canonical Architecture & API Contract (v1.0)

> Single source of truth synthesized from the 4 Round-1 `gpt-6.3-astra` Blueprint Specifications.
> All backend, frontend, test, and QA agents MUST adhere strictly to this contract.

---

## 1. Core Design Invariants (Non-Negotiable)

1. **Zero secrets or personal data in repo**: No hardcoded auth/QR logic, no personal domains/IPs/usernames, no OAuth tokens/keys/cookies.
2. **Pluggable Auth (`COLAB_AUTH_MODE`)**:
   - `none` (default): anonymous `Principal(id="local", roles=frozenset({"admin"}))` — safe for loopback `127.0.0.1` binding.
   - `token`: `Authorization: Bearer <COLAB_AUTH_TOKEN>` (constant-time `hmac.compare_digest`) + `/api/v1/auth/login` exchanging token for secure `HttpOnly; SameSite=Lax` cookie so browsers & WebSockets work seamlessly.
   - `forward_auth`: trusts `COLAB_FORWARD_AUTH_HEADER` (default `X-Forwarded-User`) ONLY when client IP is inside `COLAB_TRUSTED_PROXIES` CIDRs.
   - `plugin`: dynamically imports `COLAB_AUTH_PLUGIN` (`module.path:register_auth` OR `/abs/path/to/plugin.py:register_auth`), calls `register_auth(app, state) -> AuthBackend`. Invalid plugin aborts startup.
   - Auth checks run **before** WebSocket `accept()` (reject with close code `4401` unauthenticated / `4403` forbidden).
   - Only `/api/v1/health/live` (and explicit routes listed in `backend.public_paths`, e.g. `/auth/login`, `/auth/sso/callback`, `/api/v1/auth/login`, `/api/v1/auth/logout`) bypass auth.
3. **Zero auto-start GPU on boot**: Startup reconciles existing provider sessions only. Paid allocation requires explicit user action (`POST /api/v1/gpu/start` with `confirmed: true`).
4. **Dual-signal Smart Watchdog**: Independently samples remote `nvidia-smi` GPU utilization (`>= gpu_busy_pct` vetoes shutdown) AND tracks HTTP/WS/job activity. Missing/stale telemetry resets idle eligibility. Re-checks under per-session `asyncio.Lock` immediately before stopping. Tracks `estimated_cu_saved`.
5. **Atomic Budget Guard & Idempotency**: Every billable launch validates `daily_cu_cap` and `session_cu_cap` atomically inside SQLite `BEGIN IMMEDIATE` before calling the provider. Concurrent clicks with the same `Idempotency-Key` (or in-flight session start lock) MUST only call `provider.allocate()` once.
6. **Capacity 503 Auto-Fallback**: Distinguishes `capacity_503` (bounded retries + fallback chain across VRAM-compatible accelerators within budget) from `auth_error` (`401/403` -> **0 retries**) and `config_error` (**0 retries**).
7. **Deterministic Mock Mode (`COLAB_MOCK_MODE=1`)**: Full in-process simulator (`MockColabProvider`) with realistic balance (`2499.11 CU`), GPU specs, live telemetry curves, recipe deployment stages, job execution logs, and injectable fault hooks for `pytest` and real-Chrome Playwright E2E with zero real CU consumed.
8. **Zero External CDN Dependencies**: React 19 + TypeScript + Tailwind CSS v4 SPA built to `backend/colab_easy2use/static_dist/` with local SVG charts & inline/system fonts.

---

## 2. Package Layout

```text
colab_easy2use/
├── backend/colab_easy2use/
│   ├── __init__.py
│   ├── main.py              # FastAPI app factory, lifespan, SPA fallback
│   ├── cli.py               # `colab-easy2use serve` CLI entry point
│   ├── config.py            # Env-driven Settings dataclass
│   ├── state.py             # Shared AppState container
│   ├── db/
│   │   ├── database.py      # aiosqlite WAL connection + init
│   │   ├── schema.sql       # Canonical 6-table schema
│   │   └── repositories.py  # Typed CRUD & ledger queries
│   ├── auth/
│   │   ├── base.py          # Principal, AuthBackend Protocol
│   │   ├── middleware.py    # HTTP + WS auth enforcement
│   │   ├── none.py
│   │   ├── token.py
│   │   ├── forward_auth.py
│   │   └── plugin.py        # Dynamic module or file-path loader
│   ├── providers/
│   │   ├── base.py          # ColabProvider Protocol + typed errors
│   │   ├── cli.py           # google-colab-cli async subprocess adapter
│   │   └── mock.py          # Deterministic simulator + fault injection
│   ├── services/
│   │   ├── events.py        # Persisted event bus + SSE fan-out
│   │   ├── juicer.py        # CU translator, VRAM fit & LoRA math
│   │   ├── budget.py        # Atomic budget guard (BEGIN IMMEDIATE)
│   │   ├── tunnels.py       # SSH multi-port tunnel supervisor
│   │   ├── telemetry.py     # GPU util/VRAM/temp/power sampler
│   │   ├── watchdog.py      # Dual-signal smart auto-stop daemon
│   │   ├── recipes.py       # High-star tool catalog & deployer
│   │   ├── sessions.py      # Session lifecycle, 503 fallback, idempotency
│   │   ├── scheduler.py     # Persistent overnight batch queue daemon
│   │   └── datasets.py      # Dataset CRUD + JSONL/Alpaca/ShareGPT validator
│   ├── proxy/
│   │   ├── http.py          # Allowlisted HTTP reverse proxy
│   │   └── websocket.py     # Authenticated WS reverse proxy
│   ├── api/
│   │   ├── schemas.py       # Pydantic v2 API models
│   │   ├── health.py
│   │   ├── overview.py      # Instant cached /api/v1/state
│   │   ├── sessions.py      # Start/stop/stop-all/telemetry/tunnel/exec
│   │   ├── recipes.py       # Tool launchpad & pre-flight VRAM check
│   │   ├── jobs.py          # CU Juicer batch queue CRUD + control
│   │   ├── datasets.py      # Visual dataset studio API
│   │   ├── learning.py      # 0-CU VRAM, LoRA & CU Juicer calculators
│   │   ├── analytics.py     # Ledger, history, CSV/JSON export
│   │   ├── settings.py      # Settings read/patch with revision OCC
│   │   ├── events.py        # SSE stream + event history
│   │   └── proxy.py         # /marimo, /llama, /comfy, /webui, /files, /tb
│   └── static_dist/         # Built frontend (gitignored)
├── frontend/                # Vite + React 19 + TS + Tailwind v4
├── recipes/                 # Remote bootstrap scripts for Colab VMs
├── notebooks/               # Local 0-CU Marimo learning notebooks
├── tests/                   # pytest unit/security/CU + Playwright Chrome E2E
└── docs/ARCHITECTURE.md
```

---

## 3. SQLite Schema (`WAL`, `foreign_keys=ON`, `busy_timeout=5000`)

Tables:
- `sessions_ledger`: `id`, `provider_id`, `owner`, `name`, `accelerator`, `high_mem`, `status` (`STARTING|RUNNING|STOPPING|STOPPED|CLEANUP_PENDING|ERROR`), `created_at`, `started_at`, `stopped_at`, `last_activity_at`, `last_gpu_busy_at`, `last_probe_at`, `gpu_util`, `vram_used_mb`, `vram_total_mb`, `temp_c`, `power_w`, `idle_since`, `cu_used`, `cu_cap`, `rate_per_hour`, `stop_reason`, `request_key UNIQUE`, `revision`, `error`, `active_recipes_json`.
- `cu_snapshots`: `id`, `session_id`, `sampled_at`, `balance`, `rate_per_hour`, `delta`, `source`, `sample_key UNIQUE`.
- `batch_jobs`: `id`, `owner`, `session_id`, `dataset_id`, `name`, `job_type` (`lora_finetune|comfy_batch|hf_download|custom_python`), `payload_json`, `accelerator_pref`, `estimated_cu`, `cu_used`, `status` (`QUEUED|WAITING_GPU|RUNNING|SUCCEEDED|FAILED|CANCELLED|PAUSED`), `priority`, `retries`, `max_retries`, `progress_pct`, `created_at`, `started_at`, `finished_at`, `exit_code`, `log_text`, `artifact_checksum`, `error`, `request_key UNIQUE`.
- `datasets`: `id`, `owner`, `name`, `format` (`alpaca|sharegpt|jsonl`), `row_count`, `valid_rows`, `invalid_rows`, `size_bytes`, `sha256`, `content_text`, `validation_errors_json`, `created_at`, `updated_at`.
- `settings`: `key PRIMARY KEY`, `value_json`, `revision`, `updated_at`.
- `event_logs`: `id INTEGER PRIMARY KEY AUTOINCREMENT`, `created_at`, `level` (`info|warn|error|success`), `type`, `entity_id`, `message`, `payload_json`.

*CU values are stored as REAL (4 decimals) internally in ledger queries or exact float rounded to 4 decimals; UI displays `tabular-nums` to 2 decimals.*

---

## 4. GPU Catalog & Rate Reference

| ID | Name | VRAM (GB) | Est. CU/hr | Tier |
|---|---|---:|---:|---|
| `T4` | NVIDIA T4 | 16 | 1.10 | Economy |
| `L4` | NVIDIA L4 | 24 | 1.60 | Balanced |
| `A100` | NVIDIA A100 | 40 | 7.50 | Fast |
| `G4` | RTX PRO 6000 (G4) | 96 | 10.00 | Flagship VRAM |
| `H100` | NVIDIA H100 | 80 | 12.50 | Flagship Speed |

Default tool proxy port map (Colab VM -> local tunnel port):
- `marimo`: local `COLAB_MARIMO_PORT` (default `18781`, 0 CU) -> `/marimo/`
- `llama`: remote `7860` -> local `18782` -> `/llama/`
- `comfy`: remote `8188` -> local `18783` -> `/comfy/`
- `files`: remote `8080` -> local `18784` -> `/files/`
- `webui`: remote `3000` -> local `18785` -> `/webui/`
- `tb`: remote `6006` -> local `18786` -> `/tb/`

---

## 5. REST, SSE & WebSocket API Contract (`/api/v1`)

All responses are JSON unless noted. Errors use:
```json
{ "error": { "code": "budget_exceeded", "message": "...", "details": {} }, "request_id": "..." }
```

### Public / Auth
- `GET  /api/v1/health/live` -> `{ "ok": true, "version": "1.0.0" }`
- `GET  /api/v1/health/ready` -> `{ "ok": true, "db": true, "provider": "mock|cli", "mock": bool, "auth_mode": "..." }`
- `GET  /api/v1/auth/me` -> `{ "id": "...", "roles": ["admin"], "mode": "none|token|forward_auth|plugin", "can_logout": bool }`
- `POST /api/v1/auth/login` -> (for `token` mode) `{ "token": "..." }` -> sets cookie, returns `{ "authenticated": true }`
- `POST /api/v1/auth/logout` -> clears cookie, returns `{ "ok": true }`

### Instant Overview & GPU Lifecycle
- `GET  /api/v1/state` (`?refresh=0|1`) -> **ALWAYS returns cached state in <30ms** (triggers non-blocking background refresh if stale):
  ```json
  {
    "user": { "id": "local", "roles": ["admin"], "mode": "none" },
    "mock_mode": true,
    "busy": false,
    "busy_action": "",
    "usage": {
      "balance": 2499.11,
      "rate_per_hour": 0.0,
      "active_assignments": 0,
      "daily_used": 0.0,
      "daily_cap": 100.0,
      "session_cap": 40.0,
      "estimated_cu_saved": 0.0,
      "stale": false,
      "updated_at": 1700000000000,
      "error": null
    },
    "active_session": null,
    "sessions": [],
    "accelerators": [ ... ],
    "juicer": { "lora_runs": 180, "video_clips": 249, "image_gens": 4500, "hours_by_gpu": { ... }, "recommended_gpu": "L4", "mode": "balanced" },
    "telemetry_history": [ { "ts": 1700000000000, "gpu_util": null, "vram_used_gb": null, "vram_total_gb": null, "temp_c": null, "power_w": null } ],
    "tunnel": { "alive": false, "session": null, "ports": { "marimo": true, "llama": false, "comfy": false, "webui": false, "files": false, "tb": false } },
    "watchdog": { "enabled": true, "idle_minutes": 45, "gpu_busy_pct": 5, "idle_seconds": 0, "veto_reason": null },
    "queue": { "pending": 0, "running": 0, "paused": false, "auto_stop_on_drain": true },
    "recipes": [ ... ],
    "logs": [ ... ]
  }
  ```
- `POST /api/v1/gpu/start` (requires `Idempotency-Key` header optional/recommended + `confirmed: true`):
  Body: `{ "accelerator": "L4", "session_name": "main", "high_mem": false, "auto_fallback": true, "fallback_chain": ["A100", "L4", "T4"], "cu_cap": 20.0, "confirmed": true }`
  Returns `202` `{ "ok": true, "session": {...}, "fallback_used": false, "requested_accelerator": "L4", "actual_accelerator": "L4" }`.
- `POST /api/v1/gpu/stop` -> `{ "session_id": "..." }` -> `202 { "ok": true, "session": {...} }`
- `POST /api/v1/gpu/stop-all` -> `{ "confirmed": true }` -> `202 { "ok": true, "stopped_count": int }`
- `GET  /api/v1/gpu/telemetry` -> `{ "session_id": ..., "samples": [...], "latest": {...} }`
- `POST /api/v1/tunnel/restart` -> `{ "session_name": "main" }` -> `{ "ok": true }`
- `POST /api/v1/exec` -> `{ "session_name": "main", "preset": "nvidia-smi|llama-log|comfy-log|webui-log|disk-usage" }` -> `{ "ok": true, "output": "..." }`

### High-Star Tool Launchpad (Recipes)
- `GET  /api/v1/recipes` (`?gpu=L4`) -> `{ "items": [ { id, name, stars, category, min_vram_gb, recommended_vram_gb, description_zh, description_en, proxy_path, port_key, requires_gpu, status, vram_fit, vram_reason_zh, vram_reason_en, install_eta_s } ] }`
- `POST /api/v1/recipes/{recipe_id}/launch` -> `{ "session_name": "main", "confirmed": true }` -> `202 { "ok": true, "recipe_id": "...", "status": "deploying" }`

### CU Juicer Overnight Batch Queue (`/api/v1/jobs`)
- `GET    /api/v1/jobs` -> `{ "items": [...], "paused": bool, "auto_stop_on_drain": bool, "estimated_total_cu": float }`
- `POST   /api/v1/jobs` -> `{ "name", "job_type", "accelerator_pref", "dataset_id"?, "priority"?, "max_retries"?, "estimated_cu"?, "payload": {...} }` -> `201 { "item": {...} }`
- `PATCH  /api/v1/jobs/{job_id}` -> `{ "priority"?, "name"?, "accelerator_pref"? }`
- `POST   /api/v1/jobs/{job_id}/cancel` -> `{ "ok": true, "item": {...} }`
- `POST   /api/v1/jobs/{job_id}/retry` -> `{ "ok": true, "item": {...} }`
- `DELETE /api/v1/jobs/{job_id}` -> `204`
- `POST   /api/v1/jobs/control` -> `{ "action": "pause|resume|drain_now|toggle_auto_stop", "auto_stop_on_drain"?: bool }`

### 0-CU AI Learning Studio & Visual Dataset Studio
- `POST /api/v1/learning/vram-estimate` -> `{ "params_b": 7, "quant": "nf4", "lora_rank": 16, "seq_len": 2048, "batch_size": 2, "mode": "lora|inference|full" }` -> breakdown (`weights_gb`, `kv_cache_gb`, `gradients_gb`, `optimizer_gb`, `activations_gb`, `total_gb`, `gpu_compat`: `[{id, status: "fits|tight|insufficient", headroom_gb}]`, `recommended_gpu`).
- `POST /api/v1/learning/lora-math` -> `{ "hidden_size": 3584, "num_layers": 28, "rank": 16, "alpha": 32, "target_modules": 4 }` -> `{ "base_params", "trainable_params", "reduction_pct", "adapter_mb", "scaling_factor" }`.
- `POST /api/v1/learning/cu-juicer` -> `{ "balance": 2499.11, "mode": "economy|balanced|fastest" }` -> outcome breakdown.
- `GET    /api/v1/datasets` -> `{ "items": [...] }`
- `POST   /api/v1/datasets` -> `{ "name", "format": "alpaca|sharegpt|jsonl", "content_text" }` -> `201 { "item": {...} }` (auto-validates line by line!)
- `PUT    /api/v1/datasets/{dataset_id}` -> update & re-validate
- `POST   /api/v1/datasets/validate` -> `{ "format", "content_text" }` -> `{ "valid": bool, "total_rows": int, "valid_rows": int, "errors": [{ "line": int, "message": str }] }`
- `GET    /api/v1/datasets/{dataset_id}/export` -> download `.jsonl`
- `DELETE /api/v1/datasets/{dataset_id}` -> `204`
- `POST   /api/v1/datasets/starter` -> seeds/returns a ready-to-train Alpaca sample dataset

### Analytics, Settings & SSE Stream
- `GET   /api/v1/analytics` -> `{ "summary": { total_cu_spent, total_sessions, completed_jobs, estimated_cu_saved, avg_cu_per_job }, "sessions": [...], "snapshots": [...], "by_accelerator": [...] }`
- `GET   /api/v1/analytics/export?format=csv|json` -> attachment download
- `GET   /api/v1/settings` -> `{ "revision": int, "watchdog_enabled": bool, "idle_minutes": int, "gpu_busy_pct": int, "daily_cu_cap": float|null, "session_cu_cap": float|null, "auto_fallback": bool, "fallback_chain": [...], "auto_stop_on_drain": bool, "juicer_mode": "economy|balanced|fastest", "theme": "dark|light", "language": "zh|en", "proxy_configured": bool, "auth_mode": str, "mock_mode": bool }`
- `PATCH /api/v1/settings` -> `{ "revision"?: int, ...partial }` -> updated settings
- `GET   /api/v1/events/stream` -> SSE (`id`, `event`, `data`, 15s keep-alive ping, `Last-Event-ID` replay)
- `GET   /api/v1/events?after=0&limit=100` -> `{ "items": [...] }`
