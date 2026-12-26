# `colab_easy2use` — Canonical Architecture & API Contract (v2.1)

> Authoritative open-source (MIT) architecture and API contract for `colab_easy2use v2.1`.
> All backend, frontend, test, and QA suites adhere strictly to this specification.

---

## 1. Core Design Invariants (Non-Negotiable)

1. **Zero secrets or personal data in repo**: No hardcoded auth/QR logic, no personal domains/IPs/usernames, no OAuth tokens/keys/cookies. All exceptions and logs pass through recursive `observability/redact.py`.
2. **Three-Tier Auth & Security Headers**:
   - **Anonymous Public**: `GET /health/live` (zero I/O, returns `{"ok": true}`), `GET /health/ready` (bounded DB probe), exact static assets (`/assets/design-tokens.css`, `/assets/lab-primitives.css`, `/favicon.svg`, `/favicon-32.png`), plus login/logout/compat routes.
   - **Optional-Auth**: `GET /health/protection` parses Principal first without rejecting anonymous callers, then enforces `principal.is_admin() OR direct_loopback` (rejecting XFF/X-Real-IP spoofing; external non-admin gets `403`).
   - **Mandatory-Auth**: All other `/api/v1/*` routes (`none | token | forward_auth | plugin` v2.0). Cookie-authenticated writes missing all of `Origin`/`Sec-Fetch-Site`/`Referer` return `403 csrf_origin_missing` (explicit Bearer exempt). WebSocket auth runs **before** `accept()` (`4401`/`4403`).
   - Pure ASGI `SecurityHeadersMiddleware` emits `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, zero-CDN `CSP`, and HTTPS `HSTS`.
3. **End-to-End Integer μCU & Zero Auto-Start**:
   - Startup reconciles existing provider state only; paid starts require `confirmed: true` and a healthy 3-loop Watchdog gate (`accept_paid_starts == true`).
   - `POST /api/v1/gpu/quote`, compile, reserve, schedule, idempotency fingerprints, and replay compute in exact integer `microCU` (`1 CU = 1,000,000 μCU`) using a single `stop_buffer_seconds` config (default `90s`). Idempotent replay check runs **before** revision mismatch (`409 revision_conflict`) inside `BEGIN IMMEDIATE`.
4. **Canonical `StopOperation` Truthfulness**:
   - Immediate stop, async `202` stop, `GET /api/v1/operations/{id}`, `stop-all`, and admin `terminate_owner` share the exact `StopOperation` DTO (`operation_id`, `op_type`, `status`, `all_confirmed_stopped`, `billing_may_continue`, `cleanup_pending_count: int | null`, `updated_at_ms`). Unknown counts remain `null` (never coerced to `0`).
5. **3-State `fallback_chain` & Mode A/B**:
   - `fallback_chain: null` -> server default policy; `fallback_chain: []` -> explicitly reject all fallback GPUs; `fallback_chain: [...]` -> validated candidate list; `auto_fallback: false` disables substitution.
   - Mode A enforces `r_{i+1} <= r_i <= r_confirmed`; Mode B requires explicit `max_rate_per_hour` cap. `allocation_outcome_unknown` takes priority over `503`; `401/403` and config errors perform `0` retries.
6. **Reverse-Proxy Safety & Cookie Isolation**:
   - GPU-dependent tools (`requires_gpu == True`) with `binding is None` fail closed (`503 tunnel_not_ready` / WS `1013`) even for admins — zero static loopback fallback.
   - HTTP & WS proxies strip `colab_theme` and `colab_lang` bidirectionally (`Cookie` & `Set-Cookie`), stream >1 MiB bodies bounded (`<= 256 KiB` RAM), and honor `colab_theme` on 503 offline HTML.
7. **Cookie-First Prefs & Cross-Tab Logout + SSE `event_epoch`**:
   - Theme/language precedence: `Cookie > localStorage > light/zh` across SPA and standalone portals.
   - Logout requires strict `session_revoked === true` (JTI persistence failure returns `500`, zero default-true coercion) and broadcasts `{ type: "signed_out", ts, redirect_url }` on `BroadcastChannel("colab_auth_channel")` + `localStorage` fallback.
   - SSE stream and state snapshots carry monotonic `event_epoch`; epoch change triggers `resync_required` and cursor reset.
8. **Zero External CDN & Deterministic Mock Mode (`COLAB_MOCK_MODE=1`)**:
   - `serve --mock` forces an isolated mock DB path (rejecting prod DB collision) and blocks live SMTP mailers.

---

## 2. Package Layout

```text
colab_easy2use/
├── backend/colab_easy2use/
│   ├── main.py              # FastAPI app factory, SecurityHeadersMiddleware, ETag/Vary, SPA fallback
│   ├── cli.py               # `colab-easy2use serve` & `ops` CLI entry point
│   ├── config.py            # Env-driven Settings dataclass & fail-closed validators
│   ├── state.py             # Shared AppState, AsyncExitStack lifecycle, restore-log boot blocker
│   ├── observability/
│   │   └── redact.py        # Recursive secret/path/traceback redaction
│   ├── ops/
│   │   └── backup.py        # L1/L2 online backup, offline participant discovery, restore tx log
│   ├── db/
│   │   ├── database.py      # aiosqlite WAL connection + v1->v2->v3 migration state graph
│   │   ├── schema.sql       # Canonical Schema v3 (user_version=3, legacy_usage_opening, operation_targets)
│   │   └── repositories.py  # Typed CRUD, OCC revisions & microCU ledger queries
│   ├── auth/                # base, middleware (3-tier + CSRF), authz, none, token, forward_auth, plugin
│   ├── providers/           # base, cli (google-colab-cli 0.8.1+), mock
│   ├── services/            # events, juicer, forecast, budget, allocation_policy, tunnels, telemetry,
│   │                        # watchdog (3-loop), recipes, sessions, scheduler, datasets, notifications
│   ├── proxy/               # http (bounded streaming + cookie strip), websocket (pre-accept auth)
│   ├── api/                 # schemas, health, overview, sessions, operations, admin, quotas, recipes,
│   │                        # jobs, datasets, learning, analytics, settings, events, proxy
│   └── static_dist/         # Built frontend SPA (sole writer: frontend build)
├── frontend/                # Vite + React 19 + TS + Tailwind v4 + Vitest
├── recipes/                 # Remote bootstrap scripts for Colab VMs
├── notebooks/               # Local 0-CU Marimo learning notebooks
├── tests/                   # pytest unit/security/CU/fault/58-Golden-Math + Playwright Chrome E2E
└── docs/                    # ARCHITECTURE.md, AUTH_PLUGIN.md, RUNBOOK.md
```

---

## 3. SQLite Schema v3 (`WAL`, `foreign_keys=ON`, `busy_timeout=5000`, `user_version=3`)

Key additions & invariants in Schema v3:
- **Migration State Graph**: `empty -> v3`, `v0/v1 -> v2 -> v3`, `v2 -> v3`, `v3 -> read-only verify`, `future (>3) -> reject write`, `unknown -> halt with diag`. `v0 -> v3` enforces uniform `(provider_scope, session_id)` joins and fails closed on partial/over-coverage legacy spend residuals.
- **SQLite Runtime & Backup Concurrency**: 60s background `PRAGMA wal_checkpoint(PASSIVE)` (zero routine `TRUNCATE` on normal runtime shutdown; `TRUNCATE` reserved for drained offline maintenance). Coordinated L2 backups use a unified `250 ms` `acquire_write_barrier` with strict non-null `holder_epoch` ownership and cancellation-safe late connection reclamation.
- **`legacy_usage_opening`**: immutable opening-balance table freezing pre-v3 balances without double-counting snapshots or rewriting historical timestamps.
- **`operation_targets`**: tracks per-session targets for multi-session `stop_all` and admin `terminate_owner` operations so `cleanup_pending_count` is exact (`int | null`, never coerced to `0`).
- **5 Partial Unique Indexes** verified before migration commit: `uq_sessions_owner_req`, `uq_batch_jobs_owner_req`, `uq_active_provider_identity`, `uq_single_running_job_per_session`, `uq_owner_active_name`.
- **13 Persisted Queue States**: `QUEUED | WAITING_GPU | RUNNING | CANCELLING | BLOCKED_QUOTA | RECOVERING | VERIFYING_ARTIFACT | RETRYABLE | RECOVERY_PENDING | SUCCEEDED | FAILED | CANCELLED | PAUSED`.
- **Persistent Restore Transaction Log**: `PREPARED -> ALL_STAGED_AND_VERIFIED -> SWAPPING -> ALL_SWAPPED -> POSTCHECKED -> COMMITTED` with exclusive maintenance lock and startup boot blocker.

---

## 4. GPU Catalog & Rate Reference

| ID | Name | Nominal VRAM (GB) | Usable VRAM (GiB) | Est. CU/h | FP16 TFLOPS | BF16 | FP8 | Default Idle (min) | Tier |
|---|---|---:|---:|---:|---:|:---:|:---:|---:|---|
| `T4` | NVIDIA T4 | 16 | 15.0 | 1.10 | 65.0 | No (`sm_75`) | No | 15 | Economy |
| `L4` | NVIDIA L4 | 24 | 22.5 | 1.60 | 121.0 | Yes (`sm_89`) | Yes | 15 | Balanced |
| `A100` | NVIDIA A100 | 40 | 39.0 | 7.50 | 312.0 | Yes (`sm_80`) | No | 10 | Fast |
| `G4` | RTX PRO 6000 (G4) | 96 | 94.5 | 10.00 | `null` | Yes (`sm_120`) | Yes | 10 | Flagship VRAM |
| `H100` | NVIDIA H100 | 80 | 79.0 | 12.50 | 989.0 | Yes (`sm_90`) | Yes | 10 | Flagship Speed |

---

## 5. REST, SSE & WebSocket API Contract (`/api/v1`)

Unified error envelope across all endpoints:
```json
{
  "error": {
    "code": "budget_exceeded",
    "message": "...",
    "diag_code": "quota_exceeded",
    "billing_impact": "none",
    "remediation": "..."
  },
  "request_id": "..."
}
```

### Health & Auth
- `GET  /health/live` -> `{"ok": true}` (public, zero I/O)
- `GET  /health/ready` -> `{"ok": true, "status": "ready"}` or `503` (public DB probe)
- `GET  /health/protection` -> Optional-Auth (`admin OR direct_loopback`), 3-loop Watchdog status (`200` / `503` / `403`)
- `GET  /api/v1/auth/me` -> `{ id, display_name, roles, mode, can_logout, admin_url, pending_admin_count }`
- `POST /api/v1/auth/login` -> `{ token }` -> signed `HttpOnly; SameSite=Lax` cookie
- `POST /api/v1/auth/logout` -> strict `LogoutResult` (`session_revoked: true`; returns `500` if JTI revocation persistence fails)

### Quoting, GPU Lifecycle & Operations
- `POST /api/v1/gpu/quote` -> 0-CU integer μCU quote (`stop_buffer_seconds`, `run_budget_uc`, `stop_buffer_uc`, `total_reserved_uc`, `expected_access_epoch`, `expected_quota_revision`, `quote_expires_at_ms`, `candidate_chain`)
- `POST /api/v1/gpu/start` -> `Idempotency-Key` + `confirmed: true` + preconditions -> `202`
- `POST /api/v1/gpu/stop` -> optional `{ session_id, expected_generation }` (returns `409 revision_conflict` when `expected_generation` is supplied and mismatched) + optional `Idempotency-Key` -> `202` `StopOperation`
- `POST /api/v1/gpu/stop-all` -> `{ confirmed: true }` -> `202` `StopOperation` + engages persistent Emergency Stop-All lock (`emergency_stop_locked=true`, increments `lock_revision`) surviving restarts & blocking scheduler dispatch
- `POST /api/v1/gpu/emergency-lock/clear` -> admin-only `{ expected_lock_revision }` transactional unlock gated on matching revision (`409 lock_revision_conflict`) and verified drain (0 active managed sessions, 0 pending ops, 0 live non-quarantined runtimes -> else `409 drain_not_verified`)
- `GET  /api/v1/operations/{id}` -> canonical `StopOperation` DTO
- `POST /api/v1/sessions/{id}/tunnel/reconnect` -> reconnect tunnel from `DEGRADED` without stopping billing

### 0-CU Compiler, Marimo Dual Labs, Queue, Datasets & Admin
- `POST /api/v1/recipes/compile` -> 0-CU compiler returning `task_type`, `job_type: str | null`, `queue_eligible: bool`, `blocking_reason: str | null`, `vram_estimate`, `lora`, `launch_quote`, `llama_factory_yaml`, `comfy_preset`, `job_payload`, and per-lab `marimo_query` (`/marimo/lora/?...` or `/marimo/diffusion/?...`)
- `GET/POST/PATCH/DELETE /api/v1/jobs`, `POST /api/v1/jobs/{id}/{cancel,retry}`, `GET /api/v1/jobs/{id}/logs?after=`
- `GET/POST/PUT/DELETE /api/v1/datasets` (idempotency on create, `expected_revision` OCC on mutation)
- `GET /api/v1/admin/{overview,fleet,quotas,ledger}` (paginated `limit/offset/total`; `/admin/overview` & `/admin/fleet` expose admin-only `owner_floor_cu` & `shared_protection`), `PATCH /api/v1/admin/quotas/{owner}` (OCC), `POST /api/v1/admin/owners/{owner}/terminate` (atomic freeze + `StopOperation`)
- `GET /api/v1/events/stream` -> SSE with string 12-hex `event_epoch`, `resync_required`, `12s` heartbeat (`SSE_HEARTBEAT_INTERVAL_S = 12.0` with immediate initial named `event: heartbeat`), and `Last-Event-ID` replay (omitting RFC 9113-illegal `Connection: keep-alive`)
