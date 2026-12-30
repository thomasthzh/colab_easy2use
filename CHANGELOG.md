# Changelog

All notable changes to `colab_easy2use` are documented in this file and grounded directly in git history.

## [2.2.0] - 2026-12-30

### Interactive Web Terminal, SSH / VS Code Remote-SSH & Session Files
- Added an authenticated per-session **Web Terminal** WebSocket endpoint with strict `Origin` validation, owner isolation, `RUNNING`-session gating, interactive command execution (`pwd`, `ls`, `nvidia-smi`, etc.), terminal `resize` frames, and clean teardown on `exit` or session revocation.
- Added read-only per-session **SSH & VS Code Remote-SSH** helper info returning properly escaped `ssh_command`, `ssh_config_snippet`, and `vscode_uri` with `COLAB_SSH_BASTION_HOST` / `COLAB_SSH_REMOTE_CLI_BIN` support and zero secret exposure.
- Added per-session **Files** upload, list, byte-exact download, and delete operations scoped under `/content`, with strict path-traversal / root-deletion rejection (`400`) and cross-owner isolation (`403`).

### Multi-Session Concurrency & Proxy Cookie Pinning
- Enabled concurrent multi-session GPU execution via `COLAB_MAX_CONCURRENT_SESSIONS` backed by `MultiSlotTunnelRegistry` assigning distinct loopback port slots per session.
- Exposed `version: "2.2.0"`, `active_sessions`, and `tunnels_by_session` in `GET /api/v1/state`, and added session-scoped `GET /api/v1/recipes?session_id=<id>` with owner authorization.
- Added per-tool proxy session pinning via `colab_tool_sid_<tool>` (`HttpOnly; SameSite=Lax`) cookie when `?session_id=<id>` is passed, with strict cross-owner denial (`403`).

### Reliability & Guarded Reconciliation
- Updated `CliColabProvider._build_env()` to default `COLAB_CLI_ASSIGN_RETRIES="0"` and `COLAB_CLI_RETRY_BACKOFF="2"` (honoring explicit environment overrides) so HTTP `503` capacity errors surface cleanly as `CapacityError` without hidden internal retries.
- Added guarded manual reconciliation for unidentified `CLEANUP_PENDING` sessions (without `provider_id`), verifying empty provider inventory before transitioning to `STOPPED` / `VERIFIED_ABSENT` (`cu_used = 0.0`, `stop_reason = "manual_reconcile_verified_absent"`) and logging an audit event while rejecting untracked active runtimes (`409 untracked_runtime_present`).

## [2.1.2] — Idle Stale-Lock Sync, Logout Principal Resolution, Admin Guard & Version SSOT

### Reliability & Security
- Scheduled a non-overlapping `8_000 ms` background HTTP `/api/v1/state` sync (with a single `4_000 ms` quick retry on transient failure) while SSE is open and `document.visibilityState === 'visible'` (cleared on close/unmount/hidden/auth-required and resumed on return), keeping `lastSuccessfulSyncAt` fresh inside `STALE_WARN_MS = 10_000` and `STALE_LOCK_PAID_START_MS = 30_000` without letting bare SSE heartbeats mutate staleness state (`BP-OPS-MAJ-04`).
- Added a compact accessible stale/locked indicator + one-click **Sync Now** button in `AppHeader` whenever `isStale` or `paidStartLockedByStaleness` activates.
- Resolved `request.state.principal` best-effort inside `POST /api/v1/auth/logout` via `backend.authenticate_http(request)` (suppressed on expired/invalid cookies so anonymous/expired logout still clears cookies cleanly) so auth plugins and active WS/SSE JTI teardown receive the real `principal` and `session_jti` despite `/api/v1/auth/logout` being in `CORE_PUBLIC_PATHS`.

### UX Polish, Hygiene & Single-Source-of-Truth Versioning
- Added a compact Admin-Only (`403`) notice card with a **Back to Cockpit** button when a non-admin visits `/admin` instead of rendering a blank `<main>`.
- Derived `MARIMO_EXPECTED_VERSION` (`services/tunnels.py`) and `MARIMO_LAB_VERSION` (`notebooks/marimo_asgi.py`) from `colab_easy2use.__version__` as the single source of truth.
- Removed personal GitHub URL reference from `README.md` for clean L2 hygiene.

## [2.1.1] — Live Reliability, Structured Logging, CI Determinism & Zero-Warning Suite

### Reliability & Diagnostics
- Upgraded background usage refresh and startup provider reconcile warning logs to include exception class name and fallback `repr(exc)`, eliminating blank warning lines on empty-message exceptions (`state.py`, `services/sessions.py`).
- Clarified subprocess-scoped `COLAB_PROXY` + headless `colab_file_keyring.FileKeyring` alignment for real `google-colab-cli 0.8.1` invocations without setting process-wide proxy variables.

### CI, Test Hygiene & Lockfile Determinism
- Pinned `uv 0.12.9` in GitHub Actions `lockfile-check` to eliminate `pycparser` marker drift between environments.
- Added `Pillow` to Track A hygiene/backend CI jobs and wired `static-dist` artifact download into backend unit jobs so RFC 9110 static negotiation & `HEAD /assets/design-tokens.css` tests run in full CI parity.
- Updated `Dockerfile` `python:3.12.9-slim-bookworm` base image pin to its current immutable Docker Hub manifest digest (`sha256:48a11b7ba705fd53bf15248d1f94d36c39549903c5d59edcfa2f3f84126e7b44`), restoring green 8/8 CI including BuildKit smoke builds (`INSTALL_COLAB_CLI=0` and `1`).
- Configured `asyncio_default_fixture_loop_scope = "function"` in `pyproject.toml` and migrated deprecated per-request `httpx` `cookies=` kwargs in `tests/test_stage5_regressions.py` to explicit `Cookie` headers for a clean zero-warning test suite.

## [2.1.0] — Production Hardening, Schema v3, 0-CU Learning Studio & Marimo Dual Labs

### Security, Auth, RFC 9110 Static & Reverse Proxy
- Split middleware into **3 tiers**: Anonymous Public (`/health/live`, `/health/ready`, exact static assets), Optional-Auth (`/health/protection` enforcing `admin OR direct loopback` with forwarding headers `X-Forwarded-For` / `X-Real-IP` / `Forwarded` / `Via` / `CF-Connecting-IP` denied `403`), and Mandatory-Auth with `403 csrf_origin_missing` on cookie writes.
- Added pure ASGI `SecurityHeadersMiddleware` (`nosniff`, `XFO: DENY`, `Referrer-Policy`, `Permissions-Policy`, zero-CDN `CSP`, HTTPS `HSTS`), `ApiJsonGzipMiddleware` (honoring `Accept-Encoding: gzip;q=0`), and full-chain recursive redaction (`observability/redact.py`).
- Implemented RFC 9110 static content negotiation (`Accept-Encoding` `q`-weights, `406` on all-`q=0`, weak/multi-list/`*` `If-None-Match` `304`, encoding-aware strong `ETag`, `Vary: Accept-Encoding`, and `404` on direct `.br`/`.gz` sidecars & dot-segment paths).
- Eliminated static loopback fallback in reverse proxy for unbound GPU tools (`503 tunnel_not_ready` / WS `1013`), added per-(session_id, generation) transport pools, explicit per-tool proxy timeouts (`connect=3s`, `pool=10s`, `write=120s`, `read=120/300/600s`, explicit SSE `read=None`), clean pre-header `504` (no `Retry-After`) vs `503`/`502` taxonomy, bounded body streaming (`<= 256 KiB` RAM), and bidirectional `colab_theme`/`colab_lang` cookie stripping.
- Enforced strict logout revocation (`500` on JTI persistence failure, zero default-true coercion) with `BroadcastChannel("colab_auth_channel")` cross-tab sync and JSON envelope `colab_auth_logout_ts`.
- Upgraded SSE stream to `12.0s` SSOT heartbeat (`SSE_HEARTBEAT_INTERVAL_S`) with immediate named `event: heartbeat`, monotonic string 12-hex `event_epoch`, and RFC 9113-compliant headers (omitting `Connection: keep-alive`).

### Compute Unit Safety, Schema v3, SQLite Lifecycle & Recovery
- Locked end-to-end **integer μCU** (`1 CU = 1,000,000 μCU`) across `POST /api/v1/gpu/quote`, compile, reserve, schedule, fingerprints, and idempotent replay (replay checked before `409 revision_conflict`).
- Added optional `COLAB_OWNER_FLOOR_CU` shared-account balance floor protecting owner headroom from non-admin starts while returning strictly redacted `shared_capacity_unavailable` (`"Shared compute capacity temporarily unavailable."`) with zero numeric leaks.
- Added persistent Emergency Stop-All lock surviving restarts & scheduler dispatch, with admin-only revision- & drain-checked unlock (`POST /api/v1/gpu/emergency-lock/clear`).
- Unified canonical **`StopOperation` DTO** across immediate stop, async `202`, operation polling, `stop-all`, and admin `terminate_owner` (`cleanup_pending_count: int | null`, never coerced to `0`).
- Implemented 3-loop Watchdog health metrics (`idle_guard`, `budget_guard`, `cleanup`) driving `/health/protection` (`503` when stale), strict `U >= Q` per-session cap vs `cap - G` aggregate caps, completion-time cleanup backoff, and paid-start gating.
- Upgraded to **Schema v3** (`legacy_usage_opening` anti-double-count with `v0 -> v3` migration & fail-closed residual guards, `operation_targets`, 5 partial unique indexes, 13-state batch queue), leak-proof `250 ms` L2 `acquire_write_barrier` with late `to_thread` reclamation, 60s background `PRAGMA wal_checkpoint(PASSIVE)` (zero routine shutdown `TRUNCATE`), and crash-consistent restore transaction log (`PREPARED -> ... -> COMMITTED`).
- Added 3-state `fallback_chain` semantics (`null` / `[]` / list), isolated `serve --mock` DB paths, and split `playwright`+`Pillow` into the optional `e2e` dependency extra (`uv sync --frozen --extra dev --extra e2e`) with BuildKit-only production `Dockerfile`.

### 0-CU Learning Studio, Marimo Dual Labs, Visual System & QA
- Added read-only **Marimo `0.26.1` dual-lab ASGI launcher** (`notebooks/marimo_asgi.py`, `include_code=False`, explicit `/marimo/lora` & `/marimo/diffusion` mounts, strict `Origin` allowlist, Cookie scrubbing, dynamic `/marimo/healthz`, and unified workbench math engine).
- Verified **58 cross-language Golden Math scenarios** (`tests/fixtures/golden_math_v2.json`), all 127 heterogeneous LoRA module subsets, and 6 key Marimo math checks.
- Standardized **Solid-Cut C-E Core** BrandMark (`size >= 32px` halo gating, PNG-first `/favicon-32.png`, single mutable `<meta name="theme-color" id="lab-theme-color">`), Cookie-First `colab_theme`/`colab_lang` precedence, Light live/active `>= 5.0:1` WCAG contrast (`48/48 >= 4.5:1`), formal Vite manifest-closure bundle budgets, 4-slot admin / 3-slot user `BottomDock`, `48px` 2-row `LiveBillingBar`, and `:root --shell-bottom` `TerminalDrawer` clamp across `320×568..1440×900` + `844×390`.
- Added mock-only release visual kit (`scripts/capture_release_visuals.py` -> `docs/assets/`) and automated Brotli `.br`, PNG metadata, SVG payload, and favicon alpha hygiene gates.

## [1.0.x] — Post-v1.0.0 Dataset OCC & Editor Reconciliation Fixes

- Hardened dataset editing with server-side optimistic concurrency control (`expected_revision`) and closed delayed-confirm / unmounted-GET / remount reconciliation races across Learn Studio dataset editors (`53eccb3..e32480e`).

## [1.0.0] — Initial Full-Stack Release (`59e2284`)

- Initial public release of `colab_easy2use` — full-stack Google Colab compute-unit workbench, 0-CU AI Learning Studio, overnight batch queue, loopback reverse proxy, and pluggable auth control plane.
