# `colab_easy2use` v2.1 Operations Runbook

> Zero-guesswork operational procedures for 3-tier health probes, 3-loop Watchdog protection, L1/L2 online backups, crash-consistent dual-DB restore, Schema v3 upgrades, and rollback.
> Always keep `COLAB_MOCK_MODE=1` during dry-runs and staging drills (**0 real GPU / 0 real CU**).

---

## 1. Three-Tier Health Probes & Zero-CU Doctor

| Probe | Auth Tier | Expected Response | Purpose |
| :--- | :--- | :--- | :--- |
| `GET /health/live` | Anonymous Public | `200 {"ok": true}` (`<20ms`, zero I/O; allowed on `tool_origin`) | Process liveness |
| `GET /health/ready` | Anonymous Public | `200 {"ok": true, "status": "ready"}` or `503` | Bounded DB probe (`SELECT 1 FROM sqlite_schema LIMIT 1`) |
| `GET /health/protection` | **Optional-Auth** (`admin` OR direct loopback; XFF/X-Real-IP rejected; external non-admin -> `403`) | `200` (`ok: true, accept_paid_starts: true`) ONLY when `deployment_role == "active"`, not stopping all, AND all 3 Watchdog loops (`idle_guard`, `budget_guard`, `cleanup`) completed within `stale_after_ms`; otherwise **`503`** (`accept_paid_starts: false`) | CU protection plane & paid-start gate |

Each Watchdog loop exposes `last_successful_completion_mono`, `last_attempt_mono`, `expected_interval_ms`, `stale_after_ms`, `consecutive_failures`, and `last_duration_ms`. `preview` mode reports non-payable status distinctly from a runtime fault.

Run CLI diagnostics at any time (0 CU):
```bash
colab-easy2use ops doctor --json
```

---

## 2. Canonical 10-Code CLI Diagnostic Matrix

All upstream provider/CLI errors are redacted via `observability/redact.py` (zero raw `stderr`, tokens, or host paths) and mapped into the unified error envelope `{ error: { code, message, diag_code, billing_impact, remediation }, request_id }`:

| `diag_code` | HTTP | `billing_impact` | Operator Remediation |
| :--- | :---: | :--- | :--- |
| `auth_error` | `401`/`403` | `none` | Never auto-retried. Refresh OAuth credentials (`colab logout` then `colab usage` / verify keyring backend). |
| `capacity_exhausted` | `503` | `reserved_released` | Accelerator temporarily out of capacity. Retry later, allow Mode A non-escalating fallback (`r_{i+1} <= r_i`), or confirm Mode B explicit `max_rate_per_hour`. |
| `provider_unavailable` | `429`/`502` | `no_change` or `billing_may_continue` | Respect backoff cooldown; if raised during stop (`CLEANUP_PENDING`), billing may still accrue — inspect active runtimes and re-run stop. |
| `allocation_outcome_unknown` | `504` | `uncertain_allocation` | **Highest priority over 503.** Do NOT blindly retry. Refresh state / run `colab sessions` to verify whether a runtime was created. |
| `quota_exceeded` | `403`/`409` | `none` | Personal windowed `H(u)` or workspace CU cap reached (including `stop_buffer_seconds` risk buffer). Reduce duration/cap or adjust quota. |
| `config_error` | `400` | `none` | Fix invalid CLI/env configuration (`COLAB_AUTH_MODE`, `COLAB_SESSION_SECRET`, `COLAB_PUBLIC_ORIGIN`, or missing `colab` binary). |
| `not_found` | `404` | `no_change` | Target runtime/session/job no longer exists. Refresh `/api/v1/state` to resync inventory. |
| `malformed_usage` | `502` | `no_change` | Strict Decimal parser rejected malformed `colab usage` output. Verify `google-colab-cli` (`0.8.1+`) manually. |
| `malformed_inventory` | `502` | `billing_may_continue` | Fail-closed inventory rejection (`INVENTORY_UNKNOWN`). Never treat as empty; inspect runtimes manually before clearing `CLEANUP_PENDING`. |
| `timeout_error` | `504` | `no_change` | Non-allocate command timed out and process tree was terminated. Check outbound proxy/network and retry. |

---

## 3. Canonical `StopOperation` & `CLEANUP_PENDING`

- `POST /api/v1/gpu/stop` accepts optional `session_id` (falling back to `session_name`), optional `expected_generation` (returning `409 revision_conflict` when supplied and mismatched), and optional `Idempotency-Key`.
- Immediate stop, async `202` stop, `GET /api/v1/operations/{id}`, `stop-all`, and admin `terminate_owner` all return the canonical `StopOperation` DTO:
  `{ operation_id, op_type, status, all_confirmed_stopped, billing_may_continue, cleanup_pending_count, updated_at_ms }` (`cleanup_pending_count` is `null` when unknown — never coerced to `0`).
- Billing is confirmed stopped **ONLY** when `status == "VERIFIED_STOPPED" && all_confirmed_stopped == true && billing_may_continue == false && cleanup_pending_count == 0`.
- `CLEANUP_PENDING` indicates upstream release is unconfirmed; Cleanup Reconciler retries automatically with completion-time bounded backoff (`3s -> 5/15/30/60/120s`) and emits `cleanup_pending_alert` / `cleanup_recovered` notifications.
- **Persistent Emergency Stop-All Lock**: `POST /api/v1/gpu/stop-all` persists `emergency_stop_locked=true` in SQLite so process restarts and the batch scheduler remain locked. After confirming full drain (`drain_verified=true` in `/api/v1/state` or `/api/v1/admin/fleet`), an administrator unlocks explicitly via `POST /api/v1/gpu/emergency-lock/clear` with `{ "expected_lock_revision": <rev> }`.
- **Shared Account Owner Floor (`COLAB_OWNER_FLOOR_CU`)**: When configured, non-admin quote/start/watchdog checks reserve `owner_floor_cu` for admin use and fail closed with redacted `shared_capacity_unavailable` (zero numeric balance/floor leakage to non-admins).
- **SQLite WAL & Graceful Shutdown**: Normal runtime runs a 60s background `PRAGMA wal_checkpoint(PASSIVE)` and **never** executes `PRAGMA wal_checkpoint(TRUNCATE)` on shutdown (`TimeoutStopSec=15s`, Uvicorn `--timeout-graceful-shutdown 2`). Reserve `TRUNCATE` strictly for drained offline maintenance.
- **Read-Only Marimo Dual Labs (`marimo==0.26.1`)**: Run `python notebooks/marimo_asgi.py` on loopback `127.0.0.1:18781` (never `marimo edit`); verify readiness via `GET http://127.0.0.1:18781/marimo/healthz`.

---

## 4. Online Backup, Offline Participant Discovery & Crash-Consistent Restore (`L1` / `L2`)

All backups use SQLite's Online Backup API (`sqlite3.Connection.backup`) + relative manifest paths + SHA-256 + `PRAGMA integrity_check` + `PRAGMA foreign_key_check`. Never copy a live WAL database with `cp`.

- **Participants**: Core DB = `"workbench"`. In `COLAB_AUTH_MODE=plugin`, the core server discovers external offline backup participants (e.g. `"members"`) via the public plugin backup-participant interface without starting mail/scheduler/login services. `backup --level L2`, `verify-backup`, and `restore` fail closed if required participants are missing.
- **Persistent Restore Transaction Log**:
  1. Acquire exclusive maintenance lock across all target DBs.
  2. Verify manifest `COMPLETE`, matching epoch, SHA-256, sizes, and `PRAGMA user_version` compatibility.
  3. Advance persistent restore state log: `PREPARED -> ALL_STAGED_AND_VERIFIED -> SWAPPING -> ALL_SWAPPED -> POSTCHECKED -> COMMITTED`.
  4. Assign one coordinated recovery epoch across all participants.
  5. **Startup Blocker**: Any unfinished restore log on boot blocks normal app startup, paid scheduling, and mail delivery until reconciled or rolled back.

```bash
# L1 periodic online backup
colab-easy2use ops backup --level L1 --out-dir /var/backups/colab-easy2use

# L2 coordinated pre-upgrade snapshot (workbench + plugin participants)
colab-easy2use ops backup --level L2 --out-dir /var/backups/colab-easy2use

# Verify manifest SHA-256, integrity_check, and foreign_key_check
colab-easy2use ops verify-backup /var/backups/colab-easy2use/L2_<epoch>/manifest.json

# Crash-consistent restore (exclusive lock, removes stale -wal/-shm, unified recovery epoch)
colab-easy2use ops restore /var/backups/colab-easy2use/L2_<epoch>/manifest.json
```

---

## 5. Schema v3 Upgrade (`v2 -> v3`) & Rollback Checklist

### Upgrade Procedure
1. **Drain active GPUs**: Confirm no active `RUNNING`/`STARTING`/`CLEANUP_PENDING` sessions in `/api/v1/admin/fleet`.
2. **Take a verified L2 checkpoint backup** (including all plugin participants).
3. **Dry-run in `preview` role (0 real GPU)**: Boot with `COLAB_DEPLOYMENT_ROLE=preview COLAB_MOCK_MODE=1` against a copy of the database to verify Schema v3 migration (`empty->v3`, `v1->v2->v3`, or `v2->v3`) completes with `PRAGMA user_version == 3`, `legacy_usage_opening` frozen without double-counting, all 5 partial unique indexes intact, `integrity_check == ok`, and `foreign_key_check == []`.
4. **Promote `active` controller** and verify `/health/live` (`200`), `/health/ready` (`200`), `/health/protection` (`200`, `accept_paid_starts: true`), and `colab-easy2use ops doctor --json`.

### Rollback Procedure (`v3 -> restore v2`)
- Schema v3 rejects future `user_version > 3` fail-closed and halts on unknown schema states.
- To roll back to v2: stop the v3 controller, run `colab-easy2use ops restore <pre-upgrade-L2-manifest.json>`, re-launch the v2 binary, and verify `/health/ready` returns `200`.

---

## 6. Docker Non-Root UID `10001` Host Bind-Mount Permissions

The production container runs strictly as non-root user `colabuser` (UID `10001`, GID `10001`). For host bind mounts:
```bash
mkdir -p /srv/colab-easy2use/{data,colab-cli,xdg-data,ssh}
chown -R 10001:10001 /srv/colab-easy2use
chmod 700 /srv/colab-easy2use/{colab-cli,xdg-data,ssh}
```
