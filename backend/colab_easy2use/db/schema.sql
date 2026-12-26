-- Canonical SQLite Schema v3 for colab_easy2use (WAL + foreign_keys=ON + busy_timeout=5000)
-- Note: Avoid semicolons inside comments so both executescript() and statement-split loaders succeed.

CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at_ms INTEGER NOT NULL,
    checksum TEXT NOT NULL
);

-- Pure compute policy projection table (compute_policy_projection / user_quotas)
-- Stores ZERO mutable balance or usage copies. Monetary values use integer microCU (1 CU = 1_000_000 microCU).
CREATE TABLE IF NOT EXISTS user_quotas (
    owner TEXT PRIMARY KEY,
    compute_enabled INTEGER NOT NULL DEFAULT 0 CHECK (compute_enabled IN (0, 1)),
    plan_name TEXT NOT NULL DEFAULT 'learner',
    daily_cu_cap_uc INTEGER CHECK (daily_cu_cap_uc IS NULL OR daily_cu_cap_uc >= 0),
    period_cu_cap_uc INTEGER CHECK (period_cu_cap_uc IS NULL OR period_cu_cap_uc >= 0),
    session_cu_cap_uc INTEGER CHECK (session_cu_cap_uc IS NULL OR session_cu_cap_uc >= 0),
    max_concurrent_sessions INTEGER NOT NULL DEFAULT 1 CHECK (max_concurrent_sessions >= 0),
    max_idle_minutes INTEGER CHECK (max_idle_minutes IS NULL OR max_idle_minutes >= 1),
    max_runtime_minutes INTEGER CHECK (max_runtime_minutes IS NULL OR max_runtime_minutes >= 1),
    expires_at_ms INTEGER,
    access_epoch INTEGER NOT NULL DEFAULT 1 CHECK (access_epoch >= 1),
    source_revision INTEGER NOT NULL DEFAULT 1 CHECK (source_revision >= 1),
    policy_payload_hash TEXT NOT NULL DEFAULT '',
    revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
    policy_source TEXT NOT NULL DEFAULT 'core' CHECK (policy_source IN ('core', 'plugin')),
    updated_by TEXT NOT NULL DEFAULT 'system',
    updated_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS user_quota_accelerators (
    owner TEXT NOT NULL REFERENCES user_quotas(owner) ON DELETE CASCADE,
    accelerator TEXT NOT NULL,
    PRIMARY KEY (owner, accelerator)
);

CREATE TABLE IF NOT EXISTS quota_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    before_json TEXT,
    after_json TEXT,
    reason TEXT,
    created_at_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_quota_audit_owner_ts
    ON quota_audit_log(owner, created_at_ms DESC);

-- Legacy principal identifier mapping for atomic ledger re-attribution to opaque principal IDs
CREATE TABLE IF NOT EXISTS principal_aliases (
    legacy_id TEXT PRIMARY KEY,
    principal_id TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_principal_aliases_principal_id
    ON principal_aliases(principal_id);

-- Content-addressed immutable dataset snapshots bound by batch_jobs at enqueue time
CREATE TABLE IF NOT EXISTS dataset_snapshots (
    sha256 TEXT PRIMARY KEY,
    content_text TEXT NOT NULL,
    line_count INTEGER NOT NULL DEFAULT 0 CHECK (line_count >= 0),
    byte_size INTEGER NOT NULL DEFAULT 0 CHECK (byte_size >= 0),
    created_at_ms INTEGER NOT NULL
);

-- Core durable outbox decoupling core revoke/notification tasks from external plugin stores
CREATE TABLE IF NOT EXISTS core_outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    owner TEXT NOT NULL,
    dedupe_key TEXT NOT NULL UNIQUE,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'IN_FLIGHT', 'DONE', 'DEAD')),
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    next_attempt_at_ms INTEGER NOT NULL,
    lease_until_ms INTEGER,
    last_error_code TEXT,
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_core_outbox_dispatch
    ON core_outbox(status, next_attempt_at_ms ASC);

-- Canonical asynchronous operation resources (202 Accepted + GET /api/v1/operations/{id})
CREATE TABLE IF NOT EXISTS operations (
    id TEXT PRIMARY KEY,
    provider_scope TEXT NOT NULL,
    owner TEXT NOT NULL,
    op_type TEXT NOT NULL CHECK (op_type IN ('start', 'stop', 'stop_all', 'revoke_owner')),
    target_session_id TEXT,
    status TEXT NOT NULL CHECK (
        status IN ('PENDING', 'VERIFIED_STARTED', 'VERIFIED_STOPPED', 'CLEANUP_PENDING', 'FAILED')
    ),
    access_revoked INTEGER NOT NULL DEFAULT 0 CHECK (access_revoked IN (0, 1)),
    all_confirmed_stopped INTEGER NOT NULL DEFAULT 0 CHECK (all_confirmed_stopped IN (0, 1)),
    billing_may_continue INTEGER NOT NULL DEFAULT 0 CHECK (billing_may_continue IN (0, 1)),
    result_json TEXT NOT NULL DEFAULT '{}',
    error_code TEXT,
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_operations_owner_created
    ON operations(provider_scope, owner, created_at_ms DESC);
CREATE INDEX IF NOT EXISTS idx_operations_target_session
    ON operations(target_session_id);

-- Multi-session target tracking for stop_all / revoke_owner operations (BE-09 / BE-11)
CREATE TABLE IF NOT EXISTS operation_targets (
    operation_id TEXT NOT NULL REFERENCES operations(id) ON DELETE CASCADE,
    session_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING' CHECK (
        status IN ('PENDING', 'VERIFIED_STOPPED', 'CLEANUP_PENDING', 'FAILED')
    ),
    updated_at_ms INTEGER NOT NULL,
    PRIMARY KEY (operation_id, session_id)
);

CREATE INDEX IF NOT EXISTS idx_operation_targets_session
    ON operation_targets(session_id);

-- Immutable pre-v3 opening-balance ledger freeze (BE-12 anti-double-count boundary)
CREATE TABLE IF NOT EXISTS legacy_usage_opening (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner TEXT NOT NULL,
    provider_scope TEXT NOT NULL,
    session_id TEXT,
    recorded_at_ms INTEGER NOT NULL,
    consumed_cu REAL NOT NULL CHECK (consumed_cu >= 0),
    consumed_uc INTEGER NOT NULL CHECK (consumed_uc >= 0),
    external_unmanaged INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'legacy_opening',
    UNIQUE(provider_scope, session_id)
);

CREATE INDEX IF NOT EXISTS idx_legacy_usage_opening_scope_owner
    ON legacy_usage_opening(provider_scope, owner, recorded_at_ms DESC);

-- Sessions ledger (global request_key UNIQUE removed in favor of per-scope per-owner uq_sessions_owner_req)
CREATE TABLE IF NOT EXISTS sessions_ledger (
    id TEXT PRIMARY KEY,
    provider_id TEXT,
    provider_scope TEXT NOT NULL DEFAULT 'mock',
    owner TEXT NOT NULL DEFAULT 'local',
    billing_owner TEXT,
    name TEXT NOT NULL,
    accelerator TEXT NOT NULL,
    high_mem INTEGER NOT NULL DEFAULT 0,
    min_vram_gb INTEGER NOT NULL DEFAULT 0,
    require_bf16 INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK (
        status IN ('STARTING', 'RUNNING', 'STOPPING', 'STOPPED', 'CLEANUP_PENDING', 'ERROR')
    ),
    allocation_phase TEXT NOT NULL DEFAULT 'IDENTIFIED' CHECK (
        allocation_phase IN ('RESERVED', 'DISPATCHED', 'IDENTIFIED', 'VERIFIED_ABSENT')
    ),
    created_at INTEGER NOT NULL,
    started_at INTEGER,
    stopped_at INTEGER,
    stop_decided_at_ms INTEGER,
    stop_requested_at_ms INTEGER,
    release_verified_at_ms INTEGER,
    last_activity_at INTEGER,
    last_gpu_busy_at INTEGER,
    last_probe_at INTEGER,
    last_accounted_at INTEGER,
    idle_reset_at INTEGER,
    probe_generation INTEGER NOT NULL DEFAULT 0,
    external_unmanaged INTEGER NOT NULL DEFAULT 0,
    shared_worker INTEGER NOT NULL DEFAULT 0,
    allow_scheduler INTEGER NOT NULL DEFAULT 0,
    drain_owned INTEGER NOT NULL DEFAULT 0,
    gpu_util REAL,
    vram_used_mb REAL,
    vram_total_mb REAL,
    temp_c REAL,
    power_w REAL,
    idle_since INTEGER,
    cu_used REAL NOT NULL DEFAULT 0.0,
    cu_cap REAL,
    stop_buffer_uc INTEGER NOT NULL DEFAULT 0 CHECK (stop_buffer_uc >= 0),
    rate_per_hour REAL NOT NULL DEFAULT 0.0,
    stop_reason TEXT,
    request_key TEXT,
    request_fingerprint TEXT,
    access_epoch INTEGER NOT NULL DEFAULT 1,
    quota_revision INTEGER,
    quota_snapshot_json TEXT,
    revision INTEGER NOT NULL DEFAULT 1,
    error TEXT,
    active_recipes_json TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_sessions_status ON sessions_ledger(status);
CREATE INDEX IF NOT EXISTS idx_sessions_name_status ON sessions_ledger(name, status);
CREATE INDEX IF NOT EXISTS idx_sessions_created_at ON sessions_ledger(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_provider_id ON sessions_ledger(provider_id);
CREATE INDEX IF NOT EXISTS idx_sessions_scope_owner_status_created
    ON sessions_ledger(provider_scope, owner, status, created_at);

CREATE TABLE IF NOT EXISTS cu_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT REFERENCES sessions_ledger(id) ON DELETE SET NULL,
    provider_scope TEXT NOT NULL DEFAULT 'mock',
    sampled_at INTEGER NOT NULL,
    balance REAL NOT NULL,
    rate_per_hour REAL NOT NULL DEFAULT 0.0,
    delta REAL NOT NULL DEFAULT 0.0,
    source TEXT NOT NULL DEFAULT 'provider',
    sample_key TEXT UNIQUE
);

CREATE INDEX IF NOT EXISTS idx_cu_snapshots_sampled_at ON cu_snapshots(sampled_at DESC);
CREATE INDEX IF NOT EXISTS idx_cu_snapshots_session_id ON cu_snapshots(session_id);
CREATE INDEX IF NOT EXISTS idx_cu_snapshots_source_ts ON cu_snapshots(source, sampled_at DESC);
CREATE INDEX IF NOT EXISTS idx_cu_snapshots_scope_ts ON cu_snapshots(provider_scope, sampled_at DESC);
CREATE INDEX IF NOT EXISTS idx_cu_authoritative_anchor
    ON cu_snapshots(provider_scope, sampled_at DESC)
    WHERE source NOT IN ('accrual', 'session_stop');

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL DEFAULT 'local',
    name TEXT NOT NULL,
    format TEXT NOT NULL CHECK (format IN ('alpaca', 'sharegpt', 'jsonl')),
    row_count INTEGER NOT NULL DEFAULT 0,
    valid_rows INTEGER NOT NULL DEFAULT 0,
    invalid_rows INTEGER NOT NULL DEFAULT 0,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    sha256 TEXT NOT NULL,
    content_text TEXT NOT NULL DEFAULT '',
    validation_errors_json TEXT NOT NULL DEFAULT '[]',
    revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_datasets_updated_at ON datasets(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_datasets_owner ON datasets(owner, updated_at DESC);

-- Batch jobs (extended status CHECK, immutable dataset_snapshot_sha256 FK, progress_seq, per-owner request_key)
CREATE TABLE IF NOT EXISTS batch_jobs (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL DEFAULT 'local',
    provider_scope TEXT NOT NULL DEFAULT 'mock',
    session_id TEXT REFERENCES sessions_ledger(id) ON DELETE SET NULL,
    dataset_id TEXT REFERENCES datasets(id) ON DELETE SET NULL,
    dataset_snapshot_sha256 TEXT REFERENCES dataset_snapshots(sha256) ON DELETE RESTRICT,
    name TEXT NOT NULL,
    job_type TEXT NOT NULL CHECK (
        job_type IN ('lora_finetune', 'comfy_batch', 'hf_download', 'custom_python')
    ),
    payload_json TEXT NOT NULL DEFAULT '{}',
    accelerator_pref TEXT NOT NULL DEFAULT 'L4',
    estimated_cu REAL NOT NULL DEFAULT 0.0,
    cu_used REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL CHECK (
        status IN (
            'QUEUED', 'WAITING_GPU', 'RUNNING', 'CANCELLING', 'BLOCKED_QUOTA',
            'RECOVERING', 'VERIFYING_ARTIFACT', 'RETRYABLE', 'RECOVERY_PENDING',
            'SUCCEEDED', 'FAILED', 'CANCELLED', 'PAUSED'
        )
    ),
    priority INTEGER NOT NULL DEFAULT 100,
    retries INTEGER NOT NULL DEFAULT 0,
    max_retries INTEGER NOT NULL DEFAULT 1,
    progress_pct REAL NOT NULL DEFAULT 0.0,
    progress_seq INTEGER NOT NULL DEFAULT 0 CHECK (progress_seq >= 0),
    created_at INTEGER NOT NULL,
    started_at INTEGER,
    finished_at INTEGER,
    exit_code INTEGER,
    log_text TEXT NOT NULL DEFAULT '',
    artifact_checksum TEXT,
    error TEXT,
    request_key TEXT,
    request_fingerprint TEXT,
    attempt_id TEXT,
    worker_id TEXT
);

CREATE INDEX IF NOT EXISTS idx_batch_jobs_queue
    ON batch_jobs(status, priority DESC, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_batch_jobs_session_id ON batch_jobs(session_id);
CREATE INDEX IF NOT EXISTS idx_batch_jobs_scope ON batch_jobs(provider_scope, status);
CREATE INDEX IF NOT EXISTS idx_batch_jobs_owner
    ON batch_jobs(owner, status, priority DESC, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_batch_jobs_snapshot ON batch_jobs(dataset_snapshot_sha256);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS event_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at INTEGER NOT NULL,
    level TEXT NOT NULL CHECK (level IN ('info', 'warn', 'error', 'success')),
    type TEXT NOT NULL,
    entity_id TEXT,
    owner TEXT,
    provider_scope TEXT NOT NULL DEFAULT 'mock',
    message TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_event_logs_created_at ON event_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_event_logs_type ON event_logs(type);
CREATE INDEX IF NOT EXISTS idx_event_logs_scope_owner
    ON event_logs(provider_scope, owner, id DESC);

-- Single read-only consumption ledger view derived from cu_snapshots.delta,
-- immutable legacy_usage_opening freeze, and legacy_session_fallback (zero double-counting).
CREATE VIEW IF NOT EXISTS member_usage_ledger AS
SELECT
    COALESCE(s.billing_owner, s.owner, 'unattributed') AS owner,
    c.provider_scope AS provider_scope,
    c.session_id AS session_id,
    c.sampled_at AS sampled_at,
    c.source AS source,
    COALESCE(s.external_unmanaged, 0) AS external_unmanaged,
    CASE WHEN c.delta < 0 THEN ABS(c.delta) ELSE 0.0 END AS consumed_cu,
    CAST(ROUND(CASE WHEN c.delta < 0 THEN ABS(c.delta) ELSE 0.0 END * 1000000) AS INTEGER) AS consumed_uc
FROM cu_snapshots c
LEFT JOIN sessions_ledger s ON s.id = c.session_id
WHERE c.source IN ('accrual', 'session_stop')
UNION ALL
SELECT
    o.owner AS owner,
    o.provider_scope AS provider_scope,
    o.session_id AS session_id,
    o.recorded_at_ms AS sampled_at,
    o.source AS source,
    o.external_unmanaged AS external_unmanaged,
    o.consumed_cu AS consumed_cu,
    o.consumed_uc AS consumed_uc
FROM legacy_usage_opening o
WHERE o.consumed_uc > 0
UNION ALL
SELECT
    COALESCE(s.billing_owner, s.owner, 'unattributed') AS owner,
    s.provider_scope AS provider_scope,
    s.id AS session_id,
    COALESCE(s.stopped_at, s.last_accounted_at, s.created_at) AS sampled_at,
    'legacy_session_fallback' AS source,
    s.external_unmanaged AS external_unmanaged,
    CASE WHEN s.cu_used > 0 THEN s.cu_used ELSE 0.0 END AS consumed_cu,
    CAST(ROUND(CASE WHEN s.cu_used > 0 THEN s.cu_used ELSE 0.0 END * 1000000) AS INTEGER) AS consumed_uc
FROM sessions_ledger s
WHERE s.cu_used > 0
  AND NOT EXISTS (
      SELECT 1 FROM cu_snapshots c
      WHERE c.session_id = s.id AND c.source IN ('accrual', 'session_stop')
  )
  AND NOT EXISTS (
      SELECT 1 FROM legacy_usage_opening o
      WHERE o.provider_scope = s.provider_scope AND o.session_id = s.id
  );

-- Five concurrency and per-owner idempotency partial unique indexes
CREATE UNIQUE INDEX IF NOT EXISTS uq_sessions_owner_req
    ON sessions_ledger(provider_scope, owner, request_key)
    WHERE request_key IS NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS uq_batch_jobs_owner_req
    ON batch_jobs(provider_scope, owner, request_key)
    WHERE request_key IS NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS uq_active_provider_identity
    ON sessions_ledger(provider_scope, provider_id)
    WHERE provider_id IS NOT NULL AND status IN ('STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING');

CREATE UNIQUE INDEX IF NOT EXISTS uq_single_running_job_per_session
    ON batch_jobs(provider_scope, session_id)
    WHERE session_id IS NOT NULL AND status = 'RUNNING';

CREATE UNIQUE INDEX IF NOT EXISTS uq_owner_active_name
    ON sessions_ledger(provider_scope, owner, name)
    WHERE status IN ('STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING');
