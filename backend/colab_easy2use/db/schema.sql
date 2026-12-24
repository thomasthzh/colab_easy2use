-- Canonical SQLite schema for colab_easy2use (WAL + foreign_keys=ON + busy_timeout=5000)
-- Note: Indexes on additive migration columns (provider_scope, owner on event_logs) are created
-- AFTER additive ALTER TABLE migrations in Database._apply_post_migration_indexes() so upgrades
-- from pre-scope databases never fail with "no such column".

CREATE TABLE IF NOT EXISTS sessions_ledger (
    id TEXT PRIMARY KEY,
    provider_id TEXT,
    provider_scope TEXT NOT NULL DEFAULT 'mock',
    owner TEXT NOT NULL DEFAULT 'local',
    name TEXT NOT NULL,
    accelerator TEXT NOT NULL,
    high_mem INTEGER NOT NULL DEFAULT 0,
    min_vram_gb INTEGER NOT NULL DEFAULT 0,
    require_bf16 INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK (
        status IN ('STARTING', 'RUNNING', 'STOPPING', 'STOPPED', 'CLEANUP_PENDING', 'ERROR')
    ),
    created_at INTEGER NOT NULL,
    started_at INTEGER,
    stopped_at INTEGER,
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
    rate_per_hour REAL NOT NULL DEFAULT 0.0,
    stop_reason TEXT,
    request_key TEXT UNIQUE,
    request_fingerprint TEXT,
    revision INTEGER NOT NULL DEFAULT 1,
    error TEXT,
    active_recipes_json TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_sessions_status ON sessions_ledger(status);
CREATE INDEX IF NOT EXISTS idx_sessions_name_status ON sessions_ledger(name, status);
CREATE INDEX IF NOT EXISTS idx_sessions_created_at ON sessions_ledger(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_provider_id ON sessions_ledger(provider_id);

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
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_datasets_updated_at ON datasets(updated_at DESC);

CREATE TABLE IF NOT EXISTS batch_jobs (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL DEFAULT 'local',
    provider_scope TEXT NOT NULL DEFAULT 'mock',
    session_id TEXT REFERENCES sessions_ledger(id) ON DELETE SET NULL,
    dataset_id TEXT REFERENCES datasets(id) ON DELETE SET NULL,
    name TEXT NOT NULL,
    job_type TEXT NOT NULL CHECK (
        job_type IN ('lora_finetune', 'comfy_batch', 'hf_download', 'custom_python')
    ),
    payload_json TEXT NOT NULL DEFAULT '{}',
    accelerator_pref TEXT NOT NULL DEFAULT 'L4',
    estimated_cu REAL NOT NULL DEFAULT 0.0,
    cu_used REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL CHECK (
        status IN ('QUEUED', 'WAITING_GPU', 'RUNNING', 'SUCCEEDED', 'FAILED', 'CANCELLED', 'PAUSED')
    ),
    priority INTEGER NOT NULL DEFAULT 100,
    retries INTEGER NOT NULL DEFAULT 0,
    max_retries INTEGER NOT NULL DEFAULT 1,
    progress_pct REAL NOT NULL DEFAULT 0.0,
    created_at INTEGER NOT NULL,
    started_at INTEGER,
    finished_at INTEGER,
    exit_code INTEGER,
    log_text TEXT NOT NULL DEFAULT '',
    artifact_checksum TEXT,
    error TEXT,
    request_key TEXT UNIQUE,
    request_fingerprint TEXT,
    attempt_id TEXT,
    worker_id TEXT
);

CREATE INDEX IF NOT EXISTS idx_batch_jobs_queue
    ON batch_jobs(status, priority DESC, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_batch_jobs_session_id ON batch_jobs(session_id);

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
