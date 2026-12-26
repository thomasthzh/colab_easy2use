"""v1->v2 12-step single-transaction SQLite WAL migration, ledger parity & rollback tests (G1 / P0-01 / P0-06).

Directly invokes production `Database.connect()` and `Database.apply_principal_aliases()`.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest

import colab_easy2use.db.database as db_mod
from colab_easy2use.db.database import Database, SchemaVersionError

# Authentic v1.0 schema baseline (global request_key UNIQUE, narrow batch_jobs CHECK, no v2 tables)
V1_SCHEMA_SQL = """
CREATE TABLE sessions_ledger (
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

CREATE TABLE cu_snapshots (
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

CREATE TABLE datasets (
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

CREATE TABLE batch_jobs (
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

CREATE TABLE settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1,
    updated_at INTEGER NOT NULL
);

CREATE TABLE event_logs (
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
"""


def _seed_v1_database(db_path: Path) -> dict[str, object]:
    """Create a realistic file-backed v1 WAL DB with accrual snapshots, legacy fallback, active session & unmanaged rows."""
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.executescript(V1_SCHEMA_SQL)
    conn.execute("PRAGMA user_version = 1;")

    t0 = 1_760_000_000_000
    # 1) Standard stopped session with accrual + session_stop snapshots (total 1.25 CU = 1,250,000 uc)
    conn.execute(
        """
        INSERT INTO sessions_ledger (
            id, provider_id, provider_scope, owner, name, accelerator, status,
            created_at, stopped_at, cu_used, rate_per_hour, request_key
        ) VALUES ('s-snap', 'pid-snap', 'mock', 'student@example.test', 'main', 'L4', 'STOPPED', ?, ?, 1.25, 1.60, 'rk-1')
        """,
        (t0, t0 + 300_000),
    )
    conn.execute(
        """
        INSERT INTO cu_snapshots (session_id, provider_scope, sampled_at, balance, rate_per_hour, delta, source, sample_key)
        VALUES ('s-snap', 'mock', ?, 999.25, 1.60, -0.75, 'accrual', 'sk-1'),
               ('s-snap', 'mock', ?, 998.75, 1.60, -0.50, 'session_stop', 'sk-2')
        """,
        (t0 + 150_000, t0 + 300_000),
    )

    # 2) Historical legacy session WITHOUT accrual snapshots (cu_used = 0.80 CU = 800,000 uc)
    conn.execute(
        """
        INSERT INTO sessions_ledger (
            id, provider_id, provider_scope, owner, name, accelerator, status,
            created_at, stopped_at, cu_used, rate_per_hour
        ) VALUES ('s-legacy', NULL, 'mock', 'student@example.test', 'old-run', 'T4', 'STOPPED', ?, ?, 0.80, 1.10)
        """,
        (t0 + 10_000, t0 + 20_000),
    )

    # 3) Active RUNNING session with provider_id (must migrate to allocation_phase = 'IDENTIFIED')
    conn.execute(
        """
        INSERT INTO sessions_ledger (
            id, provider_id, provider_scope, owner, name, accelerator, status,
            created_at, started_at, cu_used, rate_per_hour
        ) VALUES ('s-running', 'pid-run', 'mock', 'student@example.test', 'active-run', 'L4', 'RUNNING', ?, ?, 0.0, 1.60)
        """,
        (t0 + 25_000, t0 + 26_000),
    )

    # 4) External unmanaged session (0.50 CU = 500,000 uc; must be flagged external_unmanaged=1)
    conn.execute(
        """
        INSERT INTO sessions_ledger (
            id, provider_id, provider_scope, owner, name, accelerator, status,
            created_at, stopped_at, external_unmanaged, cu_used, rate_per_hour
        ) VALUES ('s-ext', 'pid-ext', 'mock', 'local', 'ext', 'L4', 'STOPPED', ?, ?, 1, 0.50, 1.60)
        """,
        (t0 + 30_000, t0 + 40_000),
    )

    # 5) Dataset + batch_job referencing ds-1
    ds_text = '{"instruction":"hi","output":"bye"}\n'
    ds_sha = hashlib.sha256(ds_text.encode("utf-8")).hexdigest()
    conn.execute(
        """
        INSERT INTO datasets (id, owner, name, format, row_count, valid_rows, size_bytes, sha256, content_text, created_at, updated_at)
        VALUES ('ds-1', 'student@example.test', 'starter.jsonl', 'alpaca', 1, 1, ?, ?, ?, ?, ?)
        """,
        (len(ds_text), ds_sha, ds_text, t0, t0),
    )
    conn.execute(
        """
        INSERT INTO batch_jobs (id, owner, provider_scope, dataset_id, name, job_type, status, created_at, request_key)
        VALUES ('job-1', 'student@example.test', 'mock', 'ds-1', 'train-v1', 'lora_finetune', 'QUEUED', ?, 'jrk-1')
        """,
        (t0,),
    )
    conn.close()
    return {
        "student_expected_uc": 1_250_000 + 800_000,
        "external_expected_uc": 500_000,
        "ds_sha": ds_sha,
    }


async def test_v1_to_v2_migration_preserves_zero_microcu_drift_and_principal_aliases(
    tmp_path: Path,
) -> None:
    """Production Database.connect() migrates v1->v2 idempotently with 0 microCU drift & snapshot backfill."""
    db_path = tmp_path / "migrate_v1_v2.db"
    expected = _seed_v1_database(db_path)

    # First production migration run
    db = Database(db_path)
    await db.connect()
    await db.close()

    # Second run MUST be a clean idempotent no-op
    db2 = Database(db_path)
    await db2.connect()
    try:
        opaque_id = "usr_9f8e7d6c5b4a3210"
        # Verify production apply_principal_aliases() re-attributes atomically with 0 drift
        alias_result = await db2.apply_principal_aliases({"student@example.test": opaque_id})
        assert alias_result["aliases_recorded"] == 1
        assert alias_result["ledger_delta_uc"] == 0
    finally:
        await db2.close()

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        assert conn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA foreign_key_check;").fetchall() == []
        assert int(conn.execute("PRAGMA user_version;").fetchone()[0]) == 3  # BE-12 Schema v3

        # Verify member_usage_ledger exact sums by (opaque_id, external_unmanaged=0)
        reattributed_uc = int(
            conn.execute(
                """
                SELECT COALESCE(SUM(consumed_uc), 0)
                FROM member_usage_ledger
                WHERE owner = ? AND external_unmanaged = 0
                """,
                (opaque_id,),
            ).fetchone()[0]
        )
        assert reattributed_uc == expected["student_expected_uc"]

        # Verify both snapshot accrual and legacy_session_fallback sources present
        sources = {
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT source FROM member_usage_ledger WHERE owner = ?",
                (opaque_id,),
            ).fetchall()
        }
        assert sources == {"accrual", "session_stop", "legacy_opening"}  # BE-12 Schema v3

        # Verify external_unmanaged row is isolated
        ext_uc = int(
            conn.execute(
                "SELECT COALESCE(SUM(consumed_uc), 0) FROM member_usage_ledger WHERE external_unmanaged = 1"
            ).fetchone()[0]
        )
        assert ext_uc == expected["external_expected_uc"]

        # Verify allocation_phase backfill
        phases = {
            r["id"]: r["allocation_phase"]
            for r in conn.execute("SELECT id, allocation_phase FROM sessions_ledger").fetchall()
        }
        assert phases["s-running"] == "IDENTIFIED"
        assert phases["s-legacy"] == "VERIFIED_ABSENT"

        # Verify batch_jobs.dataset_snapshot_sha256 was backfilled from datasets.sha256
        job_row = conn.execute(
            "SELECT owner, dataset_snapshot_sha256 FROM batch_jobs WHERE id = 'job-1'"
        ).fetchone()
        assert job_row["owner"] == opaque_id
        assert job_row["dataset_snapshot_sha256"] == expected["ds_sha"]

        # Verify extended batch_jobs status CHECK accepts BLOCKED_QUOTA & CANCELLING
        conn.execute("UPDATE batch_jobs SET status = 'BLOCKED_QUOTA' WHERE id = 'job-1'")
        assert conn.execute("SELECT status FROM batch_jobs WHERE id = 'job-1'").fetchone()[0] == "BLOCKED_QUOTA"
    finally:
        conn.close()


async def test_mid_migration_fault_rolls_back_atomically_preserving_v1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Injected mid-migration exception in Database.connect() rolls back atomically with zero partial v2 state."""
    db_path = tmp_path / "migrate_rollback.db"
    _seed_v1_database(db_path)

    def _boom() -> int:
        raise RuntimeError("Simulated power-loss mid-migration")

    monkeypatch.setattr(db_mod, "_now_ms", _boom)

    db = Database(db_path)
    with pytest.raises(RuntimeError, match="Simulated power-loss"):
        await db.connect()
    await db.close()

    conn = sqlite3.connect(str(db_path))
    try:
        assert conn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
        assert int(conn.execute("PRAGMA user_version;").fetchone()[0]) == 1
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert "sessions_ledger" in tables
        assert "sessions_ledger__v2_new" not in tables
        assert "user_quotas" not in tables
        assert int(conn.execute("SELECT COUNT(*) FROM sessions_ledger").fetchone()[0]) == 4
    finally:
        conn.close()


async def test_downgrade_guard_rejects_future_user_version(tmp_path: Path) -> None:
    """Production Database.connect() refuses to open/migrate a DB whose user_version > 3."""
    db_path = tmp_path / "future_schema.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA user_version = 99;")
    conn.close()

    db = Database(db_path)
    with pytest.raises(SchemaVersionError):
        await db.connect()
    await db.close()


async def test_r2_p0_01_legacy_usage_opening_plus_subsequent_accrual_preserves_full_sum(
    tmp_path: Path,
) -> None:
    """Regression test for P0-01: post-migration accrual snapshots must NOT wipe legacy_usage_opening.

    Migrates a pre-v3 session with cu_used = 5.0 (0 snapshots) to v3 (freezing 5,000,000 uCU into
    legacy_usage_opening), inserts one incremental accrual snapshot (-0.25 CU = 250,000 uCU), and
    asserts member_usage_ledger sums to exactly 5,250,000 uCU (5.25 CU) without double-counting.
    """
    db_path = tmp_path / "p0_01_legacy_opening.db"
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.executescript(V1_SCHEMA_SQL)
    conn.execute("PRAGMA user_version = 1;")
    t0 = 1_760_000_000_000
    conn.execute(
        """
        INSERT INTO sessions_ledger (
            id, provider_id, provider_scope, owner, name, accelerator, status,
            created_at, started_at, cu_used, rate_per_hour
        ) VALUES ('s-p0-01', 'pid-p0-01', 'mock', 'usr_p0_01', 'long-run', 'L4', 'RUNNING', ?, ?, 5.0, 1.60)
        """,
        (t0, t0 + 1_000),
    )
    conn.close()

    # Migrate v1 -> v2 -> v3 via production Database.connect()
    db = Database(db_path)
    await db.connect()
    await db.close()

    # Insert one subsequent incremental accrual snapshot (-0.25 CU = 250,000 uCU) for the same session
    conn2 = sqlite3.connect(str(db_path))
    try:
        assert int(conn2.execute("PRAGMA user_version;").fetchone()[0]) == 3
        opening_rows = conn2.execute(
            "SELECT consumed_uc FROM legacy_usage_opening WHERE session_id = 's-p0-01'"
        ).fetchall()
        assert [int(r[0]) for r in opening_rows] == [5_000_000]

        conn2.execute(
            """
            INSERT INTO cu_snapshots (
                session_id, provider_scope, sampled_at, balance, rate_per_hour, delta, source, sample_key
            ) VALUES ('s-p0-01', 'mock', ?, 994.75, 1.60, -0.25, 'accrual', 'sk-p0-01-delta')
            """,
            (t0 + 60_000,),
        )
        conn2.commit()

        total_uc = int(
            conn2.execute(
                "SELECT COALESCE(SUM(consumed_uc), 0) FROM member_usage_ledger WHERE owner = 'usr_p0_01'"
            ).fetchone()[0]
        )
        assert total_uc == 5_250_000, (
            f"Expected 5,250,000 uCU (5.00 opening + 0.25 accrual), got {total_uc}"
        )

        # Also assert legacy_session_fallback did NOT double-count s-p0-01
        sources = [
            r[0]
            for r in conn2.execute(
                "SELECT source FROM member_usage_ledger WHERE session_id = 's-p0-01' ORDER BY source"
            ).fetchall()
        ]
        assert sources == ["accrual", "legacy_opening"]
    finally:
        conn2.close()


async def test_r3_v0_to_v3_cli_scope_legacy_opening_four_residual_cases(
    tmp_path: Path,
) -> None:
    """BP-OPS-BLK-02: Verify v0->v3 cli scope backfill, uniform (scope, session_id) joins & 4 residual cases fail-closed."""
    from colab_easy2use.db.database import SchemaMigrationError

    def _make_v0_db(path: Path) -> sqlite3.Connection:
        c = sqlite3.connect(str(path), isolation_level=None)
        c.execute("PRAGMA journal_mode=WAL;")
        c.execute("PRAGMA foreign_keys=ON;")
        c.executescript(V1_SCHEMA_SQL)
        c.execute("PRAGMA user_version = 0;")
        return c

    t0 = 1_760_000_000_000

    # Case 1 & 2: 0 spend snapshots -> insert opening; exact matching spend snapshots -> skip; idempotent 2nd init
    ok_db = tmp_path / "v0_cli_ok.db"
    c = _make_v0_db(ok_db)
    c.execute(
        """
        INSERT INTO sessions_ledger (
            id, provider_id, provider_scope, owner, name, accelerator, status,
            created_at, stopped_at, cu_used, rate_per_hour
        ) VALUES
            ('s-zero-snap', 'p1', 'cli', 'owner_a', 'r1', 'T4', 'STOPPED', ?, ?, 2.50, 1.10),
            ('s-exact-snap', 'p2', 'cli', 'owner_a', 'r2', 'L4', 'STOPPED', ?, ?, 1.25, 1.60)
        """,
        (t0, t0 + 60_000, t0 + 100_000, t0 + 200_000),
    )
    c.execute(
        """
        INSERT INTO cu_snapshots (session_id, provider_scope, sampled_at, balance, rate_per_hour, delta, source, sample_key)
        VALUES
            ('s-exact-snap', 'cli', ?, 998.75, 1.60, -1.25, 'session_stop', 'sk-exact-1'),
            (NULL, 'cli', ?, 996.25, 0.0, 0.0, 'provider', 'sk-auth-1')
        """,
        (t0 + 200_000, t0 + 250_000),
    )
    c.close()

    db = Database(ok_db, default_provider_scope="cli")
    await db.connect()
    await db.close()

    # Idempotent second connect must succeed cleanly
    db2 = Database(ok_db, default_provider_scope="cli")
    await db2.connect()
    await db2.close()

    chk = sqlite3.connect(str(ok_db))
    try:
        assert int(chk.execute("PRAGMA user_version;").fetchone()[0]) == 3
        opening = chk.execute(
            "SELECT session_id, provider_scope, consumed_uc FROM legacy_usage_opening ORDER BY session_id"
        ).fetchall()
        assert opening == [("s-zero-snap", "cli", 2_500_000)]
        total_cli_uc = int(
            chk.execute(
                "SELECT COALESCE(SUM(consumed_uc), 0) FROM member_usage_ledger WHERE provider_scope = 'cli' AND owner = 'owner_a'"
            ).fetchone()[0]
        )
        assert total_cli_uc == 3_750_000
    finally:
        chk.close()

    # Case 3: Partial spend snapshot coverage -> fail-closed SchemaMigrationError & full rollback (user_version remains 0)
    partial_db = tmp_path / "v0_cli_partial.db"
    cp = _make_v0_db(partial_db)
    cp.execute(
        """
        INSERT INTO sessions_ledger (
            id, provider_id, provider_scope, owner, name, accelerator, status,
            created_at, stopped_at, cu_used, rate_per_hour
        ) VALUES ('s-partial', 'p3', 'cli', 'owner_b', 'r3', 'T4', 'STOPPED', ?, ?, 2.00, 1.10)
        """,
        (t0, t0 + 60_000),
    )
    cp.execute(
        """
        INSERT INTO cu_snapshots (session_id, provider_scope, sampled_at, balance, rate_per_hour, delta, source, sample_key)
        VALUES ('s-partial', 'cli', ?, 999.00, 1.10, -1.00, 'accrual', 'sk-part-1')
        """,
        (t0 + 30_000,),
    )
    cp.close()

    db_p = Database(partial_db, default_provider_scope="cli")
    with pytest.raises(SchemaMigrationError, match="partial_coverage"):
        await db_p.connect()
    await db_p.close()
    chk_p = sqlite3.connect(str(partial_db))
    try:
        assert int(chk_p.execute("PRAGMA user_version;").fetchone()[0]) == 0
    finally:
        chk_p.close()

    # Case 4: Over-coverage spend snapshots -> fail-closed SchemaMigrationError & full rollback
    over_db = tmp_path / "v0_cli_over.db"
    co = _make_v0_db(over_db)
    co.execute(
        """
        INSERT INTO sessions_ledger (
            id, provider_id, provider_scope, owner, name, accelerator, status,
            created_at, stopped_at, cu_used, rate_per_hour
        ) VALUES ('s-over', 'p4', 'cli', 'owner_c', 'r4', 'L4', 'STOPPED', ?, ?, 1.00, 1.60)
        """,
        (t0, t0 + 60_000),
    )
    co.execute(
        """
        INSERT INTO cu_snapshots (session_id, provider_scope, sampled_at, balance, rate_per_hour, delta, source, sample_key)
        VALUES ('s-over', 'cli', ?, 998.00, 1.60, -1.50, 'session_stop', 'sk-over-1')
        """,
        (t0 + 60_000,),
    )
    co.close()

    db_o = Database(over_db, default_provider_scope="cli")
    with pytest.raises(SchemaMigrationError, match="over_coverage"):
        await db_o.connect()
    await db_o.close()
    chk_o = sqlite3.connect(str(over_db))
    try:
        assert int(chk_o.execute("PRAGMA user_version;").fetchone()[0]) == 0
    finally:
        chk_o.close()

