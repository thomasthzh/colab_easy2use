"""Async SQLite connection manager with WAL, 12-step single-transaction Schema v2 migration, write barriers & cancellation-safe BEGIN IMMEDIATE."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import math
import os
import sqlite3
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import aiosqlite

logger = logging.getLogger(__name__)

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
CURRENT_SCHEMA_VERSION: int = 3
READ_POOL_SIZE: int = 4
WAL_CHECKPOINT_INTERVAL_S: float = 60.0
WAL_BACKLOG_ALERT_PAGES: int = 4096
WRITE_WAIT_WINDOW_S: float = 300.0  # 5-minute nearest-rank P95 window
_REQUIRED_PARTIAL_UNIQUE_INDEXES: dict[str, tuple[tuple[str, ...], str]] = {
    "uq_sessions_owner_req": (("provider_scope", "owner", "request_key"), "request_key IS NOT NULL"),
    "uq_batch_jobs_owner_req": (("provider_scope", "owner", "request_key"), "request_key IS NOT NULL"),
    "uq_active_provider_identity": (("provider_scope", "provider_id"), "provider_id IS NOT NULL"),
    "uq_single_running_job_per_session": (("provider_scope", "session_id"), "session_id IS NOT NULL"),
    "uq_owner_active_name": (("provider_scope", "owner", "name"), "status IN"),
}


class SchemaVersionError(RuntimeError):
    """Raised fail-closed when the database schema version is newer than supported."""


class SchemaMigrationError(RuntimeError):
    """Raised when Schema v1 -> v2 migration fails pre-checks, FK verification, or integrity_check."""


def _now_ms() -> int:
    return int(time.time() * 1000)


def _schema_checksum(schema_sql: str) -> str:
    return hashlib.sha256(schema_sql.encode("utf-8")).hexdigest()[:32]


_V2_SESSIONS_NEW_DDL = """
CREATE TABLE sessions_ledger__v2_new (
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
)
"""

_V2_BATCH_JOBS_NEW_DDL = """
CREATE TABLE batch_jobs__v2_new (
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
)
"""

_V2_MEMBER_USAGE_LEDGER_VIEW = """
CREATE VIEW member_usage_ledger AS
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
LEFT JOIN sessions_ledger s ON s.provider_scope = c.provider_scope AND s.id = c.session_id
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
      WHERE c.provider_scope = s.provider_scope AND c.session_id = s.id AND c.source IN ('accrual', 'session_stop')
  )
  AND NOT EXISTS (
      SELECT 1 FROM legacy_usage_opening o
      WHERE o.provider_scope = s.provider_scope AND o.session_id = s.id
  )
"""

_V3_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS operation_targets (
        operation_id TEXT NOT NULL REFERENCES operations(id) ON DELETE CASCADE,
        session_id TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'PENDING' CHECK (
            status IN ('PENDING', 'VERIFIED_STOPPED', 'CLEANUP_PENDING', 'FAILED')
        ),
        updated_at_ms INTEGER NOT NULL,
        PRIMARY KEY (operation_id, session_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_operation_targets_session ON operation_targets(session_id)",
    """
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
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_legacy_usage_opening_scope_owner ON legacy_usage_opening(provider_scope, owner, recorded_at_ms DESC)",
)

_V2_INDEXES_DDL: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_quota_audit_owner_ts ON quota_audit_log(owner, created_at_ms DESC)",
    "CREATE INDEX IF NOT EXISTS idx_principal_aliases_principal_id ON principal_aliases(principal_id)",
    "CREATE INDEX IF NOT EXISTS idx_core_outbox_dispatch ON core_outbox(status, next_attempt_at_ms ASC)",
    "CREATE INDEX IF NOT EXISTS idx_operations_owner_created ON operations(provider_scope, owner, created_at_ms DESC)",
    "CREATE INDEX IF NOT EXISTS idx_operations_target_session ON operations(target_session_id)",
    "CREATE INDEX IF NOT EXISTS idx_sessions_status ON sessions_ledger(status)",
    "CREATE INDEX IF NOT EXISTS idx_sessions_name_status ON sessions_ledger(name, status)",
    "CREATE INDEX IF NOT EXISTS idx_sessions_created_at ON sessions_ledger(created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_sessions_provider_id ON sessions_ledger(provider_id)",
    "CREATE INDEX IF NOT EXISTS idx_sessions_scope_status ON sessions_ledger(provider_scope, status)",
    "CREATE INDEX IF NOT EXISTS idx_sessions_scope_owner_status_created ON sessions_ledger(provider_scope, owner, status, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_cu_snapshots_sampled_at ON cu_snapshots(sampled_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_cu_snapshots_session_id ON cu_snapshots(session_id)",
    "CREATE INDEX IF NOT EXISTS idx_cu_snapshots_source_ts ON cu_snapshots(source, sampled_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_cu_snapshots_scope_ts ON cu_snapshots(provider_scope, sampled_at DESC)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_cu_snapshots_sample_key_uniq ON cu_snapshots(sample_key) WHERE sample_key IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_cu_authoritative_anchor ON cu_snapshots(provider_scope, sampled_at DESC) WHERE source NOT IN ('accrual', 'session_stop')",
    "CREATE INDEX IF NOT EXISTS idx_datasets_updated_at ON datasets(updated_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_datasets_owner ON datasets(owner, updated_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_batch_jobs_queue ON batch_jobs(status, priority DESC, created_at ASC)",
    "CREATE INDEX IF NOT EXISTS idx_batch_jobs_session_id ON batch_jobs(session_id)",
    "CREATE INDEX IF NOT EXISTS idx_batch_jobs_scope ON batch_jobs(provider_scope, status)",
    "CREATE INDEX IF NOT EXISTS idx_batch_jobs_owner ON batch_jobs(owner, status, priority DESC, created_at ASC)",
    "CREATE INDEX IF NOT EXISTS idx_batch_jobs_snapshot ON batch_jobs(dataset_snapshot_sha256)",
    "CREATE INDEX IF NOT EXISTS idx_event_logs_created_at ON event_logs(created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_event_logs_type ON event_logs(type)",
    "CREATE INDEX IF NOT EXISTS idx_event_logs_scope_owner ON event_logs(provider_scope, owner, id DESC)",
    # Five concurrency & per-owner idempotency partial unique indexes
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_sessions_owner_req ON sessions_ledger(provider_scope, owner, request_key) WHERE request_key IS NOT NULL",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_batch_jobs_owner_req ON batch_jobs(provider_scope, owner, request_key) WHERE request_key IS NOT NULL",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_active_provider_identity ON sessions_ledger(provider_scope, provider_id) WHERE provider_id IS NOT NULL AND status IN ('STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING')",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_single_running_job_per_session ON batch_jobs(provider_scope, session_id) WHERE session_id IS NOT NULL AND status = 'RUNNING'",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_owner_active_name ON sessions_ledger(provider_scope, owner, name) WHERE status IN ('STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING')",
)


def _build_legacy_column_migrations(default_scope: str = "mock") -> tuple[tuple[str, str, str], ...]:
    """Minimal additive column migrations for pre-scope legacy tables prior to v2 rebuild."""
    safe_scope = "cli" if default_scope == "cli" else "mock"
    scope_def = f"TEXT NOT NULL DEFAULT '{safe_scope}'"
    return (
        ("cu_snapshots", "provider_scope", scope_def),
        ("cu_snapshots", "delta", "REAL NOT NULL DEFAULT 0.0"),
        ("cu_snapshots", "source", f"TEXT NOT NULL DEFAULT '{safe_scope}'"),
        ("cu_snapshots", "sample_key", "TEXT"),
        ("datasets", "owner", "TEXT NOT NULL DEFAULT 'local'"),
        ("datasets", "revision", "INTEGER NOT NULL DEFAULT 1"),
        ("event_logs", "entity_id", "TEXT"),
        ("event_logs", "owner", "TEXT"),
        ("event_logs", "provider_scope", scope_def),
        ("event_logs", "payload_json", "TEXT NOT NULL DEFAULT '{}'"),
    )


def _sqlite_ro_uri(db_path: Path) -> str:
    resolved = db_path.resolve()
    posix = resolved.as_posix()
    if os.name == "nt" and not posix.startswith("/"):
        posix = "/" + posix
    return f"file:{posix}?mode=ro"


def _mask_identifier(raw: str) -> str:
    digest = hashlib.sha256(str(raw).encode("utf-8", errors="ignore")).hexdigest()[:8]
    return f"id_{digest}"


def _cu_float_to_uc(val: float) -> int:
    return int((Decimal(str(float(val))) * Decimal(1_000_000)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


class _ReadPoolHandle:
    """Backward-compatible handle exposing set_trace_callback across all pooled RO connections."""

    def __init__(self, conns: list[aiosqlite.Connection]) -> None:
        self._conns = conns

    async def set_trace_callback(self, callback: Callable[[str], Any] | None) -> None:
        for conn in list(self._conns):
            await conn.set_trace_callback(callback)

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        if not self._conns:
            raise RuntimeError("Read pool is closed.")
        return self._conns[0].execute(*args, **kwargs)

    async def close(self) -> None:
        for conn in list(self._conns):
            with contextlib.suppress(Exception):
                await conn.close()
        self._conns.clear()


class Database:
    """Async SQLite manager with 4-conn RO pool, Schema v3 migration, write barriers & cancellation-safe BEGIN IMMEDIATE."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        default_provider_scope: str = "mock",
        read_pool_size: int = READ_POOL_SIZE,
        wal_checkpoint_interval_s: float = WAL_CHECKPOINT_INTERVAL_S,
    ) -> None:
        self.db_path = Path(db_path) if str(db_path) != ":memory:" else Path(":memory:")
        self._raw_path = str(db_path)
        self.default_provider_scope = "cli" if default_provider_scope == "cli" else "mock"
        self._read_pool_size = max(1, int(read_pool_size))
        self._wal_checkpoint_interval_s = max(1.0, float(wal_checkpoint_interval_s))
        self._conn: aiosqlite.Connection | None = None
        self._read_conn: _ReadPoolHandle | aiosqlite.Connection | None = None
        self._read_pool: asyncio.Queue[aiosqlite.Connection] | None = None
        self._read_pool_conns: list[aiosqlite.Connection] = []
        self._active_readers: int = 0
        self._readers_drained_event: asyncio.Event = asyncio.Event()
        self._readers_drained_event.set()
        self._closing: bool = False
        self._write_lock = asyncio.Lock()
        self._read_lock = asyncio.Lock()
        self._write_version: int = 0
        self._on_commit_hooks: list[Callable[[], None]] = []
        self._barrier_holder_epoch: str | None = None
        self.last_write_wait_ms: float | None = None
        self.last_write_lock_acquire_ms: float | None = None
        self.last_write_exec_ms: float | None = None
        self.last_begin_immediate_wait_ms: float | None = None
        self.sqlite_busy_total: int = 0
        self._write_wait_samples: deque[tuple[float, float]] = deque(maxlen=2000)
        self._last_wal_checkpoint_mono: float = time.monotonic()
        self._checkpoint_task: asyncio.Task[None] | None = None
        self.wal_last_busy: int = 0
        self.wal_last_log_pages: int = 0
        self.wal_last_checkpointed_pages: int = 0
        self.wal_pending_pages: int = 0
        self._wal_high_backlog_streak: int = 0

    @property
    def connection(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected; call await db.connect() first.")
        return self._conn

    @property
    def read_connection(self) -> aiosqlite.Connection:
        if self._read_pool_conns:
            return self._read_pool_conns[0]
        return self.connection

    @property
    def is_connected(self) -> bool:
        return self._conn is not None and not self._closing

    @property
    def is_write_locked(self) -> bool:
        return self._write_lock.locked()

    @property
    def write_version(self) -> int:
        return self._write_version

    @property
    def wal_size_bytes(self) -> int:
        if self._raw_path == ":memory:":
            return 0
        wal_path = Path(f"{self.db_path}-wal")
        try:
            return int(wal_path.stat().st_size) if wal_path.is_file() else 0
        except OSError:
            return 0

    def add_commit_hook(self, hook: Callable[[], None]) -> None:
        if hook not in self._on_commit_hooks:
            self._on_commit_hooks.append(hook)

    def _notify_commit(self) -> None:
        self._write_version += 1
        for hook in self._on_commit_hooks:
            with contextlib.suppress(Exception):
                hook()

    async def acquire_write_barrier(
        self,
        epoch: str,
        *,
        timeout_s: float | None = None,
        deadline_mono: float | None = None,
    ) -> None:
        """Pause new write transactions until the anchored read snapshot is opened (L2 backup, BP-OPS-BLK-03).

        Enforces the deadline inside the caller's task via `asyncio.timeout_at` and registers a strict
        non-null `holder_epoch` with zero intervening `await` after lock acquisition.
        """
        if not epoch or not isinstance(epoch, str):
            raise ValueError("acquire_write_barrier requires a non-empty string epoch")

        eff_deadline = deadline_mono
        if eff_deadline is None and timeout_s is not None:
            eff_deadline = time.monotonic() + max(0.001, float(timeout_s))

        acquired = False
        try:
            if eff_deadline is not None:
                async with asyncio.timeout_at(eff_deadline):
                    await self._write_lock.acquire()
                    acquired = True
                    self._barrier_holder_epoch = epoch
            else:
                await self._write_lock.acquire()
                acquired = True
                self._barrier_holder_epoch = epoch
        except BaseException:
            if acquired and self._barrier_holder_epoch == epoch:
                self._barrier_holder_epoch = None
                if self._write_lock.locked():
                    self._write_lock.release()
            raise

    async def release_write_barrier(self, epoch: str) -> None:
        """Release the L2 backup write barrier strictly when `epoch` matches the active barrier holder."""
        if not epoch or self._barrier_holder_epoch != epoch:
            return
        self._barrier_holder_epoch = None
        if self._write_lock.locked():
            self._write_lock.release()

    async def _apply_writer_pragmas(self, conn: aiosqlite.Connection) -> None:
        await conn.execute("PRAGMA journal_mode=WAL;")
        await conn.execute("PRAGMA foreign_keys=ON;")
        await conn.execute("PRAGMA busy_timeout=5000;")
        await conn.execute("PRAGMA synchronous=NORMAL;")
        await conn.execute("PRAGMA temp_store=MEMORY;")
        await conn.execute("PRAGMA cache_size=-16000;")
        await conn.execute("PRAGMA mmap_size=67108864;")
        await conn.execute("PRAGMA journal_size_limit=67108864;")
        await conn.execute("PRAGMA wal_autocheckpoint=1000;")

    async def _apply_reader_pragmas(self, conn: aiosqlite.Connection) -> None:
        await conn.execute("PRAGMA query_only=ON;")
        await conn.execute("PRAGMA foreign_keys=ON;")
        await conn.execute("PRAGMA busy_timeout=5000;")
        await conn.execute("PRAGMA temp_store=MEMORY;")
        await conn.execute("PRAGMA cache_size=-8000;")
        await conn.execute("PRAGMA mmap_size=67108864;")

    async def connect(self) -> None:
        if self._conn is not None:
            return
        self._closing = False

        if self._raw_path != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        conn = await aiosqlite.connect(self._raw_path, isolation_level=None, timeout=5.0)
        conn.row_factory = aiosqlite.Row
        await self._apply_writer_pragmas(conn)

        try:
            await self._initialize_or_migrate_v2(conn)
            await self._apply_writer_pragmas(conn)
        except BaseException:
            await conn.close()
            raise

        self._conn = conn

        if self._raw_path != ":memory:":
            ro_uri = _sqlite_ro_uri(self.db_path)
            pool: asyncio.Queue[aiosqlite.Connection] = asyncio.Queue(maxsize=self._read_pool_size)
            opened: list[aiosqlite.Connection] = []
            try:
                for _ in range(self._read_pool_size):
                    rconn = await aiosqlite.connect(ro_uri, uri=True, isolation_level=None, timeout=5.0)
                    rconn.row_factory = aiosqlite.Row
                    await self._apply_reader_pragmas(rconn)
                    opened.append(rconn)
                    pool.put_nowait(rconn)
            except BaseException:
                for rc in opened:
                    with contextlib.suppress(Exception):
                        await rc.close()
                await conn.close()
                self._conn = None
                raise
            self._read_pool_conns = opened
            self._read_pool = pool
            self._read_conn = _ReadPoolHandle(opened)
            self._active_readers = 0
            self._readers_drained_event.set()
            self._start_checkpoint_loop()
        else:
            self._read_pool = None
            self._read_pool_conns = []
            self._read_conn = None

    def _start_checkpoint_loop(self) -> None:
        if self._raw_path == ":memory:":
            return
        if self._checkpoint_task is not None and not self._checkpoint_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._checkpoint_task = loop.create_task(
            self._wal_checkpoint_loop(), name="colab-sqlite-wal-checkpoint"
        )

    async def run_wal_checkpoint_passive(self) -> tuple[int, int, int]:
        """Run non-blocking PRAGMA wal_checkpoint(PASSIVE) on a dedicated maintenance connection."""
        if self._raw_path == ":memory:" or self._closing or self._conn is None:
            return (0, 0, 0)
        mconn = await aiosqlite.connect(self._raw_path, isolation_level=None, timeout=1.0)
        try:
            await mconn.execute("PRAGMA busy_timeout=1000;")
            async with mconn.execute("PRAGMA wal_checkpoint(PASSIVE);") as cur:
                row = await cur.fetchone()
            busy = int(row[0]) if row else 0
            log_pages = int(row[1]) if row else 0
            done_pages = int(row[2]) if row else 0
            pending = max(0, log_pages - done_pages)
            self.wal_last_busy = busy
            self.wal_last_log_pages = log_pages
            self.wal_last_checkpointed_pages = done_pages
            self.wal_pending_pages = pending
            self._last_wal_checkpoint_mono = time.monotonic()
            logger.debug(
                "SQLite background wal_checkpoint(PASSIVE): busy=%d log=%d checkpointed=%d pending=%d",
                busy,
                log_pages,
                done_pages,
                pending,
            )
            if pending > WAL_BACKLOG_ALERT_PAGES:
                self._wal_high_backlog_streak += 1
                if self._wal_high_backlog_streak >= 3:
                    logger.warning(
                        "SQLite WAL backlog sustained for %d cycles: busy=%d log=%d checkpointed=%d pending=%d",
                        self._wal_high_backlog_streak,
                        busy,
                        log_pages,
                        done_pages,
                        pending,
                    )
            else:
                self._wal_high_backlog_streak = 0
            return (busy, log_pages, done_pages)
        finally:
            with contextlib.suppress(Exception):
                await mconn.close()

    async def _wal_checkpoint_loop(self) -> None:
        try:
            while not self._closing:
                await asyncio.sleep(self._wal_checkpoint_interval_s)
                if self._closing or self._conn is None:
                    break
                with contextlib.suppress(Exception):
                    await self.run_wal_checkpoint_passive()
        except asyncio.CancelledError:
            raise

    async def maintenance_checkpoint_truncate(self) -> tuple[int, int, int]:
        """Explicit offline/drained maintenance TRUNCATE checkpoint (NEVER called during runtime close())."""
        if self._raw_path == ":memory:" or self._conn is None:
            return (0, 0, 0)
        async with self._write_lock:
            async with self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);") as cur:
                row = await cur.fetchone()
            return (int(row[0]), int(row[1]), int(row[2])) if row else (0, 0, 0)

    async def _get_table_columns(
        self, conn: aiosqlite.Connection, table_name: str
    ) -> set[str]:
        async with conn.execute(f"PRAGMA table_info({table_name});") as cur:
            return {str(row[1]) for row in await cur.fetchall()}

    async def _table_exists(self, conn: aiosqlite.Connection, table_name: str) -> bool:
        async with conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
            (table_name,),
        ) as cur:
            return (await cur.fetchone()) is not None

    async def _exec_schema_statements(
        self,
        conn: aiosqlite.Connection,
        schema_sql: str,
        *,
        tables_only: bool = False,
    ) -> None:
        statements = [stmt.strip() for stmt in schema_sql.split(";") if stmt.strip()]
        for stmt in statements:
            lines = [
                line for line in stmt.splitlines() if not line.strip().startswith("--")
            ]
            cleaned = "\n".join(lines).strip()
            if not cleaned:
                continue
            if tables_only and not cleaned.upper().startswith("CREATE TABLE"):
                continue
            await conn.execute(cleaned)

    async def _verify_partial_unique_indexes(self, conn: aiosqlite.Connection) -> None:
        """Verify all 5 concurrency/idempotency partial unique indexes (columns, order, uniqueness, WHERE)."""
        for idx_name, (expected_cols, expected_where_sub) in _REQUIRED_PARTIAL_UNIQUE_INDEXES.items():
            async with conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='index' AND name = ?",
                (idx_name,),
            ) as cur:
                row = await cur.fetchone()
            if row is None or not row[0]:
                raise SchemaMigrationError(f"Missing required partial unique index: {idx_name}")
            sql_text = str(row[0])
            if "UNIQUE" not in sql_text.upper() or "WHERE" not in sql_text.upper():
                raise SchemaMigrationError(f"Index {idx_name} is not a partial UNIQUE index: {sql_text}")
            if expected_where_sub.lower() not in sql_text.lower():
                raise SchemaMigrationError(
                    f"Index {idx_name} missing expected WHERE predicate ({expected_where_sub}): {sql_text}"
                )
            async with conn.execute(f"PRAGMA index_info({idx_name});") as icur:
                info_rows = await icur.fetchall()
            actual_cols = tuple(str(r[2]) for r in sorted(info_rows, key=lambda r: int(r[0])))
            if actual_cols != expected_cols:
                raise SchemaMigrationError(
                    f"Index {idx_name} column mismatch: expected {expected_cols}, got {actual_cols}"
                )

    async def _populate_legacy_usage_opening(self, conn: aiosqlite.Connection) -> None:
        """Freeze historical pre-v3 session consumption into legacy_usage_opening with uniform (provider_scope, session_id) joins.

        BP-OPS-BLK-02 / AL-P0-02:
        - Zero spend snapshots -> insert full opening row (NO INSERT OR IGNORE masking).
        - Spend snapshots exist and exact per-row integer microCU sum equals session expected microCU -> skip.
        - Partial coverage, over-coverage, ambiguous provenance, or conflicting opening row -> fail-closed
          raising SchemaMigrationError with masked identifiers so the transaction rolls back cleanly.
        """
        async with conn.execute(
            """
            SELECT
                id,
                provider_scope,
                COALESCE(billing_owner, owner, 'unattributed') AS eff_owner,
                COALESCE(stopped_at, last_accounted_at, created_at) AS recorded_at_ms,
                cu_used,
                COALESCE(external_unmanaged, 0) AS external_unmanaged
            FROM sessions_ledger
            """
        ) as cur:
            sessions = await cur.fetchall()

        async with conn.execute(
            """
            SELECT provider_scope, session_id, consumed_uc
            FROM legacy_usage_opening
            WHERE session_id IS NOT NULL
            """
        ) as cur:
            existing_opening: dict[tuple[str, str], int] = {
                (str(r[0]), str(r[1])): int(r[2]) for r in await cur.fetchall()
            }

        async with conn.execute(
            """
            SELECT
                provider_scope,
                session_id,
                COUNT(*) AS snap_cnt,
                COALESCE(
                    SUM(CAST(ROUND(CASE WHEN delta < 0 THEN ABS(delta) ELSE 0.0 END * 1000000) AS INTEGER)),
                    0
                ) AS posted_uc,
                COALESCE(SUM(CASE WHEN delta > 0 THEN 1 ELSE 0 END), 0) AS pos_delta_cnt
            FROM cu_snapshots
            WHERE session_id IS NOT NULL
              AND source IN ('accrual', 'session_stop')
            GROUP BY provider_scope, session_id
            """
        ) as cur:
            snap_by_key: dict[tuple[str, str], tuple[int, int, int]] = {
                (str(r[0]), str(r[1])): (int(r[2]), int(r[3]), int(r[4]))
                for r in await cur.fetchall()
            }

        anomalies: list[dict[str, Any]] = []
        to_insert: list[tuple[str, str, str, int, float, int, int, str]] = []

        for row in sessions:
            sid = str(row[0])
            scope = str(row[1] or "").strip()
            eff_owner = str(row[2] or "unattributed")
            rec_ts = int(row[3] or _now_ms())
            raw_cu = float(row[4])
            ext_flag = int(row[5] or 0)

            if not scope or not math.isfinite(raw_cu) or raw_cu < 0.0:
                anomalies.append(
                    {
                        "kind": "ambiguous_provenance",
                        "scope": scope or "unknown",
                        "session_ref": _mask_identifier(sid),
                        "owner_ref": _mask_identifier(eff_owner),
                        "expected_uc": 0,
                        "actual_uc": 0,
                        "diff_uc": 0,
                    }
                )
                continue

            expected_uc = _cu_float_to_uc(raw_cu) if row[4] is not None else 0
            key = (scope, sid)
            snap_cnt, posted_uc, pos_delta_cnt = snap_by_key.get(key, (0, 0, 0))
            existing_uc = existing_opening.get(key)

            # CRIT-P1-03: Validate zero-spend sessions against non-zero accrual snapshots before skipping!
            if expected_uc <= 0:
                if pos_delta_cnt > 0 or posted_uc > 0:
                    anomalies.append(
                        {
                            "kind": "positive_spend_delta" if pos_delta_cnt > 0 else "over_coverage",
                            "scope": scope,
                            "session_ref": _mask_identifier(sid),
                            "owner_ref": _mask_identifier(eff_owner),
                            "expected_uc": 0,
                            "actual_uc": posted_uc,
                            "diff_uc": -posted_uc,
                        }
                    )
                continue

            if existing_uc is not None:
                if existing_uc != expected_uc or snap_cnt > 0:
                    anomalies.append(
                        {
                            "kind": "opening_conflict",
                            "scope": scope,
                            "session_ref": _mask_identifier(sid),
                            "owner_ref": _mask_identifier(eff_owner),
                            "expected_uc": expected_uc,
                            "actual_uc": existing_uc + posted_uc,
                            "diff_uc": expected_uc - (existing_uc + posted_uc),
                        }
                    )
                continue

            if snap_cnt == 0:
                to_insert.append(
                    (eff_owner, scope, sid, rec_ts, raw_cu, expected_uc, ext_flag, "legacy_opening")
                )
                continue

            if pos_delta_cnt > 0 or posted_uc != expected_uc:
                kind = (
                    "positive_spend_delta"
                    if pos_delta_cnt > 0
                    else ("partial_coverage" if posted_uc < expected_uc else "over_coverage")
                )
                anomalies.append(
                    {
                        "kind": kind,
                        "scope": scope,
                        "session_ref": _mask_identifier(sid),
                        "owner_ref": _mask_identifier(eff_owner),
                        "expected_uc": expected_uc,
                        "actual_uc": posted_uc,
                        "diff_uc": expected_uc - posted_uc,
                    }
                )

        if anomalies:
            summary_items = [
                f"{a['kind']}(scope={a['scope']},sess={a['session_ref']},expected_uc={a['expected_uc']},actual_uc={a['actual_uc']},diff_uc={a['diff_uc']})"
                for a in anomalies[:10]
            ]
            raise SchemaMigrationError(
                f"Schema v3 migration aborted fail-closed due to {len(anomalies)} historical ledger reconciliation anomaly(ies): "
                + "; ".join(summary_items)
            )

        for params in to_insert:
            await conn.execute(
                """
                INSERT INTO legacy_usage_opening (
                    owner, provider_scope, session_id, recorded_at_ms,
                    consumed_cu, consumed_uc, external_unmanaged, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )

    async def _apply_v3_upgrade_steps(
        self,
        conn: aiosqlite.Connection,
        checksum: str,
    ) -> None:
        """Apply Schema v3 DDL, fail-closed legacy opening population, indexes, view & FK verification inside an open txn."""
        for ddl in _V3_DDL_STATEMENTS:
            await conn.execute(ddl)
        await self._populate_legacy_usage_opening(conn)
        for idx_sql in _V2_INDEXES_DDL:
            await conn.execute(idx_sql)
        await conn.execute("DROP VIEW IF EXISTS member_usage_ledger;")
        await conn.execute(_V2_MEMBER_USAGE_LEDGER_VIEW)
        await self._verify_partial_unique_indexes(conn)
        async with conn.execute("PRAGMA foreign_key_check;") as fk_cur:
            fk_rows = await fk_cur.fetchall()
        if fk_rows:
            raise SchemaMigrationError(
                f"Schema v3 migration failed foreign_key_check: {len(fk_rows)} violations"
            )
        await conn.execute(
            """
            INSERT OR REPLACE INTO schema_migrations (version, applied_at_ms, checksum)
            VALUES (?, ?, ?)
            """,
            (CURRENT_SCHEMA_VERSION, _now_ms(), checksum),
        )
        await conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION};")

    async def _migrate_v2_to_v3_single_txn(
        self,
        conn: aiosqlite.Connection,
        checksum: str,
    ) -> None:
        """Upgrade Schema v2 -> v3 inside a single BEGIN IMMEDIATE transaction (BE-12 / BP-OPS-BLK-02)."""
        await conn.execute("BEGIN IMMEDIATE;")
        try:
            await self._apply_v3_upgrade_steps(conn, checksum)
            await conn.execute("COMMIT;")
        except BaseException:
            if conn.in_transaction:
                await self._shield_rollback(conn)
            raise
        await self._verify_integrity_post_commit(conn)

    async def _initialize_or_migrate_v2(self, conn: aiosqlite.Connection) -> None:
        """Execute fail-closed Schema v3 evolution graph: empty->v3, v1->v2->v3, v2->v3, v3->verify, future->reject, unknown->halt."""
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        checksum = _schema_checksum(schema_sql)

        async with conn.execute("PRAGMA user_version;") as cur:
            row = await cur.fetchone()
            user_version = int(row[0]) if row else 0

        if user_version < 0:
            raise SchemaMigrationError(
                f"Unknown negative PRAGMA user_version={user_version}; halting fail-closed"
            )
        if user_version > CURRENT_SCHEMA_VERSION:
            raise SchemaVersionError(
                f"Database PRAGMA user_version={user_version} is newer than supported "
                f"Schema v{CURRENT_SCHEMA_VERSION}; refusing fail-closed downgrade write."
            )

        has_sessions = await self._table_exists(conn, "sessions_ledger")
        has_batch_jobs = await self._table_exists(conn, "batch_jobs")

        # Fast path: fresh empty DB -> apply canonical Schema v3 directly inside single BEGIN IMMEDIATE.
        if not has_sessions and not has_batch_jobs:
            async with conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ) as tcur:
                existing_tables = [str(r[0]) for r in await tcur.fetchall()]
            known_legacy = {
                "settings",
                "cu_snapshots",
                "event_logs",
                "datasets",
                "user_quotas",
                "schema_migrations",
            }
            unknown_tables = [t for t in existing_tables if t not in known_legacy]
            if unknown_tables and user_version == 0:
                raise SchemaMigrationError(
                    f"Unknown database layout at user_version=0 with tables={unknown_tables}; halting fail-closed"
                )
            await conn.execute("BEGIN IMMEDIATE;")
            try:
                await self._exec_schema_statements(conn, schema_sql)
                await conn.execute("DROP VIEW IF EXISTS member_usage_ledger;")
                await conn.execute(_V2_MEMBER_USAGE_LEDGER_VIEW)
                await self._verify_partial_unique_indexes(conn)
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO schema_migrations (version, applied_at_ms, checksum)
                    VALUES (?, ?, ?)
                    """,
                    (CURRENT_SCHEMA_VERSION, _now_ms(), checksum),
                )
                await conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION};")
                async with conn.execute("PRAGMA foreign_key_check;") as fk_cur:
                    fk_rows = await fk_cur.fetchall()
                if fk_rows:
                    raise SchemaMigrationError(
                        f"Fresh Schema v3 failed foreign_key_check: {len(fk_rows)} violations"
                    )
                await conn.execute("COMMIT;")
            except BaseException:
                if conn.in_transaction:
                    await self._shield_rollback(conn)
                raise
            await self._verify_integrity_post_commit(conn)
            return

        # Fast idempotent path: already at v3 with core tables & view present.
        if (
            user_version == CURRENT_SCHEMA_VERSION
            and await self._table_exists(conn, "user_quotas")
            and await self._table_exists(conn, "dataset_snapshots")
            and await self._table_exists(conn, "legacy_usage_opening")
            and await self._table_exists(conn, "operation_targets")
        ):
            stored_checksum: str | None = None
            if await self._table_exists(conn, "schema_migrations"):
                async with conn.execute(
                    "SELECT checksum FROM schema_migrations WHERE version = ?",
                    (CURRENT_SCHEMA_VERSION,),
                ) as cur:
                    chk_row = await cur.fetchone()
                    if chk_row is not None:
                        stored_checksum = str(chk_row[0])
            async with conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='view' AND name='member_usage_ledger'"
            ) as vcur:
                view_row = await vcur.fetchone()
                view_sql = str(view_row[0]) if (view_row is not None and view_row[0]) else ""
            has_view = bool(view_sql)
            # Self-heal stale v3 member_usage_ledger view that filtered legacy_usage_opening via NOT EXISTS.
            expected_view_norm = " ".join(_V2_MEMBER_USAGE_LEDGER_VIEW.split())
            actual_view_norm = " ".join(view_sql.split())
            view_matches = has_view and (
                actual_view_norm == expected_view_norm
                or actual_view_norm.replace("CREATE VIEW IF NOT EXISTS ", "CREATE VIEW ", 1) == expected_view_norm
            )
            if stored_checksum == checksum and view_matches:
                return
            await conn.execute("BEGIN IMMEDIATE;")
            try:
                await conn.execute("DROP INDEX IF EXISTS idx_cu_authoritative_anchor;")
                for idx_sql in _V2_INDEXES_DDL:
                    await conn.execute(idx_sql)
                await conn.execute("DROP VIEW IF EXISTS member_usage_ledger;")
                await conn.execute(_V2_MEMBER_USAGE_LEDGER_VIEW)
                await self._verify_partial_unique_indexes(conn)
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO schema_migrations (version, applied_at_ms, checksum)
                    VALUES (?, ?, ?)
                    """,
                    (CURRENT_SCHEMA_VERSION, _now_ms(), checksum),
                )
                await conn.execute("COMMIT;")
            except BaseException:
                if conn.in_transaction:
                    await self._shield_rollback(conn)
                raise
            return

        # v2 -> v3 upgrade path
        if user_version == 2 and await self._table_exists(conn, "user_quotas"):
            await self._migrate_v2_to_v3_single_txn(conn, checksum)
            return

        # Full single-transaction v0/v1 -> v2 -> v3 upgrade (BE-P1-07 / BP-OPS-BLK-02)!
        await self._migrate_v1_to_v2_single_txn(conn, schema_sql, checksum, upgrade_to_v3=True)

    async def _migrate_v1_to_v2_single_txn(
        self,
        conn: aiosqlite.Connection,
        schema_sql: str,
        checksum: str,
        *,
        upgrade_to_v3: bool = True,
    ) -> None:
        """Single outer BEGIN IMMEDIATE v0/v1 -> v2 (and optional v3) migration with column pre-checks & FK gate."""
        safe_scope = self.default_provider_scope

        # Step 1: Disable foreign_keys and enable legacy_alter_table OUTSIDE the transaction
        # so SQLite 3.53+ ALTER TABLE RENAME does not rewrite cu_snapshots FKs to dropped backup tables.
        await conn.execute("PRAGMA foreign_keys = OFF;")
        await conn.execute("PRAGMA legacy_alter_table = ON;")
        await conn.execute("BEGIN IMMEDIATE;")
        try:
            # Step 2: Create missing v2 tables ONLY (defer indexes & views until after rebuilds!).
            await self._exec_schema_statements(conn, schema_sql, tables_only=True)
            for table, col, col_def in _build_legacy_column_migrations(safe_scope):
                if await self._table_exists(conn, table):
                    cols = await self._get_table_columns(conn, table)
                    if col not in cols:
                        await conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_def};")

            # Step 3: Pre-check violating duplicate active rows before creating partial unique indexes!
            sess_cols = await self._get_table_columns(conn, "sessions_ledger")
            scope_expr = "provider_scope" if "provider_scope" in sess_cols else f"'{safe_scope}'"
            owner_expr = "owner" if "owner" in sess_cols else "'local'"

            if "provider_id" in sess_cols:
                async with conn.execute(
                    f"""
                    SELECT {scope_expr} AS ps, provider_id, COUNT(*) AS cnt
                    FROM sessions_ledger
                    WHERE provider_id IS NOT NULL
                      AND status IN ('STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING')
                    GROUP BY ps, provider_id
                    HAVING cnt > 1
                    """
                ) as cur:
                    dup_pids = await cur.fetchall()
                if dup_pids:
                    raise SchemaMigrationError(
                        f"Migration aborted: duplicate active provider_id rows detected ({len(dup_pids)} groups)"
                    )

            async with conn.execute(
                f"""
                SELECT {scope_expr} AS ps, {owner_expr} AS own, name, COUNT(*) AS cnt
                FROM sessions_ledger
                WHERE status IN ('STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING')
                GROUP BY ps, own, name
                HAVING cnt > 1
                """
            ) as cur:
                dup_names = await cur.fetchall()
            if dup_names:
                raise SchemaMigrationError(
                    f"Migration aborted: duplicate active (scope, owner, name) rows detected ({len(dup_names)} groups)"
                )

            bj_cols = await self._get_table_columns(conn, "batch_jobs")
            bj_scope_expr = "provider_scope" if "provider_scope" in bj_cols else f"'{safe_scope}'"
            if "session_id" in bj_cols:
                async with conn.execute(
                    f"""
                    SELECT {bj_scope_expr} AS ps, session_id, COUNT(*) AS cnt
                    FROM batch_jobs
                    WHERE session_id IS NOT NULL AND status = 'RUNNING'
                    GROUP BY ps, session_id
                    HAVING cnt > 1
                    """
                ) as cur:
                    dup_jobs = await cur.fetchall()
                if dup_jobs:
                    raise SchemaMigrationError(
                        f"Migration aborted: multiple RUNNING batch_jobs on same session ({len(dup_jobs)} groups)"
                    )

            # Step 4: Drop legacy global request_key unique indexes so per-owner uniqueness takes over.
            await conn.execute("DROP INDEX IF EXISTS idx_sessions_request_key_uniq;")
            await conn.execute("DROP INDEX IF EXISTS idx_batch_jobs_request_key_uniq;")

            # Step 5: Backfill content-addressed dataset_snapshots from existing datasets rows.
            if await self._table_exists(conn, "datasets"):
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO dataset_snapshots
                        (sha256, content_text, line_count, byte_size, created_at_ms)
                    SELECT
                        sha256,
                        COALESCE(content_text, ''),
                        COALESCE(row_count, 0),
                        COALESCE(size_bytes, 0),
                        COALESCE(updated_at, created_at, ?)
                    FROM datasets
                    WHERE sha256 IS NOT NULL AND sha256 != ''
                    """,
                    (_now_ms(),),
                )

            # Step 6: Rebuild sessions_ledger (drop global request_key UNIQUE, add v2 columns & backfill).
            await conn.execute("DROP TABLE IF EXISTS sessions_ledger__v2_new;")
            await conn.execute(_V2_SESSIONS_NEW_DDL)

            def _sel(col: str, default_sql: str, cols: set[str]) -> str:
                return col if col in cols else default_sql

            alloc_phase_sql = (
                "allocation_phase"
                if "allocation_phase" in sess_cols
                else (
                    "CASE "
                    "WHEN status IN ('STOPPED', 'ERROR') THEN 'VERIFIED_ABSENT' "
                    "WHEN provider_id IS NOT NULL THEN 'IDENTIFIED' "
                    "ELSE 'DISPATCHED' END"
                )
            )
            stop_buf_sql = (
                "stop_buffer_uc"
                if "stop_buffer_uc" in sess_cols
                else (
                    "CASE "
                    "WHEN status IN ('STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING') "
                    "AND COALESCE("
                    + _sel("external_unmanaged", "0", sess_cols)
                    + ", 0) = 0 "
                    "AND COALESCE("
                    + _sel("rate_per_hour", "0.0", sess_cols)
                    + ", 0.0) > 0 "
                    "THEN CAST((CAST(ROUND(COALESCE("
                    + _sel("rate_per_hour", "0.0", sess_cols)
                    + ", 0.0) * 1000000.0) AS INTEGER) * 90 + 3599) / 3600 AS INTEGER) "
                    "ELSE 0 END"
                )
            )
            await conn.execute(
                f"""
                INSERT INTO sessions_ledger__v2_new (
                    id, provider_id, provider_scope, owner, billing_owner, name,
                    accelerator, high_mem, min_vram_gb, require_bf16, status,
                    allocation_phase, created_at, started_at, stopped_at,
                    stop_decided_at_ms, stop_requested_at_ms, release_verified_at_ms,
                    last_activity_at, last_gpu_busy_at, last_probe_at,
                    last_accounted_at, idle_reset_at, probe_generation,
                    external_unmanaged, shared_worker, allow_scheduler, drain_owned,
                    gpu_util, vram_used_mb, vram_total_mb, temp_c, power_w,
                    idle_since, cu_used, cu_cap, stop_buffer_uc, rate_per_hour,
                    stop_reason, request_key, request_fingerprint,
                    access_epoch, quota_revision, quota_snapshot_json,
                    revision, error, active_recipes_json
                )
                SELECT
                    id,
                    {_sel('provider_id', 'NULL', sess_cols)},
                    {_sel('provider_scope', f"'{safe_scope}'", sess_cols)},
                    {_sel('owner', "'local'", sess_cols)},
                    {_sel('billing_owner', 'NULL', sess_cols)},
                    name,
                    accelerator,
                    {_sel('high_mem', '0', sess_cols)},
                    {_sel('min_vram_gb', '0', sess_cols)},
                    {_sel('require_bf16', '0', sess_cols)},
                    status,
                    {alloc_phase_sql},
                    created_at,
                    {_sel('started_at', 'NULL', sess_cols)},
                    {_sel('stopped_at', 'NULL', sess_cols)},
                    {_sel('stop_decided_at_ms', 'NULL', sess_cols)},
                    {_sel('stop_requested_at_ms', 'NULL', sess_cols)},
                    {_sel('release_verified_at_ms', 'stopped_at', sess_cols) if 'stopped_at' in sess_cols else 'NULL'},
                    {_sel('last_activity_at', 'NULL', sess_cols)},
                    {_sel('last_gpu_busy_at', 'NULL', sess_cols)},
                    {_sel('last_probe_at', 'NULL', sess_cols)},
                    {_sel('last_accounted_at', 'NULL', sess_cols)},
                    {_sel('idle_reset_at', 'NULL', sess_cols)},
                    {_sel('probe_generation', '0', sess_cols)},
                    {_sel('external_unmanaged', '0', sess_cols)},
                    {_sel('shared_worker', '0', sess_cols)},
                    {_sel('allow_scheduler', '0', sess_cols)},
                    {_sel('drain_owned', '0', sess_cols)},
                    {_sel('gpu_util', 'NULL', sess_cols)},
                    {_sel('vram_used_mb', 'NULL', sess_cols)},
                    {_sel('vram_total_mb', 'NULL', sess_cols)},
                    {_sel('temp_c', 'NULL', sess_cols)},
                    {_sel('power_w', 'NULL', sess_cols)},
                    {_sel('idle_since', 'NULL', sess_cols)},
                    {_sel('cu_used', '0.0', sess_cols)},
                    {_sel('cu_cap', 'NULL', sess_cols)},
                    {stop_buf_sql},
                    {_sel('rate_per_hour', '0.0', sess_cols)},
                    {_sel('stop_reason', 'NULL', sess_cols)},
                    {_sel('request_key', 'NULL', sess_cols)},
                    {_sel('request_fingerprint', 'NULL', sess_cols)},
                    {_sel('access_epoch', '1', sess_cols)},
                    {_sel('quota_revision', 'NULL', sess_cols)},
                    {_sel('quota_snapshot_json', 'NULL', sess_cols)},
                    {_sel('revision', '1', sess_cols)},
                    {_sel('error', 'NULL', sess_cols)},
                    {_sel('active_recipes_json', "'[]'", sess_cols)}
                FROM sessions_ledger
                """
            )
            await conn.execute("DROP TABLE sessions_ledger;")
            await conn.execute("ALTER TABLE sessions_ledger__v2_new RENAME TO sessions_ledger;")

            # Step 7: Rebuild batch_jobs (extended CHECK, dataset_snapshot_sha256 FK, drop global request_key UNIQUE).
            await conn.execute("DROP TABLE IF EXISTS batch_jobs__v2_new;")
            await conn.execute(_V2_BATCH_JOBS_NEW_DDL)

            def _sel_old(col: str, default_sql: str, cols: set[str]) -> str:
                return f"old.{col}" if col in cols else default_sql

            has_datasets_tbl = await self._table_exists(conn, "datasets")
            if has_datasets_tbl and "dataset_id" in bj_cols:
                ds_snap_expr = (
                    f"COALESCE(NULLIF({_sel_old('dataset_snapshot_sha256', 'NULL', bj_cols)}, ''), NULLIF(d.sha256, ''))"
                )
                bj_from_sql = "FROM batch_jobs AS old LEFT JOIN datasets AS d ON d.id = old.dataset_id"
            else:
                ds_snap_expr = f"NULLIF({_sel_old('dataset_snapshot_sha256', 'NULL', bj_cols)}, '')"
                bj_from_sql = "FROM batch_jobs AS old"

            await conn.execute(
                f"""
                INSERT INTO batch_jobs__v2_new (
                    id, owner, provider_scope, session_id, dataset_id,
                    dataset_snapshot_sha256, name, job_type, payload_json,
                    accelerator_pref, estimated_cu, cu_used, status, priority,
                    retries, max_retries, progress_pct, progress_seq,
                    created_at, started_at, finished_at, exit_code, log_text,
                    artifact_checksum, error, request_key, request_fingerprint,
                    attempt_id, worker_id
                )
                SELECT
                    old.id,
                    {_sel_old('owner', "'local'", bj_cols)},
                    {_sel_old('provider_scope', f"'{safe_scope}'", bj_cols)},
                    {_sel_old('session_id', 'NULL', bj_cols)},
                    {_sel_old('dataset_id', 'NULL', bj_cols)},
                    {ds_snap_expr},
                    old.name,
                    old.job_type,
                    {_sel_old('payload_json', "'{}'", bj_cols)},
                    {_sel_old('accelerator_pref', "'L4'", bj_cols)},
                    {_sel_old('estimated_cu', '0.0', bj_cols)},
                    {_sel_old('cu_used', '0.0', bj_cols)},
                    old.status,
                    {_sel_old('priority', '100', bj_cols)},
                    {_sel_old('retries', '0', bj_cols)},
                    {_sel_old('max_retries', '1', bj_cols)},
                    {_sel_old('progress_pct', '0.0', bj_cols)},
                    {_sel_old('progress_seq', '0', bj_cols)},
                    old.created_at,
                    {_sel_old('started_at', 'NULL', bj_cols)},
                    {_sel_old('finished_at', 'NULL', bj_cols)},
                    {_sel_old('exit_code', 'NULL', bj_cols)},
                    {_sel_old('log_text', "''", bj_cols)},
                    {_sel_old('artifact_checksum', 'NULL', bj_cols)},
                    {_sel_old('error', 'NULL', bj_cols)},
                    {_sel_old('request_key', 'NULL', bj_cols)},
                    {_sel_old('request_fingerprint', 'NULL', bj_cols)},
                    {_sel_old('attempt_id', 'NULL', bj_cols)},
                    {_sel_old('worker_id', 'NULL', bj_cols)}
                {bj_from_sql}
                """
            )
            await conn.execute("DROP TABLE batch_jobs;")
            await conn.execute("ALTER TABLE batch_jobs__v2_new RENAME TO batch_jobs;")

            # Step 8 & 9: Rebuild all v2 indexes (including 5 partial unique indexes) and member_usage_ledger VIEW.
            await conn.execute("DROP INDEX IF EXISTS idx_cu_authoritative_anchor;")
            for idx_sql in _V2_INDEXES_DDL:
                await conn.execute(idx_sql)
            await conn.execute("DROP VIEW IF EXISTS member_usage_ledger;")
            await conn.execute(_V2_MEMBER_USAGE_LEDGER_VIEW)

            # Step 10 & 11: Stamp schema_migrations, optionally chain v2 -> v3 inside SAME outer transaction, verify FK gate!
            await conn.execute(
                """
                INSERT OR REPLACE INTO schema_migrations (version, applied_at_ms, checksum)
                VALUES (?, ?, ?)
                """,
                (2, _now_ms(), checksum),
            )
            await conn.execute("PRAGMA user_version = 2;")

            if upgrade_to_v3:
                await self._apply_v3_upgrade_steps(conn, checksum)
            else:
                await self._verify_partial_unique_indexes(conn)
                async with conn.execute("PRAGMA foreign_key_check;") as fk_cur:
                    fk_rows = await fk_cur.fetchall()
                if fk_rows:
                    raise SchemaMigrationError(
                        f"Schema v2 migration failed foreign_key_check: {len(fk_rows)} violations"
                    )

            await conn.execute("COMMIT;")
        except BaseException:
            if conn.in_transaction:
                await self._shield_rollback(conn)
            raise
        finally:
            await self._await_shielded(conn.execute("PRAGMA legacy_alter_table = OFF;"))
            await self._await_shielded(conn.execute("PRAGMA foreign_keys = ON;"))

        # Step 12: Verify full DB integrity after commit.
        await self._verify_integrity_post_commit(conn)

    async def _verify_integrity_post_commit(self, conn: aiosqlite.Connection) -> None:
        async with conn.execute("PRAGMA integrity_check;") as cur:
            rows = await cur.fetchall()
        if [tuple(r) for r in rows] != [("ok",)]:
            raise SchemaMigrationError(f"SQLite PRAGMA integrity_check failed: {rows}")

    async def apply_principal_aliases(
        self,
        aliases: Mapping[str, str],
    ) -> dict[str, int]:
        """Atomically re-attribute legacy owner IDs to opaque principal_ids with 0 microCU ledger drift."""
        cleaned = {
            str(k).strip(): str(v).strip()
            for k, v in aliases.items()
            if str(k).strip() and str(v).strip() and str(k).strip() != str(v).strip()
        }
        if not cleaned:
            return {"aliases_recorded": 0, "sessions_updated": 0}

        async with self.transaction(immediate=True) as conn:
            # Capture total consumed_uc before re-attribution to guarantee 0 microCU drift.
            async with conn.execute(
                "SELECT COALESCE(SUM(consumed_uc), 0) FROM member_usage_ledger"
            ) as cur:
                before_row = await cur.fetchone()
                total_before = int(before_row[0]) if before_row else 0

            ts = _now_ms()
            sessions_updated = 0
            for legacy_id, principal_id in cleaned.items():
                await conn.execute(
                    """
                    INSERT INTO principal_aliases (legacy_id, principal_id, created_at_ms)
                    VALUES (?, ?, ?)
                    ON CONFLICT(legacy_id) DO UPDATE SET
                        principal_id = excluded.principal_id,
                        created_at_ms = excluded.created_at_ms
                    """,
                    (legacy_id, principal_id, ts),
                )
                cur1 = await conn.execute(
                    "UPDATE sessions_ledger SET owner = ? WHERE owner = ?",
                    (principal_id, legacy_id),
                )
                sessions_updated += int(cur1.rowcount or 0)
                await conn.execute(
                    "UPDATE sessions_ledger SET billing_owner = ? WHERE billing_owner = ?",
                    (principal_id, legacy_id),
                )
                await conn.execute(
                    "UPDATE datasets SET owner = ? WHERE owner = ?",
                    (principal_id, legacy_id),
                )
                await conn.execute(
                    "UPDATE batch_jobs SET owner = ? WHERE owner = ?",
                    (principal_id, legacy_id),
                )
                await conn.execute(
                    "UPDATE event_logs SET owner = ? WHERE owner = ?",
                    (principal_id, legacy_id),
                )
                await conn.execute(
                    "UPDATE operations SET owner = ? WHERE owner = ?",
                    (principal_id, legacy_id),
                )
                await conn.execute(
                    "UPDATE quota_audit_log SET owner = ? WHERE owner = ?",
                    (principal_id, legacy_id),
                )
                await conn.execute(
                    "UPDATE core_outbox SET owner = ? WHERE owner = ?",
                    (principal_id, legacy_id),
                )
                await conn.execute(
                    "UPDATE legacy_usage_opening SET owner = ? WHERE owner = ?",
                    (principal_id, legacy_id),
                )
                # Re-attribute user_quotas and user_quota_accelerators safely under PRAGMA foreign_keys=ON.
                async with conn.execute(
                    "SELECT 1 FROM user_quotas WHERE owner = ?",
                    (legacy_id,),
                ) as qcur:
                    has_legacy_quota = (await qcur.fetchone()) is not None
                if has_legacy_quota:
                    async with conn.execute(
                        "SELECT accelerator FROM user_quota_accelerators WHERE owner = ?",
                        (legacy_id,),
                    ) as acur:
                        legacy_accs = [str(r[0]) for r in await acur.fetchall()]
                    async with conn.execute(
                        "SELECT 1 FROM user_quotas WHERE owner = ?",
                        (principal_id,),
                    ) as pcur:
                        has_target_quota = (await pcur.fetchone()) is not None
                    if not has_target_quota:
                        await conn.execute(
                            """
                            INSERT INTO user_quotas (
                                owner, compute_enabled, plan_name, daily_cu_cap_uc, period_cu_cap_uc,
                                session_cu_cap_uc, max_concurrent_sessions, max_idle_minutes,
                                max_runtime_minutes, expires_at_ms, access_epoch, source_revision,
                                policy_payload_hash, revision, policy_source, updated_by, updated_at_ms
                            )
                            SELECT
                                ?, compute_enabled, plan_name, daily_cu_cap_uc, period_cu_cap_uc,
                                session_cu_cap_uc, max_concurrent_sessions, max_idle_minutes,
                                max_runtime_minutes, expires_at_ms, access_epoch, source_revision,
                                policy_payload_hash, revision, policy_source, updated_by, updated_at_ms
                            FROM user_quotas
                            WHERE owner = ?
                            """,
                            (principal_id, legacy_id),
                        )
                    for acc in legacy_accs:
                        await conn.execute(
                            "INSERT OR IGNORE INTO user_quota_accelerators (owner, accelerator) VALUES (?, ?)",
                            (principal_id, acc),
                        )
                    await conn.execute(
                        "DELETE FROM user_quotas WHERE owner = ?",
                        (legacy_id,),
                    )

            async with conn.execute(
                "SELECT COALESCE(SUM(consumed_uc), 0) FROM member_usage_ledger"
            ) as cur:
                after_row = await cur.fetchone()
                total_after = int(after_row[0]) if after_row else 0

            if total_before != total_after:
                raise SchemaMigrationError(
                    f"Principal alias re-attribution drifted ledger by {total_after - total_before} microCU"
                )

            return {
                "aliases_recorded": len(cleaned),
                "sessions_updated": sessions_updated,
                "ledger_delta_uc": 0,
            }

    async def close(self, *, deadline_mono: float | None = None) -> None:
        """Bounded graceful shutdown (BP-OPS-BLK-01): stop intake, cancel bg checkpoint, drain/close RO pool,
        budget-gated PRAGMA optimize ONLY (ZERO TRUNCATE on normal runtime shutdown), then close writer."""
        self._closing = True

        def _remaining(default_s: float) -> float:
            if deadline_mono is None:
                return default_s
            return max(0.0, deadline_mono - time.monotonic())

        # 1. Cancel and await background WAL checkpoint task
        cp_task = self._checkpoint_task
        self._checkpoint_task = None
        if cp_task is not None and not cp_task.done():
            cp_task.cancel()
            rem = min(0.25, _remaining(0.25))
            with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError, Exception):
                if rem > 0.0:
                    await asyncio.wait_for(cp_task, timeout=rem)

        # 2. Wait briefly for active RO readers to return to pool, then close all RO pool connections
        if self._active_readers > 0:
            rem = min(0.30, _remaining(0.30))
            if rem > 0.0:
                with contextlib.suppress(asyncio.TimeoutError, Exception):
                    await asyncio.wait_for(self._readers_drained_event.wait(), timeout=rem)

        conns_to_close = list(self._read_pool_conns)
        self._read_pool_conns = []
        self._read_pool = None
        self._read_conn = None
        for rconn in conns_to_close:
            with contextlib.suppress(Exception):
                await rconn.close()

        # 3. Budget-gated PRAGMA optimize ONLY (strictly ZERO TRUNCATE during runtime shutdown!) and close writer
        if self._conn is not None:
            conn = self._conn
            self._conn = None
            rem = _remaining(0.30)
            if rem >= 0.15 and not self._write_lock.locked():
                with contextlib.suppress(asyncio.TimeoutError, Exception):
                    await asyncio.wait_for(conn.execute("PRAGMA busy_timeout=150;"), timeout=0.10)
                    await asyncio.wait_for(conn.execute("PRAGMA optimize;"), timeout=min(0.20, rem))
            with contextlib.suppress(Exception):
                await conn.close()

    async def health_check(self) -> bool:
        if self._conn is None or self._closing:
            return False
        try:
            row = await self.fetchone("SELECT 1 AS ok")
            return bool(row and row.get("ok") == 1)
        except Exception:
            return False

    async def get_pragmas(self) -> dict[str, Any]:
        """Inspect all 10 active SQLite NVMe/WAL PRAGMAs (OP-P2-05)."""
        conn = self.connection
        result: dict[str, Any] = {}
        for pragma in (
            "journal_mode",
            "foreign_keys",
            "busy_timeout",
            "user_version",
            "synchronous",
            "temp_store",
            "cache_size",
            "mmap_size",
            "wal_autocheckpoint",
            "journal_size_limit",
        ):
            async with conn.execute(f"PRAGMA {pragma};") as cur:
                row = await cur.fetchone()
                result[pragma] = row[0] if row else None
        return result

    def get_write_wait_p95_ms(self, *, now_mono: float | None = None) -> float | None:
        """Compute true nearest-rank P95 (`math.ceil(n * 0.95) - 1`) over the trailing 5-minute window."""
        now_t = time.monotonic() if now_mono is None else now_mono
        cutoff = now_t - WRITE_WAIT_WINDOW_S
        while self._write_wait_samples and self._write_wait_samples[0][0] < cutoff:
            self._write_wait_samples.popleft()
        if not self._write_wait_samples:
            return None
        ordered = sorted(sample for _, sample in self._write_wait_samples)
        p95_idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * 0.95) - 1))
        return ordered[p95_idx]

    @staticmethod
    async def _shield_rollback(conn: aiosqlite.Connection) -> None:
        if not conn.in_transaction:
            return
        rollback_task = asyncio.ensure_future(conn.execute("ROLLBACK;"))
        while not rollback_task.done():
            try:
                await asyncio.shield(rollback_task)
            except asyncio.CancelledError:
                continue
            except Exception:
                return

    @staticmethod
    async def _await_shielded(coro: Any) -> Any:
        task = asyncio.ensure_future(coro)
        cancelled: asyncio.CancelledError | None = None
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as exc:
                cancelled = exc
        res = task.result()
        if cancelled is not None:
            raise cancelled
        return res

    @asynccontextmanager
    async def transaction(self, *, immediate: bool = True) -> AsyncIterator[aiosqlite.Connection]:
        """Cancellation-safe SQLite transaction using BEGIN IMMEDIATE by default."""
        if self._closing:
            raise RuntimeError("Database is closing; refusing new write transaction.")
        conn = self.connection
        begin_sql = "BEGIN IMMEDIATE;" if immediate else "BEGIN;"
        t_wait_start = time.monotonic()
        async with self._write_lock:
            t_acquired = time.monotonic()
            wait_ms = round(max(0.0, (t_acquired - t_wait_start) * 1000.0), 3)
            self.last_write_lock_acquire_ms = wait_ms
            self._write_wait_samples.append((t_acquired, wait_ms))
            self.last_write_wait_ms = self.get_write_wait_p95_ms(now_mono=t_acquired)
            if conn.in_transaction:
                await self._shield_rollback(conn)

            began = False
            committed = False
            try:
                t_begin = time.monotonic()
                try:
                    await self._await_shielded(conn.execute(begin_sql))
                except sqlite3.OperationalError as exc:
                    if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                        self.sqlite_busy_total += 1
                    raise
                self.last_begin_immediate_wait_ms = round(
                    max(0.0, (time.monotonic() - t_begin) * 1000.0), 3
                )
                began = True
                yield conn
                try:
                    await self._await_shielded(conn.execute("COMMIT;"))
                    committed = True
                    self.last_write_exec_ms = round(max(0.0, (time.monotonic() - t_acquired) * 1000.0), 3)
                    self._notify_commit()
                except asyncio.CancelledError:
                    if not conn.in_transaction:
                        committed = True
                        self._notify_commit()
                    raise
            except BaseException:
                if (began or conn.in_transaction) and not committed:
                    await self._shield_rollback(conn)
                raise
            finally:
                if not committed and conn.in_transaction:
                    await self._shield_rollback(conn)

    @asynccontextmanager
    async def _borrow_read_conn(self) -> AsyncIterator[aiosqlite.Connection]:
        if self._closing:
            raise RuntimeError("Database is closing; refusing new read query.")
        pool = self._read_pool
        if pool is None:
            async with self._write_lock:
                yield self.connection
            return
        rconn = await pool.get()
        self._active_readers += 1
        self._readers_drained_event.clear()
        try:
            yield rconn
        finally:
            self._active_readers = max(0, self._active_readers - 1)
            if self._active_readers == 0:
                self._readers_drained_event.set()
            if self._read_pool is pool and not self._closing:
                pool.put_nowait(rconn)

    async def fetchone(
        self, sql: str, params: Sequence[Any] | dict[str, Any] = ()
    ) -> dict[str, Any] | None:
        async with self._borrow_read_conn() as conn:
            async with conn.execute(sql, params) as cur:
                row = await cur.fetchone()
                return dict(row) if row is not None else None

    async def fetchall(
        self, sql: str, params: Sequence[Any] | dict[str, Any] = ()
    ) -> list[dict[str, Any]]:
        async with self._borrow_read_conn() as conn:
            async with conn.execute(sql, params) as cur:
                rows = await cur.fetchall()
                return [dict(row) for row in rows]

    async def execute_write(
        self, sql: str, params: Sequence[Any] | dict[str, Any] = ()
    ) -> int:
        async with self.transaction(immediate=True) as conn:
            cur = await conn.execute(sql, params)
            return int(cur.lastrowid or 0)
