"""Async SQLite connection manager enforcing WAL, complete legacy migrations, snapshot-isolated reads, and cancellation-safe BEGIN IMMEDIATE."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import aiosqlite

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def _build_column_migrations(default_scope: str = "mock") -> tuple[tuple[str, str, str], ...]:
    """Complete additive backward-compatible column migrations run BEFORE dependent indexes."""
    safe_scope = "cli" if default_scope == "cli" else "mock"
    scope_def = f"TEXT NOT NULL DEFAULT '{safe_scope}'"
    return (
        # sessions_ledger — full column set so even minimal legacy fixtures support full CRUD/startup
        ("sessions_ledger", "provider_scope", scope_def),
        ("sessions_ledger", "min_vram_gb", "INTEGER NOT NULL DEFAULT 0"),
        ("sessions_ledger", "require_bf16", "INTEGER NOT NULL DEFAULT 0"),
        ("sessions_ledger", "started_at", "INTEGER"),
        ("sessions_ledger", "stopped_at", "INTEGER"),
        ("sessions_ledger", "last_activity_at", "INTEGER"),
        ("sessions_ledger", "last_gpu_busy_at", "INTEGER"),
        ("sessions_ledger", "last_probe_at", "INTEGER"),
        ("sessions_ledger", "last_accounted_at", "INTEGER"),
        ("sessions_ledger", "idle_reset_at", "INTEGER"),
        ("sessions_ledger", "probe_generation", "INTEGER NOT NULL DEFAULT 0"),
        ("sessions_ledger", "external_unmanaged", "INTEGER NOT NULL DEFAULT 0"),
        ("sessions_ledger", "shared_worker", "INTEGER NOT NULL DEFAULT 0"),
        ("sessions_ledger", "allow_scheduler", "INTEGER NOT NULL DEFAULT 0"),
        ("sessions_ledger", "drain_owned", "INTEGER NOT NULL DEFAULT 0"),
        ("sessions_ledger", "gpu_util", "REAL"),
        ("sessions_ledger", "vram_used_mb", "REAL"),
        ("sessions_ledger", "vram_total_mb", "REAL"),
        ("sessions_ledger", "temp_c", "REAL"),
        ("sessions_ledger", "power_w", "REAL"),
        ("sessions_ledger", "idle_since", "INTEGER"),
        ("sessions_ledger", "cu_cap", "REAL"),
        ("sessions_ledger", "stop_reason", "TEXT"),
        ("sessions_ledger", "request_key", "TEXT"),
        ("sessions_ledger", "request_fingerprint", "TEXT"),
        ("sessions_ledger", "error", "TEXT"),
        # cu_snapshots
        ("cu_snapshots", "provider_scope", scope_def),
        ("cu_snapshots", "delta", "REAL NOT NULL DEFAULT 0.0"),
        ("cu_snapshots", "source", "TEXT NOT NULL DEFAULT 'provider'"),
        ("cu_snapshots", "sample_key", "TEXT"),
        # batch_jobs — full column set for minimal legacy fixtures
        ("batch_jobs", "provider_scope", scope_def),
        ("batch_jobs", "started_at", "INTEGER"),
        ("batch_jobs", "finished_at", "INTEGER"),
        ("batch_jobs", "exit_code", "INTEGER"),
        ("batch_jobs", "artifact_checksum", "TEXT"),
        ("batch_jobs", "error", "TEXT"),
        ("batch_jobs", "request_key", "TEXT"),
        ("batch_jobs", "request_fingerprint", "TEXT"),
        ("batch_jobs", "attempt_id", "TEXT"),
        ("batch_jobs", "worker_id", "TEXT"),
        # event_logs
        ("event_logs", "entity_id", "TEXT"),
        ("event_logs", "owner", "TEXT"),
        ("event_logs", "provider_scope", scope_def),
        ("event_logs", "payload_json", "TEXT NOT NULL DEFAULT '{}'"),
    )


# Scope/owner/uniqueness indexes created strictly AFTER column migrations succeed!
_POST_MIGRATION_INDEXES: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_sessions_scope_status ON sessions_ledger(provider_scope, status)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_request_key_uniq ON sessions_ledger(request_key) WHERE request_key IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_cu_snapshots_scope_ts ON cu_snapshots(provider_scope, sampled_at DESC)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_cu_snapshots_sample_key_uniq ON cu_snapshots(sample_key) WHERE sample_key IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_batch_jobs_scope ON batch_jobs(provider_scope, status)",
    "CREATE INDEX IF NOT EXISTS idx_batch_jobs_owner ON batch_jobs(owner, status, priority DESC, created_at ASC)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_batch_jobs_request_key_uniq ON batch_jobs(request_key) WHERE request_key IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_datasets_owner ON datasets(owner, updated_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_event_logs_scope_owner ON event_logs(provider_scope, owner, id DESC)",
)


class Database:
    """Async SQLite manager with isolated reader connection and cancellation-safe BEGIN IMMEDIATE."""

    def __init__(self, db_path: Path | str, *, default_provider_scope: str = "mock") -> None:
        self.db_path = Path(db_path) if str(db_path) != ":memory:" else Path(":memory:")
        self._raw_path = str(db_path)
        self.default_provider_scope = "cli" if default_provider_scope == "cli" else "mock"
        self._conn: aiosqlite.Connection | None = None
        self._read_conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()
        self._read_lock = asyncio.Lock()
        self._write_version: int = 0
        self._on_commit_hooks: list[Callable[[], None]] = []

    @property
    def connection(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected; call await db.connect() first.")
        return self._conn

    @property
    def read_connection(self) -> aiosqlite.Connection:
        if self._read_conn is not None:
            return self._read_conn
        return self.connection

    @property
    def is_connected(self) -> bool:
        return self._conn is not None

    @property
    def is_write_locked(self) -> bool:
        return self._write_lock.locked()

    @property
    def write_version(self) -> int:
        return self._write_version

    def add_commit_hook(self, hook: Callable[[], None]) -> None:
        if hook not in self._on_commit_hooks:
            self._on_commit_hooks.append(hook)

    def _notify_commit(self) -> None:
        self._write_version += 1
        for hook in self._on_commit_hooks:
            with contextlib.suppress(Exception):
                hook()

    async def connect(self) -> None:
        if self._conn is not None:
            return

        if self._raw_path != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        conn = await aiosqlite.connect(self._raw_path, isolation_level=None, timeout=5.0)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL;")
        await conn.execute("PRAGMA foreign_keys=ON;")
        await conn.execute("PRAGMA busy_timeout=5000;")
        await conn.execute("PRAGMA synchronous=NORMAL;")
        await conn.execute("PRAGMA temp_store=MEMORY;")
        await conn.execute("PRAGMA cache_size=-8000;")

        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        # Ordered startup: 1) base tables & base indexes -> 2) additive columns -> 3) post-migration indexes
        await self._apply_schema(conn, schema_sql)
        await self._apply_column_migrations(conn)
        await self._apply_post_migration_indexes(conn)
        await conn.execute("PRAGMA foreign_keys=ON;")
        await conn.execute("PRAGMA busy_timeout=5000;")
        self._conn = conn

        if self._raw_path != ":memory:":
            rconn = await aiosqlite.connect(self._raw_path, isolation_level=None, timeout=5.0)
            rconn.row_factory = aiosqlite.Row
            await rconn.execute("PRAGMA foreign_keys=ON;")
            await rconn.execute("PRAGMA busy_timeout=5000;")
            await rconn.execute("PRAGMA query_only=ON;")
            self._read_conn = rconn
        else:
            self._read_conn = None

    async def _apply_schema(self, conn: aiosqlite.Connection, schema_sql: str) -> None:
        await conn.execute("BEGIN IMMEDIATE;")
        try:
            statements = [stmt.strip() for stmt in schema_sql.split(";") if stmt.strip()]
            for stmt in statements:
                lines = [
                    line for line in stmt.splitlines() if not line.strip().startswith("--")
                ]
                cleaned = "\n".join(lines).strip()
                if cleaned:
                    await conn.execute(cleaned)
            await conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                await conn.execute("ROLLBACK;")
            raise

    async def _apply_column_migrations(self, conn: aiosqlite.Connection) -> None:
        migrations = _build_column_migrations(self.default_provider_scope)
        await conn.execute("BEGIN IMMEDIATE;")
        try:
            cache: dict[str, set[str]] = {}
            for table, column, col_def in migrations:
                if table not in cache:
                    async with conn.execute(f"PRAGMA table_info({table});") as cur:
                        cache[table] = {row[1] for row in await cur.fetchall()}
                if column not in cache[table]:
                    await conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def};")
                    cache[table].add(column)
            await conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                await conn.execute("ROLLBACK;")
            raise

    async def _apply_post_migration_indexes(self, conn: aiosqlite.Connection) -> None:
        await conn.execute("BEGIN IMMEDIATE;")
        try:
            for idx_sql in _POST_MIGRATION_INDEXES:
                await conn.execute(idx_sql)
            await conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                await conn.execute("ROLLBACK;")
            raise

    async def close(self) -> None:
        if self._read_conn is not None:
            rconn = self._read_conn
            self._read_conn = None
            with contextlib.suppress(Exception):
                await rconn.close()
        if self._conn is not None:
            conn = self._conn
            self._conn = None
            await conn.close()

    async def health_check(self) -> bool:
        if self._conn is None:
            return False
        try:
            row = await self.fetchone("SELECT 1 AS ok")
            return bool(row and row.get("ok") == 1)
        except Exception:
            return False

    async def get_pragmas(self) -> dict[str, Any]:
        """Inspect active SQLite PRAGMAs (diagnostics and verification)."""
        conn = self.connection
        result: dict[str, Any] = {}
        for pragma in ("journal_mode", "foreign_keys", "busy_timeout"):
            async with conn.execute(f"PRAGMA {pragma};") as cur:
                row = await cur.fetchone()
                result[pragma] = row[0] if row else None
        return result

    @staticmethod
    async def _shield_rollback(conn: aiosqlite.Connection) -> None:
        """Guarantee ROLLBACK finishes even if the calling task was cancelled mid-transaction."""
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
        """Await a critical SQLite control statement to completion before propagating CancelledError."""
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
        """Cancellation-safe SQLite transaction using BEGIN IMMEDIATE by default.

        Guarantees that cancellation during BEGIN IMMEDIATE, body, or COMMIT never
        leaves an open transaction on the writer connection when releasing `_write_lock`.
        """
        conn = self.connection
        begin_sql = "BEGIN IMMEDIATE;" if immediate else "BEGIN;"
        async with self._write_lock:
            if conn.in_transaction:
                await self._shield_rollback(conn)

            began = False
            committed = False
            try:
                await self._await_shielded(conn.execute(begin_sql))
                began = True
                yield conn
                try:
                    await self._await_shielded(conn.execute("COMMIT;"))
                    committed = True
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

    async def fetchone(
        self, sql: str, params: Sequence[Any] | dict[str, Any] = ()
    ) -> dict[str, Any] | None:
        if self._read_conn is not None:
            async with self._read_lock:
                async with self._read_conn.execute(sql, params) as cur:
                    row = await cur.fetchone()
                    return dict(row) if row is not None else None
        async with self._write_lock:
            async with self.connection.execute(sql, params) as cur:
                row = await cur.fetchone()
                return dict(row) if row is not None else None

    async def fetchall(
        self, sql: str, params: Sequence[Any] | dict[str, Any] = ()
    ) -> list[dict[str, Any]]:
        if self._read_conn is not None:
            async with self._read_lock:
                async with self._read_conn.execute(sql, params) as cur:
                    rows = await cur.fetchall()
                    return [dict(row) for row in rows]
        async with self._write_lock:
            async with self.connection.execute(sql, params) as cur:
                rows = await cur.fetchall()
                return [dict(row) for row in rows]

    async def execute_write(
        self, sql: str, params: Sequence[Any] | dict[str, Any] = ()
    ) -> int:
        """Run a single atomic write statement and return lastrowid."""
        async with self.transaction(immediate=True) as conn:
            cur = await conn.execute(sql, params)
            return int(cur.lastrowid or 0)
