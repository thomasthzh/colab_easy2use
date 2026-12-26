"""L1/L2 SQLite Online Backup API participant, anchored cross-DB snapshots, and backup coordinator."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib
import inspect
import json
import os
import shutil
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, Sequence, runtime_checkable

BackupLevel = Literal["L1", "L2"]

DEFAULT_BACKUP_PAGES_PER_STEP: int = 256
DEFAULT_BACKUP_SLEEP_SEC: float = 0.05
DEFAULT_BARRIER_TIMEOUT_MS: int = 250
MIN_BACKUP_FREE_BYTES: int = 2 * 1024 * 1024 * 1024  # 2 GiB minimum free-space guard
L1_DEFAULT_RETENTION_COUNT: int = 6
UPGRADE_CHECKPOINT_RETENTION_COUNT: int = 3
RESTORE_TX_LOG_FILENAME: str = ".restore_tx.json"
RESTORE_TX_STATES: tuple[str, ...] = (
    "PREPARED",
    "ALL_STAGED_AND_VERIFIED",
    "SWAPPING",
    "ALL_SWAPPED",
    "POSTCHECKED",
    "COMMITTED",
)
REQUIRED_PLUGIN_PARTICIPANTS: frozenset[str] = frozenset({"workbench", "members"})


class BackupError(Exception):
    """Base exception for online backup, verification, and restore operations."""


class BackupBarrierTimeoutError(BackupError):
    """Raised when a participant cannot acquire a write barrier within timeout_ms."""


class BackupVerificationError(BackupError):
    """Raised when SHA-256, integrity_check, or foreign_key_check fails on a backup artifact."""


class BackupRestoreError(BackupError):
    """Raised when restoring a backup artifact fails validation or atomic swap."""


def restore_tx_log_path(base_dir: Path) -> Path:
    return Path(base_dir) / RESTORE_TX_LOG_FILENAME


def read_restore_tx_log(base_dir: Path) -> dict[str, Any] | None:
    log_file = restore_tx_log_path(base_dir)
    if not log_file.is_file():
        return None
    try:
        data = json.loads(log_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return {"state": "CORRUPT", "path": str(log_file)}


def has_incomplete_restore_log(*dirs: Path) -> bool:
    """Return True if any target directory contains an unfinished restore transaction log."""
    seen: set[Path] = set()
    for raw_dir in dirs:
        if raw_dir is None:
            continue
        d = Path(raw_dir)
        if str(d) == ":memory:":
            continue
        try:
            resolved = d.resolve()
        except OSError:
            resolved = d
        if resolved in seen:
            continue
        seen.add(resolved)
        tx = read_restore_tx_log(resolved)
        if tx is not None and str(tx.get("state") or "") != "COMMITTED":
            return True
    return False


def _fsync_file(path: Path) -> None:
    """Fsync a regular file on disk before atomic os.replace."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _fsync_dir(dir_path: Path) -> None:
    """Fsync a parent directory on POSIX so atomic renames survive power loss."""
    if os.name != "posix":
        return
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _fsync_file_and_dir(path: Path) -> None:
    _fsync_file(path)
    _fsync_dir(path.parent)


def _atomic_write_text_durable(dest: Path, text: str) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, dest)
    _fsync_dir(dest.parent)


def _write_restore_tx_log_atomic(base_dir: Path, payload: dict[str, Any]) -> Path:
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    log_file = restore_tx_log_path(base_dir)
    _atomic_write_text_durable(log_file, json.dumps(payload, indent=2, sort_keys=True))
    return log_file


def discover_offline_backup_participants(
    settings: Any,
    *,
    db_path_override: Path | None = None,
    require_plugin_members: bool = False,
) -> tuple[BackupParticipant, ...]:
    """Discover offline SQLite backup participants without starting background services (BE-04).

    Track A never imports any private module name; when auth_mode == 'plugin', it dynamically
    inspects the configured `settings.auth_plugin` module for a public offline participant hook:
    - `discover_backup_participants(settings)`
    - `get_offline_backup_participants(settings)`
    - `create_offline_backup_participant(settings)`
    """
    db_path = Path(db_path_override) if db_path_override is not None else Path(settings.db_path)
    participants: dict[str, BackupParticipant] = {
        "workbench": SQLiteBackupParticipant(db_path=db_path, participant_name="workbench")
    }

    auth_mode = str(getattr(settings, "auth_mode", "none") or "none").strip().lower()
    auth_plugin = str(getattr(settings, "auth_plugin", "") or "").strip()
    if auth_mode == "plugin" and auth_plugin:
        from ..auth.plugin import _is_file_spec, _load_module_from_file

        if ":" in auth_plugin:
            lhs, rhs = auth_plugin.rsplit(":", 1)
            if len(lhs.strip()) == 1 and lhs.strip().isalpha() and rhs.startswith(("\\", "/")):
                target = auth_plugin.strip()
            else:
                target = lhs.strip()
        else:
            target = auth_plugin.strip()

        if target:
            try:
                if _is_file_spec(target):
                    mod = _load_module_from_file(target)
                else:
                    mod = importlib.import_module(target)
            except Exception as exc:
                if require_plugin_members:
                    raise BackupError(
                        f"Failed to import configured auth plugin module '{target}' for offline backup discovery: {exc}"
                    ) from exc
                mod = None
            if mod is not None:
                hook = (
                    getattr(mod, "discover_backup_participants", None)
                    or getattr(mod, "get_offline_backup_participants", None)
                    or getattr(mod, "get_backup_participants", None)
                    or getattr(mod, "create_offline_backup_participant", None)
                )
                if callable(hook):
                    sig = inspect.signature(hook)
                    if len(sig.parameters) == 0:
                        discovered = hook()
                    else:
                        discovered = hook(settings)
                    if isinstance(discovered, BackupParticipant):
                        discovered_list = [discovered]
                    elif isinstance(discovered, (list, tuple, set)):
                        discovered_list = list(discovered)
                    else:
                        discovered_list = []
                    for item in discovered_list:
                        if isinstance(item, BackupParticipant):
                            participants[item.participant_name] = item

    if require_plugin_members and "members" not in participants:
        raise BackupError(
            "Plugin mode requires offline 'members' backup participant (fail-closed: only found "
            f"{sorted(participants.keys())})"
        )
    return tuple(participants[name] for name in sorted(participants))


@dataclass(frozen=True)
class BackupArtifact:
    """Verified online backup artifact emitted by a BackupParticipant."""

    participant_name: str
    artifact_path: Path
    sha256: str
    size_bytes: int
    schema_version: int
    snapshot_epoch: str
    integrity_ok: bool
    foreign_keys_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "participant_name": self.participant_name,
            "artifact_path": str(self.artifact_path),
            "sha256": self.sha256,
            "size_bytes": int(self.size_bytes),
            "schema_version": int(self.schema_version),
            "snapshot_epoch": self.snapshot_epoch,
            "integrity_ok": bool(self.integrity_ok),
            "foreign_keys_ok": bool(self.foreign_keys_ok),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BackupArtifact:
        return cls(
            participant_name=str(data["participant_name"]),
            artifact_path=Path(str(data["artifact_path"])),
            sha256=str(data["sha256"]),
            size_bytes=int(data["size_bytes"]),
            schema_version=int(data["schema_version"]),
            snapshot_epoch=str(data["snapshot_epoch"]),
            integrity_ok=bool(data["integrity_ok"]),
            foreign_keys_ok=bool(data["foreign_keys_ok"]),
        )


@dataclass(frozen=True)
class BackupManifest:
    """Atomic manifest describing an L1 single-DB or L2 coordinated cross-DB snapshot."""

    snapshot_epoch: str
    level: BackupLevel
    created_at_ms: int
    artifacts: tuple[BackupArtifact, ...]
    recovery_epoch: str | None = None
    complete: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_epoch": self.snapshot_epoch,
            "level": self.level,
            "created_at_ms": int(self.created_at_ms),
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
            "recovery_epoch": self.recovery_epoch,
            "complete": bool(self.complete),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BackupManifest:
        raw_artifacts = data.get("artifacts") or []
        return cls(
            snapshot_epoch=str(data["snapshot_epoch"]),
            level=data["level"],
            created_at_ms=int(data["created_at_ms"]),
            artifacts=tuple(BackupArtifact.from_dict(item) for item in raw_artifacts),
            recovery_epoch=(
                str(data["recovery_epoch"]) if data.get("recovery_epoch") is not None else None
            ),
            complete=bool(data.get("complete", False)),
        )


@runtime_checkable
class BackupParticipant(Protocol):
    """SQLite Online Backup API participant with anchored cross-DB read-snapshot support.

    L2 coordinated backup flow:
    1. Acquire write barriers on all participants (<= 250ms, preemptible by emergency stop).
    2. Open an anchored read snapshot (`BEGIN DEFERRED; SELECT 1;`) on every participant.
    3. Release write barriers immediately so normal business writes resume.
    4. Execute chunked `sqlite3.Connection.backup()` from the anchored snapshot connection.
    5. Verify `integrity_check`, `foreign_key_check`, and SHA-256 digest before marking COMPLETE.
    """

    participant_name: str

    async def acquire_write_barrier(self, epoch: str, timeout_ms: int = DEFAULT_BARRIER_TIMEOUT_MS) -> None: ...

    async def open_anchored_read_snapshot(self, epoch: str) -> Any:
        """Open a read-only SQLite connection anchored via `BEGIN DEFERRED; SELECT 1;`."""
        ...

    async def release_write_barrier(self, epoch: str) -> None: ...

    async def create_online_backup_from_snapshot(
        self,
        snapshot_conn: Any,
        target_dir: Path,
        epoch: str,
        pages_per_step: int = DEFAULT_BACKUP_PAGES_PER_STEP,
        sleep_sec: float = DEFAULT_BACKUP_SLEEP_SEC,
    ) -> BackupArtifact: ...

    async def verify_backup(self, artifact: BackupArtifact) -> bool: ...

    async def restore_from_backup(
        self,
        artifact: BackupArtifact,
        *,
        rotate_recovery_epoch: bool = True,
    ) -> None: ...


@runtime_checkable
class BackupCoordinator(Protocol):
    """Orchestrates L1 periodic and L2 write-barrier anchored cross-DB online backups."""

    def register_participant(self, participant: BackupParticipant) -> None: ...

    async def run_l1_backup(self, target_dir: Path, *, epoch: str | None = None) -> BackupManifest: ...

    async def run_l2_coordinated_backup(
        self,
        target_dir: Path,
        *,
        epoch: str | None = None,
        barrier_timeout_ms: int = DEFAULT_BARRIER_TIMEOUT_MS,
    ) -> BackupManifest: ...

    async def verify_manifest(self, manifest_path: Path) -> bool: ...

    async def restore_manifest(
        self,
        manifest_path: Path,
        *,
        rotate_recovery_epoch: bool = True,
    ) -> None: ...


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sqlite_ro_uri(db_path: Path) -> str:
    resolved = db_path.resolve()
    posix = resolved.as_posix()
    if os.name == "nt" and not posix.startswith("/"):
        posix = "/" + posix
    return f"file:{posix}?mode=ro"


def _verify_sqlite_file_sync(
    db_file: Path, expected_sha256: str | None = None
) -> tuple[bool, bool, int, str, int]:
    if not db_file.is_file():
        return False, False, 0, "", 0
    actual_sha = _file_sha256(db_file)
    size_bytes = db_file.stat().st_size
    if expected_sha256 and actual_sha != expected_sha256:
        return False, False, 0, actual_sha, size_bytes

    conn = sqlite3.connect(_sqlite_ro_uri(db_file), uri=True, timeout=5.0)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        integrity_rows = conn.execute("PRAGMA integrity_check;").fetchall()
        integrity_ok = integrity_rows == [("ok",)]
        fk_rows = conn.execute("PRAGMA foreign_key_check;").fetchall()
        fk_ok = len(fk_rows) == 0
        uv_row = conn.execute("PRAGMA user_version;").fetchone()
        schema_version = int(uv_row[0]) if uv_row else 0
        return integrity_ok, fk_ok, schema_version, actual_sha, size_bytes
    finally:
        conn.close()


def _open_anchored_snapshot_sync(db_path: Path, *, timeout_ms: int = 5000) -> sqlite3.Connection:
    eff_ms = max(10, int(timeout_ms))
    conn = sqlite3.connect(
        _sqlite_ro_uri(db_path),
        uri=True,
        isolation_level=None,
        timeout=max(0.05, eff_ms / 1000.0),
        check_same_thread=False,
    )
    try:
        conn.execute(f"PRAGMA busy_timeout = {eff_ms};")
        conn.execute("PRAGMA query_only = ON;")
        # Establish an anchored WAL read snapshot at the exact barrier point.
        # Reading sqlite_master forces SQLite WAL to acquire a real read-mark immediately (pure SELECT 1 defers it).
        conn.execute("BEGIN DEFERRED;")
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1;").fetchone()
        return conn
    except BaseException:
        with contextlib.suppress(Exception):
            conn.execute("ROLLBACK;")
        with contextlib.suppress(Exception):
            conn.close()
        raise


def _close_sqlite_conn_sync(conn: sqlite3.Connection | None) -> None:
    if conn is None:
        return
    with contextlib.suppress(Exception):
        conn.execute("ROLLBACK;")
    with contextlib.suppress(Exception):
        conn.close()


def _online_backup_from_snapshot_sync(
    snapshot_conn: sqlite3.Connection,
    dest_path: Path,
    *,
    pages_per_step: int,
    sleep_sec: float,
) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    dst_conn = sqlite3.connect(str(tmp_path), timeout=10.0)
    try:
        snapshot_conn.backup(
            dst_conn,
            pages=max(1, int(pages_per_step)),
            sleep=max(0.0, float(sleep_sec)),
        )
        dst_conn.commit()
    finally:
        dst_conn.close()
        _close_sqlite_conn_sync(snapshot_conn)
    _fsync_file(tmp_path)
    os.replace(tmp_path, dest_path)
    _fsync_dir(dest_path.parent)


def _rotate_recovery_epoch_sync(db_path: Path, new_epoch: str) -> None:
    """Persist rotated recovery_epoch inside settings table if present."""
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    try:
        has_settings = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='settings'"
        ).fetchone()
        if has_settings is not None:
            ts = int(time.time() * 1000)
            payload = json.dumps({"recovery_epoch": new_epoch, "rotated_at_ms": ts})
            for scope_prefix in ("mock::", "cli::"):
                conn.execute(
                    """
                    INSERT INTO settings (key, value_json, revision, updated_at)
                    VALUES (?, ?, 1, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        revision = settings.revision + 1,
                        updated_at = excluded.updated_at
                    """,
                    (f"{scope_prefix}_recovery_epoch", payload, ts),
                )
            conn.commit()
    finally:
        conn.close()


class SQLiteBackupParticipant:
    """Concrete L1/L2 SQLite WAL BackupParticipant for workbench.db (or any SQLite DB)."""

    def __init__(
        self,
        *,
        participant_name: str = "workbench",
        db_path: Path | str,
        database: Any | None = None,
    ) -> None:
        self.participant_name = participant_name
        self.db_path = Path(db_path)
        self._database = database
        self._local_barrier_lock = asyncio.Lock()
        self._barrier_epoch: str | None = None
        self._ext_barrier_conn: sqlite3.Connection | None = None
        self._pending_reclaim_tasks: set[asyncio.Task[Any]] = set()

    def _schedule_late_conn_reclaim(self, task: asyncio.Task[sqlite3.Connection]) -> None:
        """Deterministically rollback & close any SQLite connection returned late after cancel/timeout (BP-OPS-BLK-03)."""
        def _on_done(fut: asyncio.Future[sqlite3.Connection]) -> None:
            if fut.cancelled():
                return
            try:
                late_conn = fut.result()
            except Exception:
                return
            if late_conn is None:
                return
            try:
                loop = asyncio.get_running_loop()
                reclaim_task = loop.create_task(asyncio.to_thread(_close_sqlite_conn_sync, late_conn))
                self._pending_reclaim_tasks.add(reclaim_task)
                reclaim_task.add_done_callback(self._pending_reclaim_tasks.discard)
            except RuntimeError:
                _close_sqlite_conn_sync(late_conn)

        if task.done():
            _on_done(task)
        else:
            task.add_done_callback(_on_done)

    async def acquire_write_barrier(
        self,
        epoch: str,
        timeout_ms: int = DEFAULT_BARRIER_TIMEOUT_MS,
        *,
        deadline_mono: float | None = None,
    ) -> None:
        """Leak-proof write-barrier acquisition with in-task asyncio.timeout_at & late to_thread reclamation (BP-OPS-BLK-03)."""
        if not epoch or not isinstance(epoch, str):
            raise ValueError("acquire_write_barrier requires a non-empty string epoch")

        eff_deadline = (
            deadline_mono
            if deadline_mono is not None
            else (time.monotonic() + max(0.01, float(timeout_ms) / 1000.0))
        )
        if self._database is not None and hasattr(self._database, "acquire_write_barrier"):
            db_acq = self._database.acquire_write_barrier
            sig = inspect.signature(db_acq)
            try:
                if "deadline_mono" in sig.parameters:
                    await db_acq(epoch, deadline_mono=eff_deadline)
                elif "timeout_s" in sig.parameters:
                    await db_acq(epoch, timeout_s=max(0.001, eff_deadline - time.monotonic()))
                else:
                    async with asyncio.timeout_at(eff_deadline):
                        await db_acq(epoch)
                self._barrier_epoch = epoch
                return
            except (asyncio.TimeoutError, TimeoutError) as exc:
                raise BackupBarrierTimeoutError(
                    f"Participant '{self.participant_name}' write barrier timed out after {timeout_ms}ms"
                ) from exc

        local_acquired = False
        ext_task: asyncio.Task[sqlite3.Connection] | None = None
        try:
            async with asyncio.timeout_at(eff_deadline):
                await self._local_barrier_lock.acquire()
                local_acquired = True
                self._barrier_epoch = epoch

                if str(self.db_path) != ":memory:" and self.db_path.is_file():
                    rem_ms = max(10, int((eff_deadline - time.monotonic()) * 1000))

                    def _open_ext_barrier(busy_ms: int) -> sqlite3.Connection:
                        conn = sqlite3.connect(
                            str(self.db_path),
                            timeout=max(0.05, busy_ms / 1000.0),
                            isolation_level=None,
                            check_same_thread=False,
                        )
                        try:
                            conn.execute(f"PRAGMA busy_timeout = {busy_ms};")
                            conn.execute("BEGIN IMMEDIATE;")
                            return conn
                        except BaseException:
                            _close_sqlite_conn_sync(conn)
                            raise

                    ext_task = asyncio.create_task(asyncio.to_thread(_open_ext_barrier, rem_ms))
                    self._ext_barrier_conn = await ext_task
        except BaseException as exc:
            if ext_task is not None:
                if ext_task.done():
                    if not ext_task.cancelled():
                        with contextlib.suppress(Exception):
                            late = ext_task.result()
                            if late is not None and late is not self._ext_barrier_conn:
                                _close_sqlite_conn_sync(late)
                else:
                    self._schedule_late_conn_reclaim(ext_task)
            ext_conn = self._ext_barrier_conn
            self._ext_barrier_conn = None
            if ext_conn is not None:
                _close_sqlite_conn_sync(ext_conn)
            if local_acquired and self._barrier_epoch == epoch:
                self._barrier_epoch = None
                if self._local_barrier_lock.locked():
                    self._local_barrier_lock.release()
            if isinstance(exc, (asyncio.TimeoutError, TimeoutError, sqlite3.OperationalError)):
                raise BackupBarrierTimeoutError(
                    f"Participant '{self.participant_name}' write barrier timed out after {timeout_ms}ms"
                ) from exc
            raise

    async def open_anchored_read_snapshot(
        self,
        epoch: str,
        *,
        deadline_mono: float | None = None,
    ) -> sqlite3.Connection:
        if str(self.db_path) == ":memory:" or not self.db_path.is_file():
            raise BackupError(
                f"Participant '{self.participant_name}' requires a file-backed SQLite DB: {self.db_path}"
            )
        rem_ms = (
            max(10, int((deadline_mono - time.monotonic()) * 1000))
            if deadline_mono is not None
            else 5000
        )
        snap_task = asyncio.create_task(
            asyncio.to_thread(_open_anchored_snapshot_sync, self.db_path, timeout_ms=rem_ms)
        )
        try:
            if deadline_mono is not None:
                async with asyncio.timeout_at(deadline_mono):
                    return await snap_task
            return await snap_task
        except BaseException as exc:
            self._schedule_late_conn_reclaim(snap_task)
            if isinstance(exc, (asyncio.TimeoutError, TimeoutError, sqlite3.OperationalError)):
                raise BackupBarrierTimeoutError(
                    f"Participant '{self.participant_name}' snapshot anchor timed out"
                ) from exc
            raise

    async def release_write_barrier(self, epoch: str) -> None:
        """Release write barrier strictly when `epoch` is non-empty and matches active holder (BP-OPS-BLK-03)."""
        if not epoch or not isinstance(epoch, str):
            return
        if self._database is not None and hasattr(self._database, "release_write_barrier"):
            if self._barrier_epoch == epoch:
                self._barrier_epoch = None
            await self._database.release_write_barrier(epoch)
            return
        if self._barrier_epoch != epoch:
            return
        ext_conn = self._ext_barrier_conn
        self._ext_barrier_conn = None
        self._barrier_epoch = None
        if ext_conn is not None:
            await asyncio.to_thread(_close_sqlite_conn_sync, ext_conn)
        if self._local_barrier_lock.locked():
            self._local_barrier_lock.release()

    async def copy_snapshot_to_file(
        self,
        snapshot_conn: Any,
        target_dir: Path,
        epoch: str,
        pages_per_step: int = DEFAULT_BACKUP_PAGES_PER_STEP,
        sleep_sec: float = DEFAULT_BACKUP_SLEEP_SEC,
    ) -> Path:
        """Phase 1 (copy-all): Copy anchored snapshot pages and immediately close source WAL read-mark."""
        dest_file = Path(target_dir) / f"{self.participant_name}_{epoch}.sqlite3"
        await asyncio.to_thread(
            _online_backup_from_snapshot_sync,
            snapshot_conn,
            dest_file,
            pages_per_step=pages_per_step,
            sleep_sec=sleep_sec,
        )
        return dest_file

    async def verify_copied_file(self, dest_file: Path, epoch: str) -> BackupArtifact:
        """Phase 2 (verify-all): Run integrity_check, foreign_key_check & SHA-256 on copied artifact."""
        integrity_ok, fk_ok, schema_ver, sha, size_bytes = await asyncio.to_thread(
            _verify_sqlite_file_sync, dest_file
        )
        artifact = BackupArtifact(
            participant_name=self.participant_name,
            artifact_path=dest_file,
            sha256=sha,
            size_bytes=size_bytes,
            schema_version=schema_ver,
            snapshot_epoch=epoch,
            integrity_ok=integrity_ok,
            foreign_keys_ok=fk_ok,
        )
        if not (integrity_ok and fk_ok):
            raise BackupVerificationError(
                f"Backup verification failed for '{self.participant_name}': "
                f"integrity_ok={integrity_ok}, foreign_keys_ok={fk_ok}"
            )
        return artifact

    async def create_online_backup_from_snapshot(
        self,
        snapshot_conn: Any,
        target_dir: Path,
        epoch: str,
        pages_per_step: int = DEFAULT_BACKUP_PAGES_PER_STEP,
        sleep_sec: float = DEFAULT_BACKUP_SLEEP_SEC,
    ) -> BackupArtifact:
        dest_file = await self.copy_snapshot_to_file(
            snapshot_conn,
            target_dir,
            epoch,
            pages_per_step=pages_per_step,
            sleep_sec=sleep_sec,
        )
        return await self.verify_copied_file(dest_file, epoch)

    async def verify_backup(self, artifact: BackupArtifact) -> bool:
        integrity_ok, fk_ok, _ver, _sha, _size = await asyncio.to_thread(
            _verify_sqlite_file_sync,
            Path(artifact.artifact_path),
            artifact.sha256,
        )
        return bool(integrity_ok and fk_ok)

    async def restore_from_backup(
        self,
        artifact: BackupArtifact,
        *,
        rotate_recovery_epoch: bool = True,
        recovery_epoch: str | None = None,
    ) -> None:
        src = Path(artifact.artifact_path)
        ok = await self.verify_backup(artifact)
        if not ok:
            raise BackupRestoreError(
                f"Refusing to restore unverified/corrupt artifact for '{self.participant_name}': {src}"
            )

        was_connected = bool(
            self._database is not None and getattr(self._database, "is_connected", False)
        )
        if was_connected and hasattr(self._database, "close"):
            await self._database.close()

        def _swap_sync() -> str:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            staged = self.db_path.with_suffix(self.db_path.suffix + ".restore_tmp")
            shutil.copy2(src, staged)
            _fsync_file(staged)
            # Remove stale WAL/SHM sidecars so SQLite never replays old WAL frames onto restored DB.
            for suffix in ("-wal", "-shm"):
                sidecar = Path(str(self.db_path) + suffix)
                if sidecar.exists():
                    sidecar.unlink()
            os.replace(staged, self.db_path)
            _fsync_dir(self.db_path.parent)
            new_epoch = recovery_epoch or f"rec_{uuid.uuid4().hex[:12]}"
            if rotate_recovery_epoch:
                _rotate_recovery_epoch_sync(self.db_path, new_epoch)
            return new_epoch

        await asyncio.to_thread(_swap_sync)

        if was_connected and hasattr(self._database, "connect"):
            await self._database.connect()


class LocalBackupCoordinator:
    """Orchestrates L1 periodic and L2 write-barrier anchored snapshots with atomic manifests."""

    def __init__(
        self,
        participants: tuple[BackupParticipant, ...] = (),
        *,
        min_free_bytes: int = MIN_BACKUP_FREE_BYTES,
        enforce_disk_space: bool = False,
        l1_retention: int = L1_DEFAULT_RETENTION_COUNT,
    ) -> None:
        self._participants: dict[str, BackupParticipant] = {
            p.participant_name: p for p in participants
        }
        self._min_free_bytes = min_free_bytes
        self._enforce_disk_space = enforce_disk_space
        self._l1_retention = max(1, int(l1_retention))
        self.last_backup_barrier_ms: float | None = None
        self.last_backup_completed_at_ms: int | None = None

    def register_participant(self, participant: BackupParticipant) -> None:
        self._participants[participant.participant_name] = participant

    def _check_free_space(self, target_dir: Path) -> None:
        if not self._enforce_disk_space:
            return
        target_dir.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(target_dir)
        db_total = 0
        for p in self._participants.values():
            db_path = getattr(p, "db_path", None)
            if isinstance(db_path, Path) and db_path.is_file():
                main_sz = db_path.stat().st_size
                wal_path = Path(f"{db_path}-wal")
                wal_sz = wal_path.stat().st_size if wal_path.is_file() else 0
                logical_sz = main_sz
                with contextlib.suppress(Exception):
                    rconn = sqlite3.connect(_sqlite_ro_uri(db_path), uri=True, timeout=1.0)
                    try:
                        pc = int(rconn.execute("PRAGMA page_count;").fetchone()[0])
                        ps = int(rconn.execute("PRAGMA page_size;").fetchone()[0])
                        logical_sz = max(main_sz, pc * ps)
                    finally:
                        rconn.close()
                db_total += logical_sz + wal_sz
        required = max(self._min_free_bytes, db_total * 2)
        if usage.free < required:
            raise BackupError(
                f"Insufficient disk space for backup: free={usage.free} < required={required}"
            )

    @staticmethod
    def _write_manifest_atomic(snapshot_dir: Path, manifest: BackupManifest) -> Path:
        manifest_path = snapshot_dir / "manifest.json"
        serialized = manifest.to_dict()
        # Attach portable relative_path alongside artifact_path for directory-move resilience (BE-04).
        snap_resolved = snapshot_dir.resolve()
        for art in serialized.get("artifacts") or ():
            raw = Path(str(art.get("artifact_path") or ""))
            try:
                art["relative_path"] = raw.resolve().relative_to(snap_resolved).as_posix()
            except Exception:
                art["relative_path"] = raw.name or str(raw)
        _atomic_write_text_durable(
            manifest_path, json.dumps(serialized, indent=2, sort_keys=True)
        )
        if manifest.complete:
            _atomic_write_text_durable(
                snapshot_dir / "COMPLETE", manifest.snapshot_epoch + "\n"
            )
        return manifest_path

    def _prune_l1_snapshots(self, base_dir: Path) -> None:
        l1_dirs = sorted(
            [
                d
                for d in base_dir.iterdir()
                if d.is_dir() and d.name.startswith("L1_") and (d / "COMPLETE").is_file()
            ],
            key=lambda p: p.name,
        )
        excess = len(l1_dirs) - self._l1_retention
        for old_dir in l1_dirs[: max(0, excess)]:
            shutil.rmtree(old_dir, ignore_errors=True)

    async def run_l1_backup(
        self,
        target_dir: Path,
        *,
        epoch: str | None = None,
        pages_per_step: int = DEFAULT_BACKUP_PAGES_PER_STEP,
        sleep_sec: float = DEFAULT_BACKUP_SLEEP_SEC,
    ) -> BackupManifest:
        if not self._participants:
            raise BackupError("No BackupParticipant registered")
        base_dir = Path(target_dir)
        self._check_free_space(base_dir)
        ts = int(time.time() * 1000)
        snap_epoch = epoch or f"{ts}_{uuid.uuid4().hex[:8]}"
        snap_dir = base_dir / f"L1_{snap_epoch}"
        snap_dir.mkdir(parents=True, exist_ok=True)

        artifacts: list[BackupArtifact] = []
        for participant in self._participants.values():
            snap_conn = await participant.open_anchored_read_snapshot(snap_epoch)
            artifact = await participant.create_online_backup_from_snapshot(
                snap_conn,
                snap_dir,
                snap_epoch,
                pages_per_step=pages_per_step,
                sleep_sec=sleep_sec,
            )
            artifacts.append(artifact)

        manifest = BackupManifest(
            snapshot_epoch=snap_epoch,
            level="L1",
            created_at_ms=ts,
            artifacts=tuple(artifacts),
            complete=True,
        )
        self._write_manifest_atomic(snap_dir, manifest)
        self._prune_l1_snapshots(base_dir)
        return manifest

    async def run_l2_coordinated_backup(
        self,
        target_dir: Path,
        *,
        epoch: str | None = None,
        barrier_timeout_ms: int = DEFAULT_BARRIER_TIMEOUT_MS,
        pages_per_step: int = DEFAULT_BACKUP_PAGES_PER_STEP,
        sleep_sec: float = DEFAULT_BACKUP_SLEEP_SEC,
    ) -> BackupManifest:
        if not self._participants:
            raise BackupError("No BackupParticipant registered")
        base_dir = Path(target_dir)
        self._check_free_space(base_dir)
        ts = int(time.time() * 1000)
        snap_epoch = epoch or f"{ts}_{uuid.uuid4().hex[:8]}"
        snap_dir = base_dir / f"L2_{snap_epoch}"
        snap_dir.mkdir(parents=True, exist_ok=True)

        ordered = [self._participants[name] for name in sorted(self._participants)]
        acquired: list[BackupParticipant] = []
        snapshots: dict[str, Any] = {}

        # Step 1 & 2: Acquire write barriers & open anchored read snapshots under ONE shared monotonic 250ms deadline,
        # then immediately release barriers so normal writes resume before backup copies pages (BP-OPS-BLK-03 / OP-P1-06).
        barrier_t0 = time.monotonic()
        shared_deadline = barrier_t0 + max(0.01, float(barrier_timeout_ms) / 1000.0)
        barriers_released = False
        try:
            for participant in ordered:
                rem_ms = max(1, int((shared_deadline - time.monotonic()) * 1000))
                acq_fn = participant.acquire_write_barrier
                acq_sig = inspect.signature(acq_fn)
                try:
                    if "deadline_mono" in acq_sig.parameters:
                        await acq_fn(snap_epoch, timeout_ms=rem_ms, deadline_mono=shared_deadline)
                    else:
                        await acq_fn(snap_epoch, timeout_ms=rem_ms)
                except BaseException:
                    # Clean up even if cancellation landed right after participant acquired its lock before append.
                    with contextlib.suppress(Exception):
                        await asyncio.shield(participant.release_write_barrier(snap_epoch))
                    raise
                acquired.append(participant)

            for participant in ordered:
                open_fn = participant.open_anchored_read_snapshot
                open_sig = inspect.signature(open_fn)
                if "deadline_mono" in open_sig.parameters:
                    snap_conn = await open_fn(snap_epoch, deadline_mono=shared_deadline)
                else:
                    snap_conn = await open_fn(snap_epoch)
                snapshots[participant.participant_name] = snap_conn
        except BaseException:
            for conn in list(snapshots.values()):
                _close_sqlite_conn_sync(conn)
            snapshots.clear()
            for participant in reversed(acquired):
                with contextlib.suppress(Exception):
                    await asyncio.shield(participant.release_write_barrier(snap_epoch))
            barriers_released = True
            raise
        finally:
            if not barriers_released and acquired:
                for participant in reversed(acquired):
                    with contextlib.suppress(Exception):
                        await asyncio.shield(participant.release_write_barrier(snap_epoch))
                barriers_released = True
            self.last_backup_barrier_ms = round(max(0.0, (time.monotonic() - barrier_t0) * 1000.0), 3)

        # Step 4 & 5: Two-phase copy-all (releasing every WAL read-mark first!) -> verify-all -> publish manifest (OP-P1-06).
        copied_files: list[tuple[BackupParticipant, Path]] = []
        artifacts: list[BackupArtifact] = []
        try:
            for participant in ordered:
                snap_conn = snapshots.pop(participant.participant_name)
                copy_fn = getattr(participant, "copy_snapshot_to_file", None)
                verify_fn = getattr(participant, "verify_copied_file", None)
                if callable(copy_fn) and callable(verify_fn):
                    dest_file = await copy_fn(
                        snap_conn,
                        snap_dir,
                        snap_epoch,
                        pages_per_step=pages_per_step,
                        sleep_sec=sleep_sec,
                    )
                    copied_files.append((participant, dest_file))
                else:
                    artifact = await participant.create_online_backup_from_snapshot(
                        snap_conn,
                        snap_dir,
                        snap_epoch,
                        pages_per_step=pages_per_step,
                        sleep_sec=sleep_sec,
                    )
                    artifacts.append(artifact)
            for participant, dest_file in copied_files:
                artifact = await participant.verify_copied_file(dest_file, snap_epoch)  # type: ignore[attr-defined]
                artifacts.append(artifact)
        except BaseException:
            for conn in list(snapshots.values()):
                _close_sqlite_conn_sync(conn)
            snapshots.clear()
            raise

        manifest = BackupManifest(
            snapshot_epoch=snap_epoch,
            level="L2",
            created_at_ms=ts,
            artifacts=tuple(artifacts),
            complete=True,
        )
        self._write_manifest_atomic(snap_dir, manifest)
        self.last_backup_completed_at_ms = int(time.time() * 1000)
        return manifest

    _PARTICIPANT_ALIASES: dict[str, str] = {
        "core": "workbench",
        "workbench": "core",
    }

    def _resolve_participant(self, participant_name: str) -> BackupParticipant | None:
        participant = self._participants.get(participant_name)
        if participant is None and participant_name in self._PARTICIPANT_ALIASES:
            participant = self._participants.get(self._PARTICIPANT_ALIASES[participant_name])
        return participant

    @staticmethod
    def _resolve_artifact_for_manifest(
        artifact: BackupArtifact, manifest_path: Path
    ) -> BackupArtifact:
        raw_path = Path(artifact.artifact_path)
        if raw_path.is_file():
            return artifact
        candidates = [
            manifest_path.parent / raw_path,
            manifest_path.parent / raw_path.name,
        ]
        for cand in candidates:
            if cand.is_file():
                return BackupArtifact(
                    participant_name=artifact.participant_name,
                    artifact_path=cand.resolve(),
                    sha256=artifact.sha256,
                    size_bytes=artifact.size_bytes,
                    schema_version=artifact.schema_version,
                    snapshot_epoch=artifact.snapshot_epoch,
                    integrity_ok=artifact.integrity_ok,
                    foreign_keys_ok=artifact.foreign_keys_ok,
                )
        return artifact

    async def verify_manifest(
        self,
        manifest_path: Path,
        *,
        required_participants: Sequence[str] = (),
        max_schema_version: int = 3,
    ) -> bool:
        path = Path(manifest_path)
        if not path.is_file():
            return False
        manifest = BackupManifest.from_dict(json.loads(path.read_text(encoding="utf-8")))
        if not manifest.complete or not manifest.artifacts:
            return False
        seen_names: set[str] = set()
        seen_canonical: set[str] = set()
        for raw_artifact in manifest.artifacts:
            if raw_artifact.snapshot_epoch != manifest.snapshot_epoch:
                return False
            if int(raw_artifact.schema_version) > max_schema_version:
                return False
            canon_name = (
                "workbench"
                if raw_artifact.participant_name in {"core", "workbench"}
                else raw_artifact.participant_name
            )
            if canon_name in seen_canonical:
                return False
            seen_canonical.add(canon_name)
            seen_names.add(raw_artifact.participant_name)
            if raw_artifact.participant_name in self._PARTICIPANT_ALIASES:
                seen_names.add(self._PARTICIPANT_ALIASES[raw_artifact.participant_name])
            artifact = self._resolve_artifact_for_manifest(raw_artifact, path)
            participant = self._resolve_participant(artifact.participant_name)
            if participant is not None:
                if not await participant.verify_backup(artifact):
                    return False
            else:
                ok_int, ok_fk, ver, _sha, sz = await asyncio.to_thread(
                    _verify_sqlite_file_sync, Path(artifact.artifact_path), artifact.sha256
                )
                if not (ok_int and ok_fk) or ver > max_schema_version:
                    return False
                if artifact.size_bytes > 0 and sz != artifact.size_bytes:
                    return False
        for req_name in required_participants:
            if req_name not in seen_names:
                return False
        return True

    async def restore_manifest(
        self,
        manifest_path: Path,
        *,
        rotate_recovery_epoch: bool = True,
        required_participants: Sequence[str] = (),
        tx_log_dir: Path | None = None,
    ) -> None:
        """Crash-consistent multi-DB restore with persistent transaction log (BE-12 / §3.7)."""
        path = Path(manifest_path)
        if not await self.verify_manifest(path, required_participants=required_participants):
            raise BackupRestoreError(f"Manifest verification failed: {path}")
        manifest = BackupManifest.from_dict(json.loads(path.read_text(encoding="utf-8")))

        plan: list[tuple[BackupParticipant, BackupArtifact]] = []
        for raw_artifact in manifest.artifacts:
            artifact = self._resolve_artifact_for_manifest(raw_artifact, path)
            participant = self._resolve_participant(artifact.participant_name)
            if participant is None:
                raise BackupRestoreError(
                    f"No BackupParticipant registered for '{artifact.participant_name}'"
                )
            plan.append((participant, artifact))

        if tx_log_dir is None:
            wb_db = next(
                (
                    getattr(p, "db_path", None)
                    for p, _ in plan
                    if getattr(p, "participant_name", None) == "workbench"
                    and isinstance(getattr(p, "db_path", None), Path)
                    and str(getattr(p, "db_path", None)) != ":memory:"
                ),
                None,
            )
            first_db = getattr(plan[0][0], "db_path", None) if plan else None
            chosen_db = wb_db if wb_db is not None else first_db
            tx_log_dir = Path(chosen_db).parent if isinstance(chosen_db, Path) and str(chosen_db) != ":memory:" else path.parent

        tx_dirs: list[Path] = []
        seen_tx_dirs: set[Path] = set()
        for cand_dir in (
            tx_log_dir,
            *(
                Path(getattr(p, "db_path")).parent
                for p, _ in plan
                if isinstance(getattr(p, "db_path", None), Path)
                and str(getattr(p, "db_path", None)) != ":memory:"
            ),
        ):
            resolved_d = cand_dir.resolve()
            if resolved_d not in seen_tx_dirs:
                seen_tx_dirs.add(resolved_d)
                tx_dirs.append(cand_dir)

        def _write_tx_all(payload: dict[str, Any]) -> None:
            for d in tx_dirs:
                _write_restore_tx_log_atomic(d, payload)

        unified_epoch = f"rec_{uuid.uuid4().hex[:12]}"
        tx_payload: dict[str, Any] = {
            "restore_id": uuid.uuid4().hex[:16],
            "manifest": str(path),
            "snapshot_epoch": manifest.snapshot_epoch,
            "recovery_epoch": unified_epoch if rotate_recovery_epoch else None,
            "participants": [p.participant_name for p, _ in plan],
            "state": "PREPARED",
            "updated_at_ms": int(time.time() * 1000),
        }
        _write_tx_all(tx_payload)

        # Stage 1: Verify every artifact is readable & intact before touching any target DB
        for participant, artifact in plan:
            if not await participant.verify_backup(artifact):
                raise BackupRestoreError(
                    f"Staged verification failed for '{participant.participant_name}'"
                )
        tx_payload["state"] = "ALL_STAGED_AND_VERIFIED"
        tx_payload["updated_at_ms"] = int(time.time() * 1000)
        _write_tx_all(tx_payload)

        # Stage 2: Swap all participants with one coordinated recovery epoch
        tx_payload["state"] = "SWAPPING"
        tx_payload["updated_at_ms"] = int(time.time() * 1000)
        _write_tx_all(tx_payload)

        for participant, artifact in plan:
            restore_fn = participant.restore_from_backup
            sig = inspect.signature(restore_fn)
            if "recovery_epoch" in sig.parameters:
                await restore_fn(
                    artifact,
                    rotate_recovery_epoch=rotate_recovery_epoch,
                    recovery_epoch=unified_epoch,
                )
            else:
                await restore_fn(
                    artifact,
                    rotate_recovery_epoch=rotate_recovery_epoch,
                )

        tx_payload["state"] = "ALL_SWAPPED"
        tx_payload["updated_at_ms"] = int(time.time() * 1000)
        _write_tx_all(tx_payload)

        # Stage 3: Post-check integrity & FKs on every restored SQLite target
        for participant, _artifact in plan:
            target_db = getattr(participant, "db_path", None)
            if isinstance(target_db, Path) and str(target_db) != ":memory:" and target_db.is_file():
                ok_int, ok_fk, _ver, _sha, _sz = await asyncio.to_thread(
                    _verify_sqlite_file_sync, target_db
                )
                if not (ok_int and ok_fk):
                    raise BackupRestoreError(
                        f"Post-restore integrity check failed for '{participant.participant_name}'"
                    )

        tx_payload["state"] = "POSTCHECKED"
        tx_payload["updated_at_ms"] = int(time.time() * 1000)
        _write_tx_all(tx_payload)

        tx_payload["state"] = "COMMITTED"
        tx_payload["updated_at_ms"] = int(time.time() * 1000)
        _write_tx_all(tx_payload)
