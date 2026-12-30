"""Shared AppState container with single-controller flock, UsageCache, PolicyEngine, backup coordinator & non-admin balance stripping."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import logging
import os
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .auth.authz import ActiveConnectionRegistry, PolicyEngine, strip_non_admin_state
from .auth.base import Principal
from .config import DEFAULT_STOP_BUFFER_SECONDS, GPU_CATALOG, Settings
from .db.database import Database, _sqlite_ro_uri
from .db.repositories import Repositories, now_ms
from .ops.backup import (
    BackupRestoreError,
    LocalBackupCoordinator,
    SQLiteBackupParticipant,
    has_incomplete_restore_log,
)
from .providers.base import ColabProvider, UsageInfo
from .providers.cli import CliColabProvider
from .providers.mock import MockColabProvider
from .services.budget import BudgetService
from .services.datasets import DatasetService
from .services.events import EventBus
from .services.forecast import ForecastService
from .services.juicer import compute_cu_juicer
from .services.notifications import CompositeNotificationSink, CoreOutboxDispatcher
from .services.recipes import RecipeService
from .services.scheduler import BatchSchedulerService
from .services.sessions import SessionService
from .services.telemetry import TelemetryService
from .services.terminal import TerminalSessionManager
from .services.tunnels import TunnelService
from .services.usage_cache import UsageCache
from .services.watchdog import WatchdogService

logger = logging.getLogger(__name__)


class ControllerLockError(RuntimeError):
    """Raised fail-closed when a second active controller attempts to claim the same controller lock."""


class ControllerLock:
    """Cross-platform single-controller exclusive lock (`fcntl.flock` on POSIX, `msvcrt.locking` on Windows)
    recording a monotonic `controller_epoch` to prevent dual-process split-brain control.
    """

    def __init__(self, lock_path: Path, *, instance_id: str) -> None:
        self.lock_path = Path(lock_path)
        self.instance_id = instance_id
        self._fd: int | None = None
        self.controller_epoch: int = 0
        self._acquired: bool = False

    @property
    def acquired(self) -> bool:
        return self._acquired

    def acquire(self) -> int:
        if self._acquired:
            return self.controller_epoch

        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT
        fd = os.open(str(self.lock_path), flags, 0o600)
        try:
            if os.name == "posix":
                import fcntl  # type: ignore[import-not-found]

                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    raise ControllerLockError(
                        f"Another active controller already holds {self.lock_path}"
                    ) from exc
            elif os.name == "nt":
                import msvcrt

                # Lock byte 0 non-blockingly BEFORE any read/write so two active processes cannot race on creation.
                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise ControllerLockError(
                        f"Another active controller already holds {self.lock_path}"
                    ) from exc

            os.lseek(fd, 0, os.SEEK_SET)
            raw = os.read(fd, 4096).decode("utf-8", errors="ignore").strip()
            prev_epoch = 0
            if raw:
                with contextlib.suppress(Exception):
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        prev_epoch = int(parsed.get("controller_epoch") or 0)
            new_epoch = prev_epoch + 1
            meta = json.dumps(
                {
                    "controller_epoch": new_epoch,
                    "pid": os.getpid(),
                    "instance_id": self.instance_id,
                    "acquired_at_ms": now_ms(),
                }
            ).encode("utf-8")
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
            os.write(fd, meta)
            with contextlib.suppress(Exception):
                os.fsync(fd)

            self._fd = fd
            self.controller_epoch = new_epoch
            self._acquired = True
            return new_epoch
        except BaseException:
            with contextlib.suppress(Exception):
                os.close(fd)
            raise

    def release(self) -> None:
        if self._fd is None:
            self._acquired = False
            return
        fd = self._fd
        self._fd = None
        self._acquired = False
        try:
            if os.name == "posix":
                import fcntl  # type: ignore[import-not-found]

                with contextlib.suppress(Exception):
                    fcntl.flock(fd, fcntl.LOCK_UN)
            elif os.name == "nt":
                import msvcrt

                with contextlib.suppress(Exception):
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        finally:
            with contextlib.suppress(Exception):
                os.close(fd)


def build_default_settings(config: Settings) -> dict[str, Any]:
    return {
        "watchdog_enabled": True,
        "idle_minutes": config.default_idle_minutes,
        "gpu_busy_pct": config.default_gpu_busy_pct,
        "max_runtime_minutes": config.default_max_runtime_minutes,
        "daily_cu_cap": config.default_daily_cu_cap,
        "session_cu_cap": config.default_session_cu_cap,
        "auto_fallback": True,
        "fallback_chain": list(config.default_fallback_chain),
        "auto_stop_on_drain": True,
        "queue_paused": False,
        "juicer_mode": "balanced",
        "theme": "light",
        "language": "zh",
        "estimated_cu_saved": 0.0,
    }


@dataclass
class AppState:
    """Central runtime dependency container shared across API routes, proxy, and background loops."""

    config: Settings
    db: Database
    repos: Repositories
    events: EventBus
    provider: ColabProvider
    budget: BudgetService
    tunnels: TunnelService
    telemetry: TelemetryService
    watchdog: WatchdogService
    recipes: RecipeService
    sessions: SessionService
    scheduler: BatchSchedulerService
    datasets: DatasetService
    auth_backend: Any = None
    instance_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    # v2 runtime subsystems
    usage_cache: UsageCache | None = None
    policy_engine: PolicyEngine | None = None
    connections: ActiveConnectionRegistry | None = None
    terminal_manager: TerminalSessionManager = field(default_factory=TerminalSessionManager)
    forecast: ForecastService | None = None
    notification_sink: CompositeNotificationSink | None = None
    outbox_dispatcher: CoreOutboxDispatcher | None = None
    backup_participant: SQLiteBackupParticipant | None = None
    backup_coordinator: LocalBackupCoordinator | None = None
    controller_lock: ControllerLock | None = None

    _fallback_usage: UsageInfo = field(
        default_factory=lambda: UsageInfo(
            balance=0.0, rate_per_hour=0.0, active_assignments=0, updated_at=0
        )
    )
    _fallback_usage_stale: bool = True
    _usage_error: str | None = None
    _usage_fail_streak: int = 0
    _usage_retry_after_mono: float = 0.0
    _refresh_task: asyncio.Task[None] | None = None
    _snapshot_task: asyncio.Task[None] | None = None
    _state_snapshot: dict[str, Any] | None = None
    _snapshot_write_version: int = -1
    _snapshot_built_at: int = 0
    _rebuilding_snapshot: bool = False
    _commit_hook_registered: bool = False
    _started: bool = False
    _shutting_down: bool = False
    _owner_state_cache: dict[str, tuple[int, float, list[dict[str, Any]], dict[str, Any]]] = field(
        default_factory=dict
    )

    @property
    def _usage_cache(self) -> UsageInfo:
        """Backward-compatible accessor delegating directly to canonical self.usage_cache."""
        if self.usage_cache is not None and self.usage_cache.last_usage is not None:
            return self.usage_cache.last_usage
        return self._fallback_usage

    @_usage_cache.setter
    def _usage_cache(self, value: UsageInfo) -> None:
        self._fallback_usage = value
        if self.usage_cache is not None:
            self.usage_cache.seed(value, stale=self.usage_cache.is_stale)

    @property
    def _usage_stale(self) -> bool:
        """Backward-compatible staleness accessor delegating directly to self.usage_cache."""
        if self.usage_cache is not None:
            return self.usage_cache.is_stale
        return self._fallback_usage_stale

    @_usage_stale.setter
    def _usage_stale(self, value: bool) -> None:
        self._fallback_usage_stale = bool(value)
        if self.usage_cache is not None:
            if value:
                self.usage_cache.invalidate()
            elif self.usage_cache.last_usage is not None:
                self.usage_cache.seed(self.usage_cache.last_usage, stale=False)

    def _current_usage_info(self) -> UsageInfo:
        if self.usage_cache is not None and self.usage_cache.last_usage is not None:
            return self.usage_cache.last_usage
        return self._fallback_usage

    def _is_usage_stale(self, ts_ms: int) -> bool:
        info = self._current_usage_info()
        cache_age_s = (ts_ms - info.updated_at) / 1000.0 if info.updated_at else 1e9
        stale_flag = (
            self.usage_cache.is_stale
            if self.usage_cache is not None
            else self._fallback_usage_stale
        )
        return bool(stale_flag or cache_age_s > self.config.state_cache_ttl_s)

    @property
    def controller_epoch(self) -> int:
        if self.controller_lock is not None:
            return int(self.controller_lock.controller_epoch)
        return 0

    async def startup(self, *, start_loops: bool = True) -> None:
        """Initialize controller lock, SQLite Schema v2, mode-scoped reconciliation (ZERO auto-start!), and prime cached state."""
        if self._started:
            return
        self._shutting_down = False

        # BE-12 (§3.7): Block normal app boot if an unfinished restore transaction log exists!
        if str(self.config.db_path) != ":memory:":
            restore_check_dirs: list[Path] = [self.config.data_dir, self.config.db_path.parent]
            members_db_cfg = getattr(self.config, "members_db_path", None) or os.environ.get(
                "COLAB_MEMBERS_DB_PATH"
            )
            if members_db_cfg:
                restore_check_dirs.append(Path(str(members_db_cfg)).expanduser().parent)
            if has_incomplete_restore_log(*restore_check_dirs):
                raise BackupRestoreError(
                    "Unfinished restore transaction log detected (.restore_tx.json); "
                    "complete or roll back the restore before starting the controller"
                )

        # BE-03: Hard-override live mailer in preview / COLAB_MOCK_MODE=1 (never leave live inherited!)
        if self.config.is_preview_role or self.config.mock_mode:
            os.environ["COLAB_MAIL_DELIVERY_MODE"] = "sink_only"

        # Enforce preview/mock DB isolation BEFORE any SQLite DDL write (BE-P0-04 / AL-P0-01 / BP-OPS-BLK-06)
        if (self.config.is_preview_role or self.config.mock_mode) and str(self.config.db_path) != ":memory:":
            if self.config.is_preview_role:
                prod_default = (self.config.data_dir / "colab_easy2use.db").resolve()
                if self.config.db_path.resolve() == prod_default:
                    raise RuntimeError(
                        f"COLAB_DEPLOYMENT_ROLE=preview refuses production DB path {prod_default}; "
                        "use an isolated preview database path."
                    )
            if self.config.db_path.is_file():
                self._assert_mock_safe_db_readonly(self.config.db_path)

        # Enforce preview role isolation: NEVER hold production controller lock, NEVER clean real orphans, MockProvider ONLY!
        if self.config.is_preview_role:
            if not self.provider.is_mock:
                raise RuntimeError(
                    "COLAB_DEPLOYMENT_ROLE=preview is strictly locked to MockProvider"
                )
        elif (
            self.config.should_acquire_controller_lock
            and self.controller_lock is not None
            and str(self.config.db_path) != ":memory:"
        ):
            self.controller_lock.acquire()

        try:
            self.sessions.bind_instance_id(self.instance_id)
            await self.db.connect()
            await self.repos.settings.ensure_defaults()

            # Seed usage cache strictly from authoritative snapshots of the SAME provider scope (BE-P0-04 / AL-P0-01)!
            latest_snap = await self.repos.cu_snapshots.latest(
                source=self.provider.name, provider_scope=self.config.provider_scope
            )
            if latest_snap is None:
                latest_snap = await self.repos.cu_snapshots.latest_authoritative(
                    provider_scope=self.config.provider_scope
                )
            if latest_snap is not None:
                seeded = UsageInfo(
                    balance=float(latest_snap["balance"]),
                    rate_per_hour=float(latest_snap["rate_per_hour"]),
                    active_assignments=0,
                    updated_at=int(latest_snap["sampled_at"]),
                )
                self._fallback_usage = seeded
                self._fallback_usage_stale = True
                if self.usage_cache is not None:
                    self.usage_cache.seed(seeded, stale=True)

            if self.provider.is_mock:
                await self.refresh_usage()
            else:
                self.schedule_background_refresh()

            # HARD INVARIANT: Startup ONLY reconciles existing sessions — NEVER allocates a GPU!
            # Preview role skips orphan cleanup entirely!
            if self.config.should_cleanup_orphans_on_startup:
                await self.sessions.reconcile_on_startup(cleanup_orphans=True)
            await self.scheduler.recover_on_startup()

            # Optional AuthBackend startup hook (v2 plugins)
            if self.auth_backend is not None and callable(getattr(self.auth_backend, "startup", None)):
                await self.auth_backend.startup(self)

            # Prime the immutable cached state snapshot and register DB commit hook!
            await self._rebuild_state_snapshot()
            if not self._commit_hook_registered:
                self.db.add_commit_hook(self._on_db_commit)
                self._commit_hook_registered = True

            if start_loops:
                await self.telemetry.start_loop()
                await self.watchdog.start_loop()
                await self.scheduler.start_loop()
                if self.outbox_dispatcher is not None:
                    await self.outbox_dispatcher.start_loop()
                wait_ready = getattr(self.watchdog, "wait_initial_ready", None)
                if callable(wait_ready):
                    with contextlib.suppress(asyncio.TimeoutError, Exception):
                        await wait_ready(timeout_s=1.0)

            self._started = True
        except BaseException:
            with contextlib.suppress(Exception):
                await self.db.close()
            if self.controller_lock is not None:
                self.controller_lock.release()
            raise

    @staticmethod
    def _assert_mock_safe_db_readonly(db_path: Path) -> None:
        """Fail closed before any DDL write if mock/preview mode targets an unmigrated or production ('cli') DB."""
        try:
            conn = sqlite3.connect(_sqlite_ro_uri(db_path), uri=True, timeout=2.0)
        except sqlite3.Error:
            return
        try:
            user_ver = int(conn.execute("PRAGMA user_version;").fetchone()[0])
            has_snaps = (
                conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cu_snapshots'"
                ).fetchone()
                is not None
            )
            if not has_snaps:
                return
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(cu_snapshots);").fetchall()}
            if user_ver == 0 and "provider_scope" not in cols:
                cnt = int(conn.execute("SELECT COUNT(*) FROM cu_snapshots").fetchone()[0])
                if cnt > 0:
                    raise RuntimeError(
                        "Refusing to open unmigrated production-shaped v0 database in mock/preview mode "
                        "(would poison legacy rows with provider_scope='mock')."
                    )
            elif "provider_scope" in cols:
                cli_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM cu_snapshots WHERE provider_scope = 'cli'"
                    ).fetchone()[0]
                )
                mock_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM cu_snapshots WHERE provider_scope = 'mock'"
                    ).fetchone()[0]
                )
                if cli_cnt > 0 and mock_cnt == 0:
                    raise RuntimeError(
                        "Refusing to open production ('cli') database in mock/preview mode; "
                        "point COLAB_DB_PATH to an isolated mock/preview database."
                    )
        finally:
            conn.close()

    async def shutdown(self) -> None:
        """Gracefully tear down subsystems under a shared monotonic deadline (target <= 1.2s, BP-OPS-BLK-01)."""
        self._shutting_down = True
        raw_budget = os.environ.get("COLAB_SHUTDOWN_BUDGET_S", "1.2").strip()
        try:
            budget_s = max(0.5, float(raw_budget))
        except ValueError:
            budget_s = 1.2
        deadline = time.monotonic() + budget_s

        def _rem(cap_s: float) -> float:
            return max(0.05, min(cap_s, deadline - time.monotonic()))

        for task in (self._refresh_task, self._snapshot_task):
            if task is not None and not task.done():
                task.cancel()
        bg_state_tasks = [t for t in (self._refresh_task, self._snapshot_task) if t is not None]
        if bg_state_tasks:
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(
                    asyncio.gather(*bg_state_tasks, return_exceptions=True),
                    timeout=_rem(0.15),
                )
        self._refresh_task = None
        self._snapshot_task = None

        # Stop all periodic loops concurrently inside the shared budget
        stop_coros: list[Any] = [
            self.scheduler.stop_loop(),
            self.watchdog.stop_loop(),
            self.telemetry.stop_loop(),
            self.recipes.shutdown(),
        ]
        if self.outbox_dispatcher is not None:
            stop_coros.append(self.outbox_dispatcher.stop_loop())
        with contextlib.suppress(asyncio.TimeoutError, Exception):
            await asyncio.wait_for(
                asyncio.gather(*stop_coros, return_exceptions=True),
                timeout=_rem(0.35),
            )

        # Close active WS/SSE connections, terminals & SSH tunnels concurrently
        io_coros: list[Any] = [
            self.tunnels.close_all(reason="shutdown"),
            self.terminal_manager.close_all(),
        ]
        if self.connections is not None:
            io_coros.append(self.connections.close_all())
        with contextlib.suppress(asyncio.TimeoutError, Exception):
            await asyncio.wait_for(
                asyncio.gather(*io_coros, return_exceptions=True),
                timeout=_rem(0.25),
            )

        if self.auth_backend is not None and callable(getattr(self.auth_backend, "shutdown", None)):
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(self.auth_backend.shutdown(), timeout=_rem(0.30))

        # Bounded graceful drain of in-flight async stop/revoke tasks BEFORE cancelling & closing SQLite
        bg_ops = [
            t
            for t in list(getattr(self.sessions, "_async_ops_tasks", ()))
            if t is not None and not t.done()
        ]
        if bg_ops:
            done_ops, pending_ops = await asyncio.wait(bg_ops, timeout=_rem(0.25))
            for task in pending_ops:
                task.cancel()
            if pending_ops:
                with contextlib.suppress(asyncio.TimeoutError, Exception):
                    await asyncio.wait_for(
                        asyncio.gather(*pending_ops, return_exceptions=True),
                        timeout=_rem(0.15),
                    )
            for task in done_ops:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

        for task in (self._refresh_task, self._snapshot_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._refresh_task = None
        self._snapshot_task = None

        await self.db.close(deadline_mono=deadline)
        if self.controller_lock is not None:
            self.controller_lock.release()
        self._started = False
        self._shutting_down = False

    async def terminate_sessions_for_owner(
        self,
        owner_id: str,
        reason: str = "compute_revoked",
        *,
        actor: str = "admin",
        cancel_queued_jobs: bool = True,
        close_connections: bool = True,
        freeze_policy: bool = True,
    ) -> dict[str, Any]:
        """Core-First revocation entry point (Blueprint §2.3 Direction 2):
        1. Atomically freeze `user_quotas` (bump access_epoch + source_revision + core_outbox).
        2. Optional WS/SSE close <= 1s, cancel owner starts, close owner tunnels, stop ONLY owner GPUs.
        """
        frozen_record: dict[str, Any] | None = None
        if freeze_policy:
            frozen_record = await self.repos.user_quotas.freeze_owner_policy(
                owner_id,
                actor=actor,
                reason=reason,
                terminate_compute=True,
                provider_scope=self.config.provider_scope,
            )
        result = await self.sessions.terminate_sessions_for_owner(
            owner_id,
            reason=reason,
            actor=actor,
            cancel_queued_jobs=cancel_queued_jobs,
            close_connections=close_connections,
        )
        if frozen_record is not None:
            result["quota_policy"] = frozen_record
        return result

    def _on_db_commit(self) -> None:
        if not self._shutting_down and not self._rebuilding_snapshot:
            self.schedule_snapshot_rebuild()

    def schedule_snapshot_rebuild(self) -> None:
        if self._snapshot_task is not None and not self._snapshot_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._snapshot_task = loop.create_task(
            self._safe_rebuild_state_snapshot(), name="colab-state-snapshot"
        )

    async def _safe_rebuild_state_snapshot(self) -> None:
        with contextlib.suppress(Exception):
            for _ in range(4):
                if not self.db.is_connected:
                    return
                await self._rebuild_state_snapshot()
                if self._snapshot_write_version == self.db.write_version:
                    break

    def schedule_background_refresh(self, *, force: bool = False) -> None:
        if self._refresh_task is not None and not self._refresh_task.done():
            return
        if not force and self._usage_retry_after_mono > time.monotonic():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._refresh_task = loop.create_task(self.refresh_usage(), name="colab-usage-refresh")

    async def refresh_usage(self, *, force: bool = True) -> UsageInfo:
        """Fetch live usage through Global Singleflight UsageCache and persist scoped snapshot."""
        prev_info = self._current_usage_info()
        try:
            if self.usage_cache is not None:
                usage = await self.usage_cache.get(force=force)
            else:
                usage = await self.provider.get_usage()
                self._fallback_usage = usage
                self._fallback_usage_stale = False
            prev_balance = prev_info.balance if prev_info.updated_at else usage.balance
            delta = round(usage.balance - prev_balance, 4)
            self._fallback_usage = usage
            self._fallback_usage_stale = False
            self._usage_error = None
            self._usage_fail_streak = 0
            self._usage_retry_after_mono = 0.0
            await self.repos.cu_snapshots.record(
                balance=usage.balance,
                rate_per_hour=usage.rate_per_hour,
                delta=delta,
                source=self.provider.name,
                provider_scope=self.config.provider_scope,
                sampled_at=usage.updated_at,
                sample_key=f"usage:{self.config.provider_scope}:{self.provider.name}:{usage.updated_at // 5000}",
            )
            if not self.provider.is_mock:
                with contextlib.suppress(Exception):
                    await self.tunnels.probe_local_ports(timeout_s=0.15)
            await self._rebuild_state_snapshot()
            return usage
        except Exception as exc:
            logger.warning(
                "Background usage refresh failed (%s): %s",
                type(exc).__name__,
                str(exc) or repr(exc),
            )
            self._fallback_usage_stale = True
            self._usage_error = "Unable to refresh live provider usage; retrying in background."
            self._usage_fail_streak += 1
            cooldown_s = min(60.0, 15.0 * (2 ** min(self._usage_fail_streak - 1, 2)))
            self._usage_retry_after_mono = time.monotonic() + cooldown_s
            if self.usage_cache is not None:
                self.usage_cache.invalidate()
            cur = self._current_usage_info()
            cur.error = self._usage_error
            return cur

    async def get_settings_view(self) -> dict[str, Any]:
        """Build GET /api/v1/settings response payload."""
        stored = await self.repos.settings.get_all()
        return {
            "revision": int(stored.get("revision", 1)),
            "watchdog_enabled": bool(stored.get("watchdog_enabled", True)),
            "idle_minutes": int(stored.get("idle_minutes", self.config.default_idle_minutes)),
            "gpu_busy_pct": int(stored.get("gpu_busy_pct", self.config.default_gpu_busy_pct)),
            "max_runtime_minutes": int(
                stored.get("max_runtime_minutes", self.config.default_max_runtime_minutes)
            ),
            "daily_cu_cap": stored.get("daily_cu_cap"),
            "session_cu_cap": stored.get("session_cu_cap"),
            "auto_fallback": bool(stored.get("auto_fallback", True)),
            "fallback_chain": list(stored.get("fallback_chain", self.config.default_fallback_chain)),
            "auto_stop_on_drain": bool(stored.get("auto_stop_on_drain", True)),
            "juicer_mode": str(stored.get("juicer_mode", "balanced")),
            "theme": str(stored.get("theme", "light")),
            "language": str(stored.get("language", "zh")),
            "proxy_configured": self.config.proxy_configured,
            "auth_mode": self.config.auth_mode,
            "mock_mode": self.provider.is_mock,
            "deployment_role": self.config.deployment_role,
            "instance_id": self.instance_id,
        }

    async def _rebuild_state_snapshot(self) -> dict[str, Any]:
        """Assemble fresh immutable state snapshot using snapshot-isolated WAL reader queries."""
        self._rebuilding_snapshot = True
        try:
            scope = self.config.provider_scope
            write_ver = self.db.write_version
            ts = now_ms()
            usage_info = self._current_usage_info()
            is_stale = self._is_usage_stale(ts)

            stored_settings = await self.repos.settings.get_all()

            active_sessions = await self.repos.sessions.list_active(
                provider_scope=scope, include_external=True
            )
            recent_sessions = await self.repos.sessions.list_recent(limit=30, provider_scope=scope)
            seen_ids = {s["id"] for s in active_sessions}
            merged_sessions = list(active_sessions) + [
                s for s in recent_sessions if s["id"] not in seen_ids
            ]

            managed_active = [s for s in active_sessions if not s.get("external_unmanaged")]
            active_session = (
                managed_active[0]
                if managed_active
                else (active_sessions[0] if active_sessions else None)
            )
            billable_sessions = [
                s
                for s in managed_active
                if s["status"] in ("RUNNING", "STOPPING", "CLEANUP_PENDING")
            ]

            balance = round(float(usage_info.balance), 2)
            headroom = await self.budget.get_budget_headroom(balance)
            daily_used = headroom["daily_used"]
            active_rate = round(
                sum(float(s.get("rate_per_hour") or 0.0) for s in billable_sessions), 4
            )
            juicer_mode = str(stored_settings.get("juicer_mode", "balanced"))
            juicer = compute_cu_juicer(balance, mode=juicer_mode)

            queue_summary = await self.scheduler.get_queue_summary()
            logs = await self.events.recent(limit=50)
            event_watermark = await self.events.get_watermark()
            telemetry_history = (
                self.telemetry.get_history(active_session["id"], limit=60)
                if active_session is not None
                and active_session.get("status") == "RUNNING"
                and not active_session.get("external_unmanaged")
                else []
            )

            watchdog_status = self.watchdog.get_status()
            watchdog_status["enabled"] = bool(stored_settings.get("watchdog_enabled", True))
            watchdog_status["idle_minutes"] = int(
                stored_settings.get("idle_minutes", self.config.default_idle_minutes)
            )
            watchdog_status["gpu_busy_pct"] = int(
                stored_settings.get("gpu_busy_pct", self.config.default_gpu_busy_pct)
            )

            event_epoch_str = str(getattr(self.events, "event_epoch", "") or "") or None
            stop_buf_s = int(getattr(self.config, "stop_buffer_seconds", DEFAULT_STOP_BUFFER_SECONDS))
            lock_state = (
                await self.sessions.get_emergency_lock_state()
                if callable(getattr(self.sessions, "get_emergency_lock_state", None))
                else {"emergency_stop_locked": False, "drain_verified": True, "lock_revision": 0}
            )
            snapshot: dict[str, Any] = {
                "instance_id": self.instance_id,
                "deployment_role": self.config.deployment_role,
                "controller_epoch": self.controller_epoch,
                "event_watermark": event_watermark,
                "event_epoch": event_epoch_str,
                "stop_buffer_seconds": stop_buf_s,
                "emergency_stop_locked": bool(lock_state.get("emergency_stop_locked", False)),
                "drain_verified": bool(lock_state.get("drain_verified", True)),
                "lock_revision": int(lock_state.get("lock_revision", 0)),
                "mock_mode": self.provider.is_mock,
                "busy": self.sessions.busy,
                "busy_action": self.sessions.busy_action,
                "usage": {
                    "balance": balance,
                    "rate_per_hour": active_rate,
                    "active_assignments": len(billable_sessions),
                    "daily_used": round(daily_used, 4),
                    "daily_cap": stored_settings.get("daily_cu_cap"),
                    "session_cap": stored_settings.get("session_cu_cap"),
                    "active_reserved": headroom["active_reserved"],
                    "available_to_commit": headroom["available_to_commit"],
                    "min_launch_cu": headroom["min_launch_cu"],
                    "estimated_cu_saved": round(
                        float(stored_settings.get("estimated_cu_saved") or 0.0), 4
                    ),
                    "stale": bool(is_stale),
                    "updated_at": int(usage_info.updated_at or ts),
                    "error": self._usage_error or usage_info.error,
                },
                "active_session": active_session,
                "sessions": merged_sessions,
                "accelerators": [spec.to_dict() for spec in GPU_CATALOG],
                "juicer": juicer,
                "telemetry_history": telemetry_history,
                "tunnel": self.tunnels.get_status(),
                "watchdog": watchdog_status,
                "queue": queue_summary,
                "recipes": self.recipes.list_recipes(active_session=active_session),
                "logs": logs,
            }
            self._state_snapshot = snapshot
            self._snapshot_write_version = write_ver
            self._snapshot_built_at = ts
            return snapshot
        finally:
            self._rebuilding_snapshot = False

    async def build_cached_state(
        self,
        *,
        user: dict[str, Any] | None = None,
        refresh: bool = False,
    ) -> dict[str, Any]:
        """Return an independent deep-copied `/api/v1/state` snapshot strictly in <30ms (zero writer blocking)."""
        ts = now_ms()
        usage_info = self._current_usage_info()
        is_stale = self._is_usage_stale(ts)

        if refresh or is_stale:
            if self.provider.is_mock and not usage_info.updated_at:
                await self.refresh_usage()
                usage_info = self._current_usage_info()
                is_stale = False
            else:
                self.schedule_background_refresh(force=bool(refresh))

        need_rebuild = (
            self._state_snapshot is None
            or self._snapshot_write_version != self.db.write_version
        )
        if need_rebuild:
            if self._state_snapshot is not None and not refresh:
                self.schedule_snapshot_rebuild()
                snapshot = self._state_snapshot
            else:
                snapshot = await self._rebuild_state_snapshot()
        else:
            if (ts - self._snapshot_built_at) > 2000:
                self.schedule_snapshot_rebuild()
            snapshot = self._state_snapshot

        assert snapshot is not None
        out = copy.deepcopy(snapshot)
        user_info = dict(user) if user is not None else {
            "id": "local",
            "roles": ["admin"],
            "mode": self.config.auth_mode,
            "can_logout": False,
            "login_url": None,
        }

        active_sess = out.get("active_session")
        live_telemetry = copy.deepcopy(
            self.telemetry.get_history(active_sess["id"], limit=60)
            if active_sess is not None
            and active_sess.get("status") == "RUNNING"
            and not active_sess.get("external_unmanaged")
            else []
        )
        out["instance_id"] = self.instance_id
        out["event_epoch"] = str(getattr(self.events, "event_epoch", "") or "") or None
        out["stop_buffer_seconds"] = int(
            getattr(self.config, "stop_buffer_seconds", DEFAULT_STOP_BUFFER_SECONDS)
        )
        out["user"] = user_info
        user_roles = set(user_info.get("roles") or ())
        is_admin = "admin" in user_roles or "owner" in user_roles
        user_id = str(user_info.get("id") or "")
        busy_owner = getattr(self.sessions, "busy_owner", None)
        can_see_busy = is_admin or (busy_owner is not None and busy_owner == user_id)
        out["busy"] = bool(self.sessions.busy) if can_see_busy else False
        out["busy_action"] = str(self.sessions.busy_action) if can_see_busy else ""
        if isinstance(out.get("usage"), dict):
            latest_usage = self._current_usage_info()
            out["usage"]["stale"] = bool(is_stale)
            out["usage"]["error"] = (
                "Live usage temporarily unavailable"
                if (self._usage_error or latest_usage.error)
                else None
            )
            if latest_usage.updated_at:
                out["usage"]["balance"] = round(float(latest_usage.balance), 2)
                out["usage"]["updated_at"] = int(latest_usage.updated_at)
            if self.repos.settings.cached_cu_saved is not None:
                out["usage"]["estimated_cu_saved"] = round(
                    float(self.repos.settings.cached_cu_saved), 4
                )
        out["telemetry_history"] = live_telemetry
        out["tunnel"] = self.tunnels.get_status()
        out["recipes"] = self.recipes.list_recipes(active_session=active_sess)

        if isinstance(user, dict) and user_id and not is_admin:
            cur_ver = self.db.write_version
            now_mono = time.monotonic()
            cached_entry = self._owner_state_cache.get(user_id)
            if (
                cached_entry is not None
                and cached_entry[0] == cur_ver
                and (now_mono - cached_entry[1]) < 2.0
            ):
                owner_logs = copy.deepcopy(cached_entry[2])
                personal_quota = copy.deepcopy(cached_entry[3])
            else:
                owner_logs = await self.events.recent(limit=50, owner=user_id)
                personal_quota = await self.budget.get_member_quota_summary(
                    owner=user_id, is_admin=False
                )
                if len(self._owner_state_cache) >= 256:
                    oldest_key = min(
                        self._owner_state_cache.items(), key=lambda kv: kv[1][1]
                    )[0]
                    self._owner_state_cache.pop(oldest_key, None)
                self._owner_state_cache[user_id] = (
                    cur_ver,
                    now_mono,
                    copy.deepcopy(owner_logs),
                    copy.deepcopy(personal_quota),
                )
            out["logs"] = owner_logs
            principal = Principal(id=user_id, roles=frozenset(user_roles))
            out = strip_non_admin_state(
                out,
                principal,
                expose_account_balance=self.config.expose_account_balance_to_users,
                personal_quota=personal_quota,
            )
            # Admin-only emergency stop lock diagnostics (never leak lock internals to non-admins)
            for _admin_lock_key in ("emergency_stop_locked", "drain_verified", "lock_revision"):
                out.pop(_admin_lock_key, None)
            own_active = out.get("active_session")
            out["telemetry_history"] = (
                copy.deepcopy(self.telemetry.get_history(own_active["id"], limit=60))
                if own_active is not None and own_active.get("status") == "RUNNING"
                else []
            )
        return out

    async def build_analytics(self, *, owner: str | None = None) -> dict[str, Any]:
        """Build GET /api/v1/analytics summary, sessions, snapshots, and per-GPU breakdown."""
        scope = self.config.provider_scope
        sess_summary = await self.repos.sessions.analytics_summary(
            provider_scope=scope, owner=owner
        )
        job_stats = await self.repos.batch_jobs.completed_job_cu_stats(
            provider_scope=scope, owner=owner
        )
        completed_jobs = int(job_stats["completed_jobs"])
        avg_cu_per_job = float(job_stats["avg_cu_per_job"])
        total_cu_spent = float(sess_summary["total_cu_spent"])
        est_saved = (
            float(await self.repos.settings.get_value("estimated_cu_saved", 0.0) or 0.0)
            if owner is None
            else 0.0
        )
        return {
            "summary": {
                "total_cu_spent": round(total_cu_spent, 4),
                "total_sessions": int(sess_summary["total_sessions"]),
                "completed_jobs": completed_jobs,
                "estimated_cu_saved": round(est_saved, 4),
                "avg_cu_per_job": avg_cu_per_job,
            },
            "sessions": await self.repos.sessions.list_recent(
                limit=200, provider_scope=scope, owner=owner
            ),
            "snapshots": await self.repos.cu_snapshots.list_recent(
                limit=200, provider_scope=scope, owner=owner
            ),
            "by_accelerator": await self.repos.sessions.by_accelerator_summary(
                provider_scope=scope, owner=owner
            ),
        }


def create_app_state(
    config: Settings | None = None,
    *,
    provider: ColabProvider | None = None,
    auth_backend: Any = None,
) -> AppState:
    """Factory wiring all repositories, providers, and v2 domain services into an AppState."""
    cfg = config or Settings.from_env()
    scope = cfg.provider_scope
    db = Database(cfg.db_path, default_provider_scope=scope)
    repos = Repositories(db, default_settings=build_default_settings(cfg), provider_scope=scope)
    events = EventBus(repos.events)

    active_provider: ColabProvider
    if provider is not None:
        if cfg.is_preview_role and not provider.is_mock:
            raise RuntimeError("COLAB_DEPLOYMENT_ROLE=preview requires MockColabProvider")
        active_provider = provider
    elif cfg.mock_mode or cfg.is_preview_role:
        active_provider = MockColabProvider()
    else:
        active_provider = CliColabProvider(cfg)

    # Dynamic lambda indirection ensures monkeypatching provider.get_usage or swapping state.provider is respected.
    usage_cache = UsageCache(lambda: active_provider.get_usage())
    policy_engine = PolicyEngine(
        expose_account_balance_to_users=cfg.expose_account_balance_to_users
    )
    connections = ActiveConnectionRegistry()
    terminal_manager = TerminalSessionManager()
    budget = BudgetService(
        db,
        repos,
        provider_scope=scope,
        default_max_concurrent_sessions=cfg.max_concurrent_sessions,
        owner_floor_cu=getattr(cfg, "owner_floor_cu", None),
    )
    forecast = ForecastService(repos, budget, provider_scope=scope)
    tunnels = TunnelService(cfg, active_provider, events)
    telemetry = TelemetryService(cfg, repos, active_provider, events)
    watchdog = WatchdogService(cfg, repos, events)
    recipes = RecipeService(repos, active_provider, tunnels, events)
    sessions = SessionService(
        settings=cfg,
        repos=repos,
        provider=active_provider,
        budget=budget,
        tunnels=tunnels,
        telemetry=telemetry,
        watchdog=watchdog,
        recipes=recipes,
        events=events,
    )
    telemetry.bind_sessions(sessions)
    telemetry.bind_usage_cache(usage_cache)
    watchdog.bind_sessions(sessions)
    watchdog.bind_tunnels(tunnels)
    watchdog.bind_usage_cache(usage_cache)
    recipes.bind_sessions(sessions)
    sessions.bind_connections(connections)
    sessions.bind_terminal_manager(terminal_manager)
    sessions.bind_usage_cache(usage_cache)

    scheduler = BatchSchedulerService(cfg, repos, active_provider, sessions, events)
    datasets = DatasetService(repos, events)
    notification_sink = CompositeNotificationSink()
    outbox_dispatcher = CoreOutboxDispatcher(repos.outbox, sink=notification_sink)
    sessions.bind_outbox_dispatcher(outbox_dispatcher)
    watchdog.bind_outbox_dispatcher(outbox_dispatcher)

    backup_participant = SQLiteBackupParticipant(
        participant_name="workbench",
        db_path=cfg.db_path,
        database=db,
    )
    backup_coordinator = LocalBackupCoordinator(
        participants=(backup_participant,),
        enforce_disk_space=True,
    )

    instance_id = uuid.uuid4().hex
    controller_lock = ControllerLock(cfg.resolved_controller_lock_path, instance_id=instance_id)

    app_state = AppState(
        config=cfg,
        db=db,
        repos=repos,
        events=events,
        provider=active_provider,
        budget=budget,
        tunnels=tunnels,
        telemetry=telemetry,
        watchdog=watchdog,
        recipes=recipes,
        sessions=sessions,
        scheduler=scheduler,
        datasets=datasets,
        auth_backend=auth_backend,
        instance_id=instance_id,
        usage_cache=usage_cache,
        policy_engine=policy_engine,
        connections=connections,
        terminal_manager=terminal_manager,
        forecast=forecast,
        notification_sink=notification_sink,
        outbox_dispatcher=outbox_dispatcher,
        backup_participant=backup_participant,
        backup_coordinator=backup_coordinator,
        controller_lock=controller_lock,
    )

    async def _handle_outbox_revoke(owner: str, payload: dict[str, Any]) -> None:
        await app_state.sessions.terminate_sessions_for_owner(
            owner,
            reason=str(payload.get("reason") or "compute_revoked"),
            actor=str(payload.get("actor") or "outbox"),
        )

    outbox_dispatcher.set_revoke_handler(_handle_outbox_revoke)
    usage_cache._fetcher = lambda: app_state.provider.get_usage()
    sessions.bind_instance_id(app_state.instance_id)
    return app_state
