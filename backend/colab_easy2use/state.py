"""Shared AppState container with boot-scoped instance_id, commit-hook snapshots & deep-copy isolation."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from .config import GPU_CATALOG, Settings
from .db.database import Database
from .db.repositories import Repositories, now_ms
from .providers.base import ColabProvider, UsageInfo
from .providers.cli import CliColabProvider
from .providers.mock import MockColabProvider
from .services.budget import BudgetService
from .services.datasets import DatasetService
from .services.events import EventBus
from .services.juicer import compute_cu_juicer
from .services.recipes import RecipeService
from .services.scheduler import BatchSchedulerService
from .services.sessions import SessionService
from .services.telemetry import TelemetryService
from .services.tunnels import TunnelService
from .services.watchdog import WatchdogService

logger = logging.getLogger(__name__)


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
        "theme": "dark",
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

    _usage_cache: UsageInfo = field(
        default_factory=lambda: UsageInfo(
            balance=0.0, rate_per_hour=0.0, active_assignments=0, updated_at=0
        )
    )
    _usage_stale: bool = True
    _refresh_task: asyncio.Task[None] | None = None
    _snapshot_task: asyncio.Task[None] | None = None
    _state_snapshot: dict[str, Any] | None = None
    _snapshot_write_version: int = -1
    _snapshot_built_at: int = 0
    _rebuilding_snapshot: bool = False
    _commit_hook_registered: bool = False
    _started: bool = False

    async def startup(self, *, start_loops: bool = True) -> None:
        """Initialize SQLite, reconcile mode-scoped runtimes (ZERO auto-start!), and prime cached state."""
        if self._started:
            return
        self.sessions.bind_instance_id(self.instance_id)
        await self.db.connect()
        await self.repos.settings.ensure_defaults()

        # Seed usage cache strictly from snapshots of the SAME provider scope & source!
        latest_snap = await self.repos.cu_snapshots.latest(
            source=self.provider.name, provider_scope=self.config.provider_scope
        )
        if latest_snap is not None:
            self._usage_cache = UsageInfo(
                balance=float(latest_snap["balance"]),
                rate_per_hour=float(latest_snap["rate_per_hour"]),
                active_assignments=0,
                updated_at=int(latest_snap["sampled_at"]),
            )
            self._usage_stale = True

        if self.provider.is_mock:
            await self.refresh_usage()
        else:
            self.schedule_background_refresh()

        # HARD INVARIANT: Startup ONLY reconciles existing sessions — NEVER allocates a GPU!
        await self.sessions.reconcile_on_startup(cleanup_orphans=True)
        await self.scheduler.recover_on_startup()

        # Prime the immutable cached state snapshot and register DB commit hook!
        await self._rebuild_state_snapshot()
        if not self._commit_hook_registered:
            self.db.add_commit_hook(self._on_db_commit)
            self._commit_hook_registered = True

        if start_loops:
            await self.telemetry.start_loop()
            await self.watchdog.start_loop()
            await self.scheduler.start_loop()

        self._started = True

    async def shutdown(self) -> None:
        """Gracefully tear down background daemons, tunnels, and database."""
        for task in (self._refresh_task, self._snapshot_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._refresh_task = None
        self._snapshot_task = None

        await self.scheduler.stop_loop()
        await self.watchdog.stop_loop()
        await self.telemetry.stop_loop()
        await self.recipes.shutdown()
        await self.tunnels.stop()
        await self.db.close()
        self._started = False

    def _on_db_commit(self) -> None:
        """Schedule a non-blocking background snapshot rebuild whenever SQLite commits a write."""
        if not self._rebuilding_snapshot:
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

    def schedule_background_refresh(self) -> None:
        """Trigger a deduplicated, non-blocking provider usage refresh."""
        if self._refresh_task is not None and not self._refresh_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._refresh_task = loop.create_task(self.refresh_usage(), name="colab-usage-refresh")

    async def refresh_usage(self) -> UsageInfo:
        """Fetch live usage from provider and update in-memory cache + scoped snapshot ledger."""
        try:
            usage = await self.provider.get_usage()
            prev_balance = self._usage_cache.balance if self._usage_cache.updated_at else usage.balance
            delta = round(usage.balance - prev_balance, 4)
            self._usage_cache = usage
            self._usage_stale = False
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
            logger.warning("Background usage refresh failed: %s", exc)
            self._usage_stale = True
            self._usage_cache.error = "Unable to refresh live provider usage; retrying in background."
            return self._usage_cache

    async def get_settings_view(self) -> dict[str, Any]:
        """Build GET /api/v1/settings response payload."""
        stored = await self.repos.settings.get_all()
        return {
            "revision": int(stored.get("revision", 1)),
            "watchdog_enabled": bool(stored.get("watchdog_enabled", True)),
            "idle_minutes": int(stored.get("idle_minutes", self.config.default_idle_minutes)),
            "gpu_busy_pct": int(stored.get("gpu_busy_pct", self.config.default_gpu_busy_pct)),
            "daily_cu_cap": stored.get("daily_cu_cap"),
            "session_cu_cap": stored.get("session_cu_cap"),
            "auto_fallback": bool(stored.get("auto_fallback", True)),
            "fallback_chain": list(stored.get("fallback_chain", self.config.default_fallback_chain)),
            "auto_stop_on_drain": bool(stored.get("auto_stop_on_drain", True)),
            "juicer_mode": str(stored.get("juicer_mode", "balanced")),
            "theme": str(stored.get("theme", "dark")),
            "language": str(stored.get("language", "zh")),
            "proxy_configured": self.config.proxy_configured,
            "auth_mode": self.config.auth_mode,
            "mock_mode": self.provider.is_mock,
            "instance_id": self.instance_id,
        }

    async def _rebuild_state_snapshot(self) -> dict[str, Any]:
        """Assemble fresh immutable state snapshot using snapshot-isolated WAL reader queries."""
        self._rebuilding_snapshot = True
        try:
            scope = self.config.provider_scope
            write_ver = self.db.write_version
            ts = now_ms()
            cache_age_s = (
                (ts - self._usage_cache.updated_at) / 1000.0 if self._usage_cache.updated_at else 1e9
            )
            is_stale = self._usage_stale or cache_age_s > self.config.state_cache_ttl_s

            stored_settings = await self.repos.settings.get_all()

            active_sessions = await self.repos.sessions.list_active(
                provider_scope=scope, include_external=True
            )
            recent_sessions = await self.repos.sessions.list_recent(limit=30, provider_scope=scope)
            seen_ids = {s["id"] for s in active_sessions}
            merged_sessions = list(active_sessions) + [
                s for s in recent_sessions if s["id"] not in seen_ids
            ]

            # Prefer managed active sessions as primary active_session; surface external only if no managed active exists
            managed_active = [s for s in active_sessions if not s.get("external_unmanaged")]
            active_session = (
                managed_active[0]
                if managed_active
                else (active_sessions[0] if active_sessions else None)
            )
            # Keep RUNNING, STOPPING, AND CLEANUP_PENDING managed sessions in billable exposure
            billable_sessions = [
                s
                for s in managed_active
                if s["status"] in ("RUNNING", "STOPPING", "CLEANUP_PENDING")
            ]

            balance = round(float(self._usage_cache.balance), 2)
            headroom = await self.budget.get_budget_headroom(balance)
            daily_used = headroom["daily_used"]
            active_rate = round(
                sum(float(s.get("rate_per_hour") or 0.0) for s in billable_sessions), 4
            )
            juicer_mode = str(stored_settings.get("juicer_mode", "balanced"))
            juicer = compute_cu_juicer(balance, mode=juicer_mode)

            queue_summary = await self.scheduler.get_queue_summary()
            logs = await self.events.recent(limit=50)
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

            snapshot: dict[str, Any] = {
                "instance_id": self.instance_id,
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
                    "updated_at": int(self._usage_cache.updated_at or ts),
                    "error": self._usage_cache.error,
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
        cache_age_s = (
            (ts - self._usage_cache.updated_at) / 1000.0 if self._usage_cache.updated_at else 1e9
        )
        is_stale = self._usage_stale or cache_age_s > self.config.state_cache_ttl_s

        if refresh or is_stale:
            if self.provider.is_mock and not self._usage_cache.updated_at:
                await self.refresh_usage()
                is_stale = False
            else:
                self.schedule_background_refresh()

        need_rebuild = (
            self._state_snapshot is None
            or self._snapshot_write_version != self.db.write_version
        )
        if need_rebuild:
            if self._state_snapshot is not None and not refresh:
                # Non-blocking stale-while-revalidate (Backend P2-01): NEVER block GET /api/v1/state
                # behind synchronous DB reconstruction even when the writer lock is idle!
                self.schedule_snapshot_rebuild()
                snapshot = self._state_snapshot
            else:
                snapshot = await self._rebuild_state_snapshot()
        else:
            if (ts - self._snapshot_built_at) > 2000:
                self.schedule_snapshot_rebuild()
            snapshot = self._state_snapshot

        assert snapshot is not None
        # Return an independent deep copy so callers/middleware can NEVER mutate shared cached state (P2-01!)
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
        out["user"] = user_info
        # Security P1-03: Scope busy / busy_action strictly to admin or owning principal!
        user_roles = set(user_info.get("roles") or ())
        is_admin = "admin" in user_roles
        user_id = str(user_info.get("id") or "")
        busy_owner = getattr(self.sessions, "busy_owner", None)
        can_see_busy = is_admin or (busy_owner is not None and busy_owner == user_id)
        out["busy"] = bool(self.sessions.busy) if can_see_busy else False
        out["busy_action"] = str(self.sessions.busy_action) if can_see_busy else ""
        out["usage"]["stale"] = bool(is_stale)
        out["usage"]["error"] = (
            "Live usage temporarily unavailable" if self._usage_cache.error else None
        )
        if self._usage_cache.updated_at:
            out["usage"]["balance"] = round(float(self._usage_cache.balance), 2)
            out["usage"]["updated_at"] = int(self._usage_cache.updated_at)
        if self.repos.settings.cached_cu_saved is not None:
            out["usage"]["estimated_cu_saved"] = round(float(self.repos.settings.cached_cu_saved), 4)
        out["telemetry_history"] = live_telemetry
        out["tunnel"] = self.tunnels.get_status()
        out["recipes"] = self.recipes.list_recipes(active_session=active_sess)
        # Round 10 P2 R8-05: Push non-admin owner filter into SQL BEFORE LIMIT for overview logs!
        if isinstance(user, dict):
            roles = user.get("roles") or []
            user_id = str(user.get("id") or "").strip()
            if user_id and "admin" not in roles:
                out["logs"] = await self.events.recent(limit=50, owner=user_id)
        return out

    async def build_analytics(self, *, owner: str | None = None) -> dict[str, Any]:
        """Build GET /api/v1/analytics summary, sessions, snapshots, and per-GPU breakdown."""
        scope = self.config.provider_scope
        sess_summary = await self.repos.sessions.analytics_summary(
            provider_scope=scope, owner=owner
        )
        # P2-03 / Product P2-05: Compute avg_cu_per_job strictly from attributed completed jobs!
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
    """Factory wiring all repositories, providers, and domain services into an AppState."""
    cfg = config or Settings.from_env()
    scope = cfg.provider_scope
    db = Database(cfg.db_path, default_provider_scope=scope)
    repos = Repositories(db, default_settings=build_default_settings(cfg), provider_scope=scope)
    events = EventBus(repos.events)

    active_provider: ColabProvider
    if provider is not None:
        active_provider = provider
    elif cfg.mock_mode:
        active_provider = MockColabProvider()
    else:
        active_provider = CliColabProvider(cfg)

    budget = BudgetService(db, repos, provider_scope=scope)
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
    watchdog.bind_sessions(sessions)
    watchdog.bind_tunnels(tunnels)
    recipes.bind_sessions(sessions)
    scheduler = BatchSchedulerService(cfg, repos, active_provider, sessions, events)
    datasets = DatasetService(repos, events)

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
    )
    sessions.bind_instance_id(app_state.instance_id)
    return app_state
