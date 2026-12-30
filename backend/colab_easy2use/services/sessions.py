"""GPU session lifecycle service: full Emergency Stop barrier, shielded cleanup, fresh-balance 503 fallback."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from typing import Any

from ..auth.authz import ActiveConnectionRegistry
from ..auth.base import AuthForbiddenError, QuotaProfile
from ..config import GPU_BY_ID, Settings
from ..db.repositories import Repositories, normalize_default_session_name, now_ms
from ..observability.redact import redact_sensitive
from ..providers.base import (
    AuthError,
    CapacityError,
    ColabProvider,
    ConfigError,
    NotFoundError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    RuntimeAssignment,
    TerminationError,
)
from .allocation_policy import (
    CapacityCircuitBreaker,
    KeyedLockRegistry,
    build_fallback_candidates,
    compute_equal_jitter_backoff,
    normalize_fallback_mode,
)
from .budget import BudgetExceededError, BudgetService, make_start_fingerprint
from .events import EventBus
from .notifications import CoreOutboxDispatcher, NotificationEvent
from .recipes import RecipeService
from .telemetry import TelemetryService, record_split_accrual
from .tunnels import TunnelService
from .usage_cache import UsageCache
from .watchdog import WatchdogService

logger = logging.getLogger(__name__)

EXEC_PRESETS: dict[str, str] = {
    "nvidia-smi": "nvidia-smi",
    "llama-log": "tail -n 80 /tmp/colab_easy2use/llama.log 2>/dev/null || echo 'No LLaMA-Factory log available yet.'",
    "comfy-log": "tail -n 80 /tmp/colab_easy2use/comfy.log 2>/dev/null || echo 'No ComfyUI log available yet.'",
    "webui-log": "tail -n 80 /tmp/colab_easy2use/webui.log 2>/dev/null || echo 'No Open WebUI log available yet.'",
    "disk-usage": "df -h / /content 2>/dev/null || df -h",
}


class SessionService:
    """Manages billable Colab GPU runtimes with strict CU-burn safety and lifecycle serialization."""

    def __init__(
        self,
        settings: Settings,
        repos: Repositories,
        provider: ColabProvider,
        budget: BudgetService,
        tunnels: TunnelService,
        telemetry: TelemetryService,
        watchdog: WatchdogService,
        recipes: RecipeService,
        events: EventBus,
    ) -> None:
        self.settings = settings
        self.repos = repos
        self.provider = provider
        self.budget = budget
        self.tunnels = tunnels
        self.telemetry = telemetry
        self.watchdog = watchdog
        self.recipes = recipes
        self.events = events

        self._instance_id: str = ""
        self._session_lock_registry = KeyedLockRegistry()
        self._name_lock_registry = KeyedLockRegistry()
        self._key_lock_registry = KeyedLockRegistry()
        self._owner_policy_locks = KeyedLockRegistry()
        self._connections: ActiveConnectionRegistry | None = None
        self._terminal_manager: Any | None = None
        self._usage_cache: UsageCache | None = None
        self._outbox_dispatcher: CoreOutboxDispatcher | None = None
        self._capacity_breaker = CapacityCircuitBreaker()
        self._capacity_breakers: dict[str, CapacityCircuitBreaker] = {}
        self._owner_start_tasks: dict[str, set[asyncio.Task[Any]]] = {}
        self._async_ops_tasks: set[asyncio.Task[Any]] = set()

        # Emergency-stop barrier: ref-counted + serialized lock so overlapping stop_all() calls
        # NEVER reopen admission prematurely until ALL stop_all() invocations finish & verify!
        self._emergency_stop_epoch: int = 0
        self._stop_all_lock = asyncio.Lock()
        self._stop_all_active_count: int = 0
        self._stop_all_in_progress: bool = False
        self._inflight_start_tasks: set[asyncio.Task[Any]] = set()
        self._inflight_start_sessions: set[str] = set()
        self._untracked_external: list[dict[str, Any]] = []

        self._busy_ops: dict[str, tuple[str | None, str]] = {}
        self._busy_override: bool | None = None
        self._busy_action_override: str | None = None
        self._busy_owner_override: str | None = None
        self.last_retry_count: int = 0

    def _begin_busy(self, action: str, owner: str | None = None) -> str:
        tok = uuid.uuid4().hex
        self._busy_ops[tok] = (owner, action)
        return tok

    def _end_busy(self, tok: str) -> None:
        self._busy_ops.pop(tok, None)

    @property
    def busy(self) -> bool:
        if self._busy_override is not None:
            return self._busy_override
        return bool(self._busy_ops)

    @busy.setter
    def busy(self, value: bool) -> None:
        self._busy_override = bool(value) if value else None
        if not value:
            self._busy_ops.clear()

    @property
    def busy_action(self) -> str:
        if self._busy_action_override is not None:
            return self._busy_action_override
        if not self._busy_ops:
            return ""
        return next(reversed(self._busy_ops.values()))[1]

    @busy_action.setter
    def busy_action(self, value: str) -> None:
        self._busy_action_override = value if value else None

    @property
    def busy_owner(self) -> str | None:
        if self._busy_owner_override is not None:
            return self._busy_owner_override
        if not self._busy_ops:
            return None
        return next(reversed(self._busy_ops.values()))[0]

    @busy_owner.setter
    def busy_owner(self, value: str | None) -> None:
        self._busy_owner_override = value

    def _breaker_for(self, accelerator: str) -> CapacityCircuitBreaker:
        key = accelerator.strip().upper()
        br = self._capacity_breakers.get(key)
        if br is None:
            br = CapacityCircuitBreaker()
            self._capacity_breakers[key] = br
        return br

    async def _count_pending_operations(self, *, conn: Any = None) -> int:
        sql = (
            "SELECT COUNT(*) AS c FROM operations "
            "WHERE provider_scope = ? AND status IN ('PENDING', 'CLEANUP_PENDING')"
        )
        params = (self.provider_scope,)
        if conn is not None:
            async with conn.execute(sql, params) as cur:
                row = await cur.fetchone()
            return int(row["c"]) if row is not None else 0
        row = await self.repos.db.fetchone(sql, params)
        return int(row["c"]) if row is not None else 0

    async def get_emergency_lock_state(self) -> dict[str, Any]:
        """Read persistent Emergency Stop-All lock state & real drain verification from SQLite (Wire Contract #2)."""
        stored = await self.repos.settings.get_internal("_emergency_stop_lock")
        data = stored if isinstance(stored, dict) else {}
        locked = bool(data.get("locked", False))
        rev = int(data.get("revision") or 0)
        active_managed = await self.repos.sessions.list_active(
            provider_scope=self.provider_scope,
            include_external=False,
        )
        pending_ops = await self._count_pending_operations()
        drain_verified = (
            len(active_managed) == 0
            and pending_ops == 0
            and not self._stop_all_in_progress
        )
        return {
            "emergency_stop_locked": locked,
            "drain_verified": drain_verified,
            "lock_revision": rev,
            "reason": data.get("reason"),
            "locked_at_ms": data.get("locked_at_ms"),
            "locked_by": data.get("locked_by"),
        }

    async def _engage_emergency_stop_lock(
        self,
        *,
        reason: str = "emergency_stop_all",
        actor: str = "admin",
    ) -> int:
        """Persist Emergency Stop-All lock atomically in SQLite settings so restarts/schedulers stay locked."""
        async with self.repos.db.transaction(immediate=True) as conn:
            stored = await self.repos.settings.get_internal("_emergency_stop_lock", conn=conn)
            prev = stored if isinstance(stored, dict) else {}
            new_rev = int(prev.get("revision") or 0) + 1
            await self.repos.settings.set_internal(
                "_emergency_stop_lock",
                {
                    "locked": True,
                    "revision": new_rev,
                    "reason": str(reason or "emergency_stop_all")[:128],
                    "locked_by": str(actor or "admin")[:128],
                    "locked_at_ms": now_ms(),
                },
                conn=conn,
            )
            return new_rev

    async def clear_emergency_stop_lock(
        self,
        *,
        expected_lock_revision: int,
        actor: str = "admin",
        reason: str = "admin_unlock",
    ) -> dict[str, Any]:
        """Clear persistent Emergency Stop-All lock ONLY after verified drain & OCC revision match (Wire Contract #2)."""
        if self._stop_all_in_progress:
            raise ProviderError(
                "Emergency Stop All is still in progress; wait for drain verification before unlocking.",
                code="drain_not_verified",
                status_code=409,
                retryable=False,
            )

        # Verify zero live managed runtimes exist upstream (ignore quarantined external_unmanaged IDs)
        try:
            remote_runtimes = await self.provider.list_runtimes()
        except Exception as exc:
            raise ProviderError(
                f"Cannot verify remote runtime drain before clearing emergency stop lock: {exc}",
                code="drain_verification_unavailable",
                status_code=503,
                retryable=True,
            ) from exc

        ext_rows = await self.repos.sessions.list_active(
            provider_scope=self.provider_scope,
            include_external=True,
        )
        quarantined_pids = {
            str(r["provider_id"])
            for r in ext_rows
            if r.get("external_unmanaged") and r.get("provider_id")
        }
        live_non_quarantined = [
            rt.provider_id for rt in remote_runtimes if rt.provider_id not in quarantined_pids
        ]
        if live_non_quarantined:
            raise ProviderError(
                f"Cannot clear emergency stop lock: {len(live_non_quarantined)} live remote runtime(s) still detected upstream.",
                code="drain_not_verified",
                status_code=409,
                retryable=False,
                details={"live_runtime_count": len(live_non_quarantined)},
            )

        async with self.repos.db.transaction(immediate=True) as conn:
            stored = await self.repos.settings.get_internal("_emergency_stop_lock", conn=conn)
            cur = stored if isinstance(stored, dict) else {}
            actual_rev = int(cur.get("revision") or 0)
            if int(expected_lock_revision) != actual_rev:
                raise ProviderError(
                    f"Emergency lock revision mismatch (expected {expected_lock_revision}, actual {actual_rev}).",
                    code="lock_revision_conflict",
                    status_code=409,
                    retryable=False,
                    details={"expected_lock_revision": expected_lock_revision, "actual_lock_revision": actual_rev},
                )
            active_managed = await self.repos.sessions.list_active(
                provider_scope=self.provider_scope,
                include_external=False,
                conn=conn,
            )
            pending_ops = await self._count_pending_operations(conn=conn)
            if active_managed or pending_ops > 0 or self._stop_all_in_progress:
                raise ProviderError(
                    f"Cannot clear emergency stop lock while {len(active_managed)} managed GPU session(s) and {pending_ops} pending operation(s) remain.",
                    code="drain_not_verified",
                    status_code=409,
                    retryable=False,
                    details={"active_count": len(active_managed), "pending_operations": pending_ops},
                )
            new_rev = actual_rev + 1
            await self.repos.settings.set_internal(
                "_emergency_stop_lock",
                {
                    "locked": False,
                    "revision": new_rev,
                    "reason": str(reason or "admin_unlock")[:128],
                    "unlocked_by": str(actor or "admin")[:128],
                    "unlocked_at_ms": now_ms(),
                },
                conn=conn,
            )

        await self.events.publish(
            level="info",
            event_type="gpu.emergency_lock_cleared",
            owner=actor,
            message=f"Emergency Stop-All lock cleared by {actor} after verified drain",
            payload={"lock_revision": new_rev, "reason": reason},
        )
        return {
            "ok": True,
            "emergency_stop_locked": False,
            "drain_verified": True,
            "lock_revision": new_rev,
        }

    def bind_instance_id(self, instance_id: str) -> None:
        self._instance_id = instance_id

    def bind_connections(self, connections: ActiveConnectionRegistry) -> None:
        self._connections = connections

    def bind_terminal_manager(self, terminal_manager: Any) -> None:
        self._terminal_manager = terminal_manager

    def bind_usage_cache(self, usage_cache: UsageCache) -> None:
        self._usage_cache = usage_cache

    def bind_outbox_dispatcher(self, dispatcher: CoreOutboxDispatcher) -> None:
        self._outbox_dispatcher = dispatcher

    @property
    def provider_scope(self) -> str:
        return self.settings.provider_scope

    def session_lock(self, session_id: str) -> contextlib.AbstractAsyncContextManager[None]:
        return self._session_lock_registry.lock(session_id)

    def get_lock(self, session_id: str) -> asyncio.Lock:
        return self._session_lock_registry.get_or_create_lock(session_id)

    def _get_name_lock(self, session_name: str) -> asyncio.Lock:
        return self._name_lock_registry.get_or_create_lock(session_name)

    def _get_key_lock(self, request_key: str) -> asyncio.Lock:
        return self._key_lock_registry.get_or_create_lock(request_key)

    def _get_owner_policy_lock(self, owner: str) -> asyncio.Lock:
        return self._owner_policy_locks.get_or_create_lock(owner)

    async def _accrue_session_until(
        self,
        session: dict[str, Any],
        *,
        end_ts: int,
        source: str = "session_stop",
        conn: Any = None,
    ) -> tuple[float, float, int]:
        """Monotonically accrue remaining elapsed CU from `last_accounted_at` up to `end_ts`."""
        prev_acct = int(
            session.get("last_accounted_at")
            or session.get("started_at")
            or session.get("created_at")
            or end_ts
        )
        effective_ts = max(prev_acct, end_ts)
        # Interrupted/pending/stopping/starting recovery runtimes MUST accrue from created_at
        # even if started_at/provider_id was never recorded (Round 9 P0-06!)
        has_started = bool(
            session.get("started_at")
            or session.get("provider_id")
            or session.get("status") in {"STARTING", "STOPPING", "CLEANUP_PENDING"}
        )
        elapsed_s = max(0.0, (effective_ts - prev_acct) / 1000.0) if has_started else 0.0
        rate = float(session.get("rate_per_hour") or 0.0)
        delta_cu = round((elapsed_s / 3600.0) * rate, 6)
        prev_cu_exact = float(session.get("cu_used_exact") or session.get("cu_used") or 0.0)
        final_cu = round(prev_cu_exact + delta_cu, 6)
        if delta_cu > 0:
            await record_split_accrual(
                self.repos,
                session_id=session["id"],
                prev_ts=prev_acct,
                now_ts=effective_ts,
                delta_cu=delta_cu,
                rate_per_hour=rate,
                balance=None,
                source=source,
                conn=conn,
            )
        return final_cu, delta_cu, effective_ts

    async def reconcile_on_startup(self, *, cleanup_orphans: bool = True) -> dict[str, Any]:
        """Reconcile DB sessions against provider runtimes on boot.

        HARD INVARIANTS:
        - NEVER calls provider.allocate() on startup!
        - Scoped to `self.provider_scope` so mock & real ledgers never collide!
        - Terminates ONLY positively identified provider_ids (NEVER guesses by name on external runtimes!).
        - Accrues elapsed CU on recovered pending runtimes before marking STOPPED!
        - Quarantines unknown external runtimes as `external_unmanaged=True, owner='external'`
          so watchdog and scheduler NEVER automatically destroy or commandeer them!
        """
        reconciled_running = 0
        marked_gone = 0
        orphans_cleaned = 0
        external_adopted = 0
        cleanup_failed = 0

        try:
            remote_runtimes = await self.provider.list_runtimes()
        except Exception as exc:
            logger.warning(
                "Startup provider reconcile skipped (%s): %s",
                type(exc).__name__,
                str(exc) or repr(exc),
            )
            # Round 9 P0-01/P0-06: Even when provider inventory is unreachable on boot,
            # transition persisted STARTING rows into CLEANUP_PENDING (with elapsed CU accrued
            # from created_at!) so watchdog retries them once inventory recovers!
            active_on_err = await self.repos.sessions.list_active(
                provider_scope=self.provider_scope, include_external=False
            )
            err_pending = 0
            for row in active_on_err:
                if row["status"] in {"STARTING", "STOPPING", "CLEANUP_PENDING"}:
                    async with self.repos.db.transaction(immediate=True) as conn:
                        final_cu, _d, eff_ts = await self._accrue_session_until(
                            row, end_ts=now_ms(), source="accrual", conn=conn
                        )
                        await self.repos.sessions.update(
                            row["id"],
                            {
                                "status": "CLEANUP_PENDING",
                                "last_accounted_at": eff_ts,
                                "cu_used": final_cu,
                                "stop_reason": row.get("stop_reason")
                                or "startup_reconcile_inventory_error",
                                "error": row.get("error")
                                or f"Startup provider inventory unavailable; retained as CLEANUP_PENDING: {exc}",
                            },
                            conn=conn,
                        )
                    err_pending += 1
            return {
                "reconciled_running": 0,
                "marked_gone": 0,
                "orphans_cleaned": 0,
                "external_adopted": 0,
                "cleanup_failed": err_pending,
                "error": str(exc),
            }

        remote_by_id = {rt.provider_id: rt for rt in remote_runtimes}
        active_rows = await self.repos.sessions.list_active(
            provider_scope=self.provider_scope, include_external=True
        )
        matched_remote_ids: set[str] = set()
        ts_now = now_ms()

        for row in active_rows:
            sid = row["id"]
            pid = row.get("provider_id")
            status = row["status"]
            is_external = bool(row.get("external_unmanaged"))

            # Previously quarantined external runtime: keep quarantined if still alive, mark gone if absent
            if is_external:
                if pid and pid in remote_by_id:
                    matched_remote_ids.add(pid)
                    reconciled_running += 1
                else:
                    await self.repos.sessions.update(
                        sid,
                        {
                            "status": "STOPPED",
                            "allocation_phase": "VERIFIED_ABSENT",
                            "stopped_at": ts_now,
                            "release_verified_at_ms": ts_now,
                            "stop_reason": "external_gone",
                        },
                    )
                    marked_gone += 1
                continue

            if status in {"STOPPING", "CLEANUP_PENDING"}:
                matched_pid = pid if (pid and pid in remote_by_id) else None
                if matched_pid is not None:
                    matched_remote_ids.add(matched_pid)
                    try:
                        await self.provider.terminate(matched_pid, name=row["name"])
                        # Round 7 P0-05/P0-06: Verify absence after startup terminate (never accept silent no-op!)
                        post_inv = await self.provider.list_runtimes()
                        if any(r.provider_id == matched_pid for r in post_inv):
                            raise TerminationError(
                                f"Runtime '{matched_pid}' still present in provider inventory after startup terminate."
                            )
                        async with self.repos.db.transaction(immediate=True) as conn:
                            final_cu, _d, eff_ts = await self._accrue_session_until(
                                row, end_ts=now_ms(), source="session_stop", conn=conn
                            )
                            await self.repos.sessions.update(
                                sid,
                                {
                                    "provider_id": matched_pid,
                                    "status": "STOPPED",
                                    "allocation_phase": "VERIFIED_ABSENT",
                                    "stopped_at": eff_ts,
                                    "stop_decided_at_ms": row.get("stop_decided_at_ms") or eff_ts,
                                    "stop_requested_at_ms": row.get("stop_requested_at_ms") or eff_ts,
                                    "release_verified_at_ms": eff_ts,
                                    "last_accounted_at": eff_ts,
                                    "cu_used": final_cu,
                                    "drain_owned": False,
                                    "stop_reason": "startup_cleanup_recovered",
                                    "error": None,
                                },
                                conn=conn,
                            )
                            await self.repos.operations.reconcile_session_verified_stopped(
                                sid,
                                provider_scope=self.provider_scope,
                                updated_at_ms=eff_ts,
                                conn=conn,
                            )
                        orphans_cleaned += 1
                    except Exception as exc:
                        async with self.repos.db.transaction(immediate=True) as conn:
                            final_cu, _d, eff_ts = await self._accrue_session_until(
                                row, end_ts=now_ms(), source="accrual", conn=conn
                            )
                            await self.repos.sessions.update(
                                sid,
                                {
                                    "provider_id": matched_pid,
                                    "status": "CLEANUP_PENDING",
                                    "last_accounted_at": eff_ts,
                                    "cu_used": final_cu,
                                    "error": str(exc),
                                },
                                conn=conn,
                            )
                        cleanup_failed += 1
                elif pid is None:
                    # Round 8 P0-06 / Product P0-01: Unidentified STOPPING or CLEANUP_PENDING (provider_id=None)
                    # MUST NEVER be cleared to STOPPED on restart — accrue elapsed CU and retain CLEANUP_PENDING!
                    async with self.repos.db.transaction(immediate=True) as conn:
                        final_cu, _d, eff_ts = await self._accrue_session_until(
                            row, end_ts=now_ms(), source="accrual", conn=conn
                        )
                        await self.repos.sessions.update(
                            sid,
                            {
                                "status": "CLEANUP_PENDING",
                                "last_accounted_at": eff_ts,
                                "cu_used": final_cu,
                                "error": row.get("error")
                                or "Unidentified allocation retained as CLEANUP_PENDING across restart",
                            },
                            conn=conn,
                        )
                    cleanup_failed += 1
                else:
                    async with self.repos.db.transaction(immediate=True) as conn:
                        final_cu, _d, eff_ts = await self._accrue_session_until(
                            row, end_ts=now_ms(), source="session_stop", conn=conn
                        )
                        await self.repos.sessions.update(
                            sid,
                            {
                                "status": "STOPPED",
                                "allocation_phase": "VERIFIED_ABSENT",
                                "stopped_at": eff_ts,
                                "stop_decided_at_ms": row.get("stop_decided_at_ms") or eff_ts,
                                "stop_requested_at_ms": row.get("stop_requested_at_ms") or eff_ts,
                                "release_verified_at_ms": eff_ts,
                                "last_accounted_at": eff_ts,
                                "cu_used": final_cu,
                                "drain_owned": False,
                                "stop_reason": "reconciled_gone",
                                "error": None,
                            },
                            conn=conn,
                        )
                        await self.repos.operations.reconcile_session_verified_stopped(
                            sid,
                            provider_scope=self.provider_scope,
                            updated_at_ms=eff_ts,
                            conn=conn,
                        )
                    marked_gone += 1
                continue

            if status == "STARTING":
                matched_pid = pid if (pid and pid in remote_by_id) else None
                if matched_pid is not None:
                    matched_remote_ids.add(matched_pid)
                    if cleanup_orphans:
                        try:
                            await self.provider.terminate(matched_pid, name=row["name"])
                            post_inv = await self.provider.list_runtimes()
                            if any(r.provider_id == matched_pid for r in post_inv):
                                raise TerminationError(
                                    f"Runtime '{matched_pid}' still present after startup orphan cleanup."
                                )
                            orphans_cleaned += 1
                            async with self.repos.db.transaction(immediate=True) as conn:
                                final_cu, _d, eff_ts = await self._accrue_session_until(
                                    row, end_ts=now_ms(), source="session_stop", conn=conn
                                )
                                await self.repos.sessions.update(
                                    sid,
                                    {
                                        "provider_id": matched_pid,
                                        "status": "STOPPED",
                                        "allocation_phase": "VERIFIED_ABSENT",
                                        "stopped_at": eff_ts,
                                        "stop_decided_at_ms": row.get("stop_decided_at_ms") or eff_ts,
                                        "stop_requested_at_ms": row.get("stop_requested_at_ms") or eff_ts,
                                        "release_verified_at_ms": eff_ts,
                                        "last_accounted_at": eff_ts,
                                        "cu_used": final_cu,
                                        "drain_owned": False,
                                        "stop_reason": "startup_interrupted_orphan_cleaned",
                                        "error": None,
                                    },
                                    conn=conn,
                                )
                        except Exception as exc:
                            await self.repos.sessions.update(
                                sid,
                                {
                                    "provider_id": matched_pid,
                                    "status": "CLEANUP_PENDING",
                                    "error": str(exc),
                                },
                            )
                            cleanup_failed += 1
                    else:
                        await self.repos.sessions.update(
                            sid,
                            {
                                "provider_id": matched_pid,
                                "status": "CLEANUP_PENDING",
                                "error": "Startup interrupted while allocation was active",
                            },
                        )
                elif pid is None:
                    # Round 8 Product P0-01: Unidentified STARTING (provider_id=None) crashed before
                    # confirming endpoint identity — retain CLEANUP_PENDING rather than fabricating STOPPED!
                    async with self.repos.db.transaction(immediate=True) as conn:
                        final_cu, _d, eff_ts = await self._accrue_session_until(
                            row, end_ts=now_ms(), source="accrual", conn=conn
                        )
                        await self.repos.sessions.update(
                            sid,
                            {
                                "status": "CLEANUP_PENDING",
                                "last_accounted_at": eff_ts,
                                "cu_used": final_cu,
                                "stop_reason": row.get("stop_reason") or "startup_interrupted_unidentified",
                                "error": row.get("error")
                                or "Startup interrupted before provider identity confirmation; retained as CLEANUP_PENDING",
                            },
                            conn=conn,
                        )
                    cleanup_failed += 1
                else:
                    # Round 10 P1 NEW-01: Accrue elapsed CU from created_at before marking
                    # an identified interrupted STARTING row STOPPED when absent from startup inventory!
                    async with self.repos.db.transaction(immediate=True) as conn:
                        final_cu, _d, eff_ts = await self._accrue_session_until(
                            row, end_ts=now_ms(), source="session_stop", conn=conn
                        )
                        await self.repos.sessions.update(
                            sid,
                            {
                                "status": "STOPPED",
                                "allocation_phase": "VERIFIED_ABSENT",
                                "stopped_at": eff_ts,
                                "stop_decided_at_ms": row.get("stop_decided_at_ms") or eff_ts,
                                "stop_requested_at_ms": row.get("stop_requested_at_ms") or eff_ts,
                                "release_verified_at_ms": eff_ts,
                                "last_accounted_at": eff_ts,
                                "cu_used": final_cu,
                                "drain_owned": False,
                                "stop_reason": "startup_interrupted",
                            },
                            conn=conn,
                        )
                    marked_gone += 1
                continue

            # status == 'RUNNING'
            if pid and pid in remote_by_id:
                matched_remote_ids.add(pid)
                reconciled_running += 1
            else:
                async with self.repos.db.transaction(immediate=True) as conn:
                    final_cu, _d, eff_ts = await self._accrue_session_until(
                        row, end_ts=now_ms(), source="session_stop", conn=conn
                    )
                    await self.repos.sessions.update(
                        sid,
                        {
                            "status": "STOPPED",
                            "allocation_phase": "VERIFIED_ABSENT",
                            "stopped_at": eff_ts,
                            "stop_decided_at_ms": row.get("stop_decided_at_ms") or eff_ts,
                            "stop_requested_at_ms": row.get("stop_requested_at_ms") or eff_ts,
                            "release_verified_at_ms": eff_ts,
                            "last_accounted_at": eff_ts,
                            "cu_used": final_cu,
                            "drain_owned": False,
                            "stop_reason": "reconciled_gone",
                        },
                        conn=conn,
                    )
                marked_gone += 1

        # Quarantine unknown external runtimes as read-only (`external_unmanaged=True`) —
        # NEVER auto-destroy or commandeer a user's unrelated external Colab session!
        self._untracked_external.clear()
        for pid, rt in remote_by_id.items():
            if pid in matched_remote_ids:
                continue
            ts = now_ms()
            acc = rt.accelerator.upper() if rt.accelerator else "T4"
            spec = GPU_BY_ID.get(acc)
            adopted = await self.repos.sessions.create(
                {
                    "provider_id": pid,
                    "provider_scope": self.provider_scope,
                    "owner": "external",
                    "external_unmanaged": True,
                    "name": rt.name or pid,
                    "accelerator": acc,
                    "high_mem": rt.high_mem,
                    "status": "RUNNING",
                    "allocation_phase": "IDENTIFIED",
                    "created_at": rt.created_at or ts,
                    "started_at": rt.created_at or ts,
                    "last_activity_at": ts,
                    "last_accounted_at": ts,
                    "rate_per_hour": spec.rate_per_hour if spec else rt.rate_per_hour,
                    "vram_total_mb": float(spec.vram_gb * 1024) if spec else rt.vram_total_mb,
                }
            )
            external_adopted += 1
            self._untracked_external.append(adopted)
            await self.events.publish(
                level="warn",
                event_type="session.external_adopted",
                entity_id=adopted["id"],
                owner="external",
                message=(
                    f"Quarantined pre-existing external runtime '{rt.name}' ({acc}, id={pid}) "
                    "as read-only (exempt from watchdog/scheduler). Stop explicitly if unintended."
                ),
                payload={
                    "provider_id": pid,
                    "accelerator": acc,
                    "session_id": adopted["id"],
                    "external_unmanaged": True,
                },
            )

        return {
            "reconciled_running": reconciled_running,
            "marked_gone": marked_gone,
            "orphans_cleaned": orphans_cleaned,
            "external_adopted": external_adopted,
            "cleanup_failed": cleanup_failed,
        }

    async def start_session(
        self,
        *,
        accelerator: str = "L4",
        session_name: str = "main",
        high_mem: bool = False,
        auto_fallback: bool | None = None,
        fallback_chain: list[str] | None = None,
        min_vram_gb: int | None = None,
        require_bf16: bool = False,
        cu_cap: float | None = None,
        duration_minutes: int | None = None,
        confirmed: bool = False,
        owner: str = "local",
        request_key: str | None = None,
        expected_mock_mode: bool | None = None,
        expected_instance_id: str | None = None,
        shared_worker: bool = False,
        allow_scheduler: bool = False,
        allow_higher_cost_fallback: bool = False,
        fallback_mode: str | None = None,
        max_rate_per_hour: float | None = None,
        is_admin: bool = True,
        principal_quota: QuotaProfile | None = None,
    ) -> dict[str, Any]:
        """Start a GPU session with pre-await Emergency Stop barrier, mode binding & atomic budget guard."""
        if not confirmed:
            raise ConfigError(
                "Paid GPU allocation requires explicit confirmation (`confirmed: true`)."
            )

        # Provider-mode & server-instance binding guard (Product P0-10)
        if expected_mock_mode is not None and bool(expected_mock_mode) != bool(self.provider.is_mock):
            raise ProviderError(
                "Provider mode changed since confirmation; refresh state and re-confirm.",
                code="provider_mode_changed",
                status_code=409,
                retryable=False,
            )
        if (
            expected_instance_id is not None
            and self._instance_id
            and expected_instance_id != self._instance_id
        ):
            raise ProviderError(
                "Server instance changed since confirmation; refresh state and re-confirm.",
                code="provider_mode_changed",
                status_code=409,
                retryable=False,
            )

        # HARD INVARIANT (P0-01): Reject admission & capture barrier BEFORE the very first await!
        if self._stop_all_in_progress:
            raise ProviderError(
                "Emergency Stop All is currently in progress; try again after cleanup completes.",
                code="emergency_stop_in_progress",
                status_code=409,
                retryable=False,
            )

        requested_acc = (accelerator or "").strip().upper()
        if requested_acc not in GPU_BY_ID:
            raise ConfigError(
                f"Unsupported accelerator '{accelerator}'. Allowed: {', '.join(sorted(GPU_BY_ID))}"
            )

        clean_name = (session_name or "main").strip()
        if not clean_name:
            raise ConfigError("session_name cannot be empty.")

        req_min_vram = max(0, int(min_vram_gb or 0))
        start_epoch = self._emergency_stop_epoch

        inner_task = asyncio.create_task(
            self._start_pipeline(
                requested_acc=requested_acc,
                session_name=clean_name,
                high_mem=high_mem,
                auto_fallback=auto_fallback,
                fallback_chain=fallback_chain,
                min_vram_gb=req_min_vram,
                require_bf16=require_bf16,
                cu_cap=cu_cap,
                duration_minutes=duration_minutes,
                owner=owner,
                request_key=request_key,
                shared_worker=shared_worker,
                allow_scheduler=allow_scheduler,
                start_epoch=start_epoch,
                allow_higher_cost_fallback=allow_higher_cost_fallback,
                fallback_mode=fallback_mode,
                max_rate_per_hour=max_rate_per_hour,
                is_admin=is_admin,
                principal_quota=principal_quota,
            ),
            name=f"start-session-{clean_name}",
        )
        self._inflight_start_tasks.add(inner_task)
        self._owner_start_tasks.setdefault(owner, set()).add(inner_task)
        try:
            return await inner_task
        except asyncio.CancelledError:
            if not inner_task.done():
                inner_task.cancel()
            while not inner_task.done():
                try:
                    await asyncio.shield(inner_task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if self._stop_all_in_progress or self._emergency_stop_epoch != start_epoch:
                raise ProviderError(
                    f"Startup for '{clean_name}' aborted by Emergency Stop.",
                    code="session_stopped_during_start",
                    status_code=409,
                    retryable=False,
                ) from None
            raise
        finally:
            self._inflight_start_tasks.discard(inner_task)
            bucket = self._owner_start_tasks.get(owner)
            if bucket is not None:
                bucket.discard(inner_task)
                if not bucket:
                    self._owner_start_tasks.pop(owner, None)

    async def _start_pipeline(
        self,
        *,
        requested_acc: str,
        session_name: str,
        high_mem: bool,
        auto_fallback: bool | None,
        fallback_chain: list[str] | None,
        min_vram_gb: int,
        require_bf16: bool,
        cu_cap: float | None,
        duration_minutes: int | None = None,
        owner: str,
        request_key: str | None,
        shared_worker: bool,
        allow_scheduler: bool,
        start_epoch: int,
        allow_higher_cost_fallback: bool = False,
        fallback_mode: str | None = None,
        max_rate_per_hour: float | None = None,
        is_admin: bool = True,
        principal_quota: QuotaProfile | None = None,
    ) -> dict[str, Any]:
        # Validate provider config BEFORE touching budget or allocate() (0 allocs on invalid config!)
        await self.provider.validate_config()
        self._assert_emergency_barrier(start_epoch, session_name)

        # Enforce persistent Emergency Stop-All lock across restarts & callers (Wire Contract #2)
        lock_state = await self.get_emergency_lock_state()
        if lock_state.get("emergency_stop_locked"):
            raise ProviderError(
                "Emergency Stop All lock is active; administrator must verify drain and unlock before starting new GPUs.",
                code="emergency_stop_locked",
                status_code=409,
                retryable=False,
                details={
                    "lock_revision": lock_state.get("lock_revision"),
                    "drain_verified": lock_state.get("drain_verified"),
                },
            )

        # Enforce protection-plane paid-start gate at service layer (covers scheduler & direct callers!)
        deployment_role = getattr(self.settings, "deployment_role", "active")
        if hasattr(self.watchdog, "get_protection_status"):
            prot = self.watchdog.get_protection_status(
                deployment_role=deployment_role,
                stop_all_in_progress=self._stop_all_in_progress,
                emergency_stop_locked=bool(lock_state.get("emergency_stop_locked", False)),
            )
            if deployment_role == "active" and not prot.get("accept_paid_starts", True):
                raise ProviderError(
                    f"Paid GPU starts are temporarily paused while protection plane is degraded ({prot.get('reason')}).",
                    code="protection_plane_degraded",
                    status_code=503,
                    retryable=True,
                    details={"reason": prot.get("reason")},
                )

        # Strict ref-counted lock ordering: Owner Policy Lock -> Session Name Lock -> Request Key Lock
        async with self._owner_policy_locks.lock(owner):
            async with self._name_lock_registry.lock(f"{owner}:{session_name}"):
                self._assert_emergency_barrier(start_epoch, session_name)
                if request_key:
                    async with self._key_lock_registry.lock(f"{owner}:{request_key}"):
                        return await self._start_serialized(
                            requested_acc=requested_acc,
                            session_name=session_name,
                            high_mem=high_mem,
                            auto_fallback=auto_fallback,
                            fallback_chain=fallback_chain,
                            min_vram_gb=min_vram_gb,
                            require_bf16=require_bf16,
                            cu_cap=cu_cap,
                            duration_minutes=duration_minutes,
                            owner=owner,
                            request_key=request_key,
                            shared_worker=shared_worker,
                            allow_scheduler=allow_scheduler,
                            start_epoch=start_epoch,
                            allow_higher_cost_fallback=allow_higher_cost_fallback,
                            fallback_mode=fallback_mode,
                            max_rate_per_hour=max_rate_per_hour,
                            is_admin=is_admin,
                            principal_quota=principal_quota,
                        )
                return await self._start_serialized(
                    requested_acc=requested_acc,
                    session_name=session_name,
                    high_mem=high_mem,
                    auto_fallback=auto_fallback,
                    fallback_chain=fallback_chain,
                    min_vram_gb=min_vram_gb,
                    require_bf16=require_bf16,
                    cu_cap=cu_cap,
                    duration_minutes=duration_minutes,
                    owner=owner,
                    request_key=request_key,
                    shared_worker=shared_worker,
                    allow_scheduler=allow_scheduler,
                    start_epoch=start_epoch,
                    allow_higher_cost_fallback=allow_higher_cost_fallback,
                    fallback_mode=fallback_mode,
                    max_rate_per_hour=max_rate_per_hour,
                    is_admin=is_admin,
                    principal_quota=principal_quota,
                )

    def _assert_emergency_barrier(self, start_epoch: int, session_name: str) -> None:
        if self._stop_all_in_progress or self._emergency_stop_epoch != start_epoch:
            raise ProviderError(
                f"Startup for '{session_name}' aborted by Emergency Stop.",
                code="session_stopped_during_start",
                status_code=409,
                retryable=False,
            )

    async def _start_serialized(
        self,
        *,
        requested_acc: str,
        session_name: str,
        high_mem: bool,
        auto_fallback: bool | None,
        fallback_chain: list[str] | None,
        min_vram_gb: int,
        require_bf16: bool,
        cu_cap: float | None,
        duration_minutes: int | None = None,
        owner: str,
        request_key: str | None,
        shared_worker: bool,
        allow_scheduler: bool,
        start_epoch: int,
        allow_higher_cost_fallback: bool = False,
        fallback_mode: str | None = None,
        max_rate_per_hour: float | None = None,
        is_admin: bool = True,
        principal_quota: QuotaProfile | None = None,
    ) -> dict[str, Any]:
        self._assert_emergency_barrier(start_epoch, session_name)

        cur_settings = await self.repos.settings.get_all()
        eff_auto_fallback = (
            bool(cur_settings.get("auto_fallback", True))
            if auto_fallback is None
            else bool(auto_fallback)
        )
        eff_fallback_chain = (
            [str(x).strip().upper() for x in fallback_chain]
            if fallback_chain is not None
            else [
                str(x).strip().upper()
                for x in cur_settings.get("fallback_chain", self.settings.default_fallback_chain)
            ]
        )
        eff_mode = normalize_fallback_mode(
            fallback_mode, allow_higher_cost_fallback=allow_higher_cost_fallback
        )
        fingerprint = make_start_fingerprint(
            owner=owner,
            session_name=session_name,
            accelerator=requested_acc,
            high_mem=high_mem,
            cu_cap=cu_cap,
            min_vram_gb=min_vram_gb,
            require_bf16=require_bf16,
            auto_fallback=eff_auto_fallback,
            fallback_chain=eff_fallback_chain,
            shared_worker=shared_worker,
            allow_scheduler=allow_scheduler,
            allow_higher_cost_fallback=(eff_mode == "explicit_higher_cap") if (allow_higher_cost_fallback or fallback_mode is not None) else None,
            max_rate_per_hour=max_rate_per_hour,
            duration_minutes=duration_minutes,
        )

        # Fast idempotency check (scope + owner + complete resolved fingerprint validated)
        if request_key:
            existing_key = await self.budget.lookup_idempotent_session(
                request_key=request_key, owner=owner, fingerprint=fingerprint
            )
            if existing_key is not None:
                return {
                    "ok": True,
                    "session": existing_key,
                    "idempotent_replay": True,
                    "fallback_used": existing_key["accelerator"] != requested_acc,
                    "requested_accelerator": requested_acc,
                    "actual_accelerator": existing_key["accelerator"],
                    "retry_count": 0,
                }

        usage = (
            await self._usage_cache.get(force=True)
            if self._usage_cache is not None
            else await self.provider.get_usage()
        )
        # Re-check barrier IMMEDIATELY after slow get_usage() (closes P0-01!)
        self._assert_emergency_barrier(start_epoch, session_name)
        balance = float(usage.balance)
        balance_observed_at = int(usage.updated_at or now_ms())

        # Atomic BEGIN IMMEDIATE idempotency + compatibility + quota + budget check + STARTING reservation
        session, is_existing = await self.budget.reserve_session_atomically(
            name=session_name,
            accelerator=requested_acc,
            high_mem=high_mem,
            owner=owner,
            balance=balance,
            balance_observed_at=balance_observed_at,
            requested_cu_cap=cu_cap,
            duration_minutes=duration_minutes,
            min_vram_gb=min_vram_gb,
            require_bf16=require_bf16,
            auto_fallback=eff_auto_fallback,
            fallback_chain=eff_fallback_chain,
            shared_worker=shared_worker,
            allow_scheduler=allow_scheduler,
            request_key=request_key,
            stop_buffer_seconds=self.settings.stop_buffer_seconds,
            max_concurrent_sessions=self.settings.max_concurrent_sessions,
            allow_higher_cost_fallback=(eff_mode == "explicit_higher_cap") if (allow_higher_cost_fallback or fallback_mode is not None) else None,
            max_rate_per_hour=max_rate_per_hour,
            is_admin=is_admin,
            principal_quota=principal_quota,
        )
        if is_existing:
            return {
                "ok": True,
                "session": session,
                "idempotent_replay": True,
                "fallback_used": session["accelerator"] != requested_acc,
                "requested_accelerator": requested_acc,
                "actual_accelerator": session["accelerator"],
                "retry_count": 0,
            }

        session_id = session["id"]
        self._inflight_start_sessions.add(session_id)

        use_fallback = eff_auto_fallback
        raw_chain = eff_fallback_chain

        # Strict Mode A (non-increasing r_{i+1} <= r_i <= r_confirmed) vs Mode B (explicit_higher_cap <= max_rate)
        owner_quota = await self.repos.user_quotas.get_profile(owner)
        allowed_accs = (
            owner_quota.normalized_accelerators()
            if owner_quota is not None and owner_quota.normalized_accelerators()
            else None
        )
        try:
            candidates = build_fallback_candidates(
                requested_accelerator=requested_acc,
                auto_fallback=use_fallback,
                fallback_chain=raw_chain,
                allow_higher_cost_fallback=(eff_mode == "explicit_higher_cap"),
                fallback_mode=eff_mode,
                max_rate_per_hour=max_rate_per_hour,
                allowed_accelerators=allowed_accs,
                min_vram_gb=min_vram_gb,
                require_bf16=require_bf16,
            ) or [requested_acc]
        except ValueError as exc:
            await self.repos.sessions.update(
                session_id,
                {
                    "status": "ERROR",
                    "allocation_phase": "VERIFIED_ABSENT",
                    "stopped_at": now_ms(),
                    "error": str(exc),
                    "stop_reason": "invalid_fallback_policy",
                },
                expected_status="STARTING",
            )
            raise ConfigError(str(exc)) from exc

        busy_tok = self._begin_busy(f"Starting {requested_acc} runtime '{session_name}'", owner)
        self.last_retry_count = 0
        retry_count = 0
        max_retries = self.settings.max_retries
        allocated: RuntimeAssignment | None = None
        allocated_provider_id: str | None = None
        had_started_allocate: bool = False
        actual_acc = requested_acc

        try:
            cand_idx = 0
            while True:
                if self._stop_all_in_progress or self._emergency_stop_epoch != start_epoch:
                    await self._mark_aborted_start_stopped(session_id, "emergency_stop_during_start")
                    raise ProviderError(
                        f"Startup for '{session_name}' aborted by Emergency Stop.",
                        code="session_stopped_during_start",
                        status_code=409,
                    )

                cand_acc = candidates[cand_idx]
                breaker = self._breaker_for(cand_acc)
                if not self.provider.is_mock and not breaker.allow_request():
                    raise CapacityError(
                        f"{cand_acc} capacity circuit breaker is OPEN after recent 503 bursts."
                    )
                # Capture pre-allocation inventory snapshot so timeout reconciliation ONLY considers
                # newly appeared runtimes (after_ids - before_ids) and NEVER adopts a pre-existing
                # untracked external runtime by mutable name! (Round 9 P0-NEW-01 / Product P0-06)
                before_ids: set[str] | None = None
                try:
                    pre_inv = await self.provider.list_runtimes()
                    before_ids = {rt.provider_id for rt in pre_inv}
                except Exception:
                    before_ids = None
                try:
                    had_started_allocate = True
                    await self.repos.sessions.update(
                        session_id,
                        {"allocation_phase": "DISPATCHED"},
                        expected_status="STARTING",
                    )
                    allocated = await self.provider.allocate(
                        name=session_name,
                        accelerator=cand_acc,
                        high_mem=high_mem,
                        request_key=request_key,
                    )
                    breaker.record_success()
                    self._capacity_breaker.record_success()
                    # HARD INVARIANT (P0-09 / Round 10 P0 NEW-01): Reject protected, pre-existing,
                    # unknown-hardware, or mismatched-accelerator identities — NEVER adopt an unrelated runtime!
                    protected = await self._protected_provider_ids(exclude_session_id=session_id)
                    if allocated.provider_id in protected or (
                        before_ids is not None and allocated.provider_id in before_ids
                    ):
                        raise ProviderError(
                            f"Provider returned protected or pre-existing runtime identity '{allocated.provider_id}' already belonging to another/external session.",
                            code="protected_identity_collision",
                            status_code=409,
                            retryable=False,
                        )
                    alloc_acc = (allocated.accelerator or "").strip().upper()
                    if not alloc_acc or alloc_acc == "UNKNOWN" or alloc_acc != cand_acc:
                        # Round 12 P0: Preserve actual returned provider_id, actual observed accelerator,
                        # and actual (or conservative max GPU) rate on the CLEANUP_PENDING row so stop/watchdog
                        # terminate the known endpoint AND accrue accurate CU!
                        obs_acc = alloc_acc if alloc_acc in GPU_BY_ID else "UNKNOWN"
                        obs_spec = GPU_BY_ID.get(obs_acc)
                        obs_rate = (
                            obs_spec.rate_per_hour
                            if obs_spec is not None
                            else max(
                                float(allocated.rate_per_hour or 0.0),
                                max(g.rate_per_hour for g in GPU_BY_ID.values()),
                            )
                        )
                        obs_vram = (
                            float(obs_spec.vram_gb * 1024)
                            if obs_spec is not None
                            else float(allocated.vram_total_mb or 0.0)
                        )
                        raise ProviderError(
                            f"Provider returned accelerator '{obs_acc}' for requested '{cand_acc}'; refusing ambiguous runtime adoption.",
                            code="allocation_identity_missing",
                            status_code=502,
                            retryable=False,
                            details={
                                "ambiguous_allocation": True,
                                "provider_id": allocated.provider_id,
                                "requested_accelerator": cand_acc,
                                "returned_accelerator": obs_acc,
                                "observed_rate_per_hour": obs_rate,
                                "observed_vram_total_mb": obs_vram,
                            },
                        )
                    allocated_provider_id = allocated.provider_id
                    actual_acc = alloc_acc
                    break

                except (AuthError, ConfigError) as exc:
                    self.last_retry_count = retry_count
                    exc.details["retry_count"] = retry_count
                    await self.repos.sessions.update(
                        session_id,
                        {
                            "status": "ERROR",
                            "allocation_phase": "VERIFIED_ABSENT",
                            "stopped_at": now_ms(),
                            "error": str(exc),
                            "stop_reason": exc.code,
                        },
                        expected_status="STARTING",
                    )
                    await self.events.publish(
                        level="error",
                        event_type="session.start_failed",
                        entity_id=session_id,
                        owner=owner,
                        message=f"Failed to start {cand_acc} ({exc.code}): {exc.message}",
                        payload={"code": exc.code, "retry_count": retry_count},
                    )
                    raise

                except ProviderTimeoutError as exc:
                    reconciled_rt, reconcile_ok, reconcile_err = (
                        await self._reconcile_ambiguous_timeout(
                            session_name,
                            exclude_session_id=session_id,
                            before_ids=before_ids,
                            expected_accelerator=cand_acc,
                        )
                    )
                    if reconciled_rt is not None:
                        allocated = reconciled_rt
                        allocated_provider_id = reconciled_rt.provider_id
                        actual_acc = reconciled_rt.accelerator.upper()
                        await self.events.publish(
                            level="warn",
                            event_type="session.timeout_reconciled",
                            entity_id=session_id,
                            owner=owner,
                            message=f"Allocation timed out, but reconciled active runtime {reconciled_rt.provider_id} without duplicate allocate",
                            payload={"provider_id": reconciled_rt.provider_id},
                        )
                        break

                    self.last_retry_count = retry_count
                    exc.details["retry_count"] = retry_count
                    # Ambiguous CLI read-timeout or failed reconcile MUST persist CLEANUP_PENDING (never ERROR!)
                    if not reconcile_ok or exc.details.get("ambiguous_allocation"):
                        await self.repos.sessions.update(
                            session_id,
                            {
                                "status": "CLEANUP_PENDING",
                                "error": f"{exc}" + (f"; reconcile failed: {reconcile_err}" if reconcile_err else ""),
                                "stop_reason": "allocate_timeout_unreconciled",
                            },
                            expected_status="STARTING",
                        )
                        await self.events.publish(
                            level="error",
                            event_type="session.cleanup_pending",
                            entity_id=session_id,
                            owner=owner,
                            message=(
                                f"Allocation timed out for '{session_name}'; marked CLEANUP_PENDING pending confirmation"
                            ),
                            payload={"reconcile_error": reconcile_err},
                        )
                        raise

                    await self.repos.sessions.update(
                        session_id,
                        {
                            "status": "ERROR",
                            "allocation_phase": "VERIFIED_ABSENT",
                            "stopped_at": now_ms(),
                            "error": str(exc),
                            "stop_reason": "allocate_timeout",
                        },
                        expected_status="STARTING",
                    )
                    await self.events.publish(
                        level="error",
                        event_type="session.start_timeout",
                        entity_id=session_id,
                        owner=owner,
                        message=f"Allocation timed out for '{session_name}'; reconciled 0 active runtimes",
                    )
                    raise

                except CapacityError as exc:
                    self._breaker_for(cand_acc).record_503()
                    self._capacity_breaker.record_503()
                    if retry_count >= max_retries:
                        self.last_retry_count = retry_count
                        exc.details["retry_count"] = retry_count
                        await self.repos.sessions.update(
                            session_id,
                            {
                                "status": "ERROR",
                                "allocation_phase": "VERIFIED_ABSENT",
                                "stopped_at": now_ms(),
                                "error": str(exc),
                                "stop_reason": "capacity_exhausted",
                            },
                            expected_status="STARTING",
                        )
                        await self.events.publish(
                            level="error",
                            event_type="session.capacity_exhausted",
                            entity_id=session_id,
                            owner=owner,
                            message=f"Capacity 503 exhausted after {retry_count} retries: {exc.message}",
                            payload={"retry_count": retry_count, "candidates": candidates},
                        )
                        raise

                    # HARD INVARIANT (P0-04 & P1-15 & BE-P1-03): Refresh authoritative balance via UsageCache BEFORE fallback repricing;
                    # if usage refresh itself fails (no runtime allocated yet!), release STARTING reservation cleanly!
                    try:
                        live_usage = (
                            await self._usage_cache.get(force=True)
                            if self._usage_cache is not None
                            else await self.provider.get_usage()
                        )
                        balance = float(live_usage.balance)
                        balance_observed_at = int(live_usage.updated_at or now_ms())
                    except Exception as refresh_exc:
                        await self.repos.sessions.update(
                            session_id,
                            {
                                "status": "ERROR",
                                "allocation_phase": "VERIFIED_ABSENT",
                                "stopped_at": now_ms(),
                                "error": f"Usage refresh failed during 503 fallback: {refresh_exc}",
                                "stop_reason": "usage_refresh_failed",
                            },
                            expected_status="STARTING",
                        )
                        raise

                    if self._stop_all_in_progress or self._emergency_stop_epoch != start_epoch:
                        await self._mark_aborted_start_stopped(
                            session_id, "emergency_stop_during_start"
                        )
                        raise ProviderError(
                            f"Startup for '{session_name}' aborted by Emergency Stop.",
                            code="session_stopped_during_start",
                            status_code=409,
                        )

                    advanced = False
                    probe_idx = cand_idx + 1
                    while probe_idx < len(candidates):
                        next_acc = candidates[probe_idx]
                        try:
                            await self.budget.atomic_reprice_session(
                                session_id=session_id,
                                new_accelerator=next_acc,
                                balance=balance,
                                balance_observed_at=balance_observed_at,
                                requested_cu_cap=cu_cap,
                                duration_minutes=duration_minutes,
                                min_vram_gb=min_vram_gb,
                                require_bf16=require_bf16,
                                stop_buffer_seconds=self.settings.stop_buffer_seconds,
                                max_concurrent_sessions=self.settings.max_concurrent_sessions,
                                is_admin=is_admin,
                                principal_quota=principal_quota,
                            )
                            retry_count += 1
                            self.last_retry_count = retry_count
                            await self.events.publish(
                                level="warn",
                                event_type="session.fallback",
                                entity_id=session_id,
                                owner=owner,
                                message=f"{cand_acc} capacity 503 — falling back to {next_acc} (attempt {retry_count}/{max_retries})",
                                payload={"from": cand_acc, "to": next_acc, "retry_count": retry_count},
                            )
                            cand_idx = probe_idx
                            advanced = True
                            break
                        except BudgetExceededError:
                            probe_idx += 1

                    if not advanced:
                        if use_fallback and len(candidates) > 1 and cand_idx + 1 < len(candidates):
                            self.last_retry_count = retry_count
                            exc.details["retry_count"] = retry_count
                            await self.repos.sessions.update(
                                session_id,
                                {
                                    "status": "ERROR",
                                    "allocation_phase": "VERIFIED_ABSENT",
                                    "stopped_at": now_ms(),
                                    "error": f"{exc.message} (no affordable fallback candidate within budget)",
                                    "stop_reason": "capacity_exhausted",
                                },
                                expected_status="STARTING",
                            )
                            raise

                        # Also ensure current candidate is still affordable under refreshed balance!
                        try:
                            await self.budget.atomic_reprice_session(
                                session_id=session_id,
                                new_accelerator=cand_acc,
                                balance=balance,
                                balance_observed_at=balance_observed_at,
                                requested_cu_cap=cu_cap,
                                duration_minutes=duration_minutes,
                                min_vram_gb=min_vram_gb,
                                require_bf16=require_bf16,
                                stop_buffer_seconds=self.settings.stop_buffer_seconds,
                                max_concurrent_sessions=self.settings.max_concurrent_sessions,
                                is_admin=is_admin,
                                principal_quota=principal_quota,
                            )
                        except BudgetExceededError:
                            await self.repos.sessions.update(
                                session_id,
                                {
                                    "status": "ERROR",
                                    "allocation_phase": "VERIFIED_ABSENT",
                                    "stopped_at": now_ms(),
                                    "error": f"{exc.message} (balance dropped below required threshold)",
                                    "stop_reason": "budget_exceeded",
                                },
                                expected_status="STARTING",
                            )
                            raise

                        retry_count += 1
                        self.last_retry_count = retry_count
                        await self.events.publish(
                            level="warn",
                            event_type="session.retry",
                            entity_id=session_id,
                            owner=owner,
                            message=f"{cand_acc} capacity 503 — retrying ({retry_count}/{max_retries})",
                            payload={"accelerator": cand_acc, "retry_count": retry_count},
                        )
                    cap_delay = (
                        0.01
                        if self.provider.is_mock
                        else compute_equal_jitter_backoff(retry_count)
                    )
                    await asyncio.sleep(cap_delay)

                except RateLimitError as exc:
                    if retry_count >= max_retries:
                        self.last_retry_count = retry_count
                        exc.details["retry_count"] = retry_count
                        await self.repos.sessions.update(
                            session_id,
                            {
                                "status": "ERROR",
                                "allocation_phase": "VERIFIED_ABSENT",
                                "stopped_at": now_ms(),
                                "error": str(exc),
                                "stop_reason": "rate_limited",
                            },
                            expected_status="STARTING",
                        )
                        await self.events.publish(
                            level="error",
                            event_type="session.rate_limited",
                            entity_id=session_id,
                            owner=owner,
                            message=f"Rate limit 429 persisted after {retry_count} retries",
                            payload={"retry_count": retry_count},
                        )
                        raise

                    retry_count += 1
                    self.last_retry_count = retry_count
                    delay = (
                        0.01
                        if self.provider.is_mock
                        else compute_equal_jitter_backoff(
                            retry_count, retry_after_s=exc.retry_after_s
                        )
                    )
                    await self.events.publish(
                        level="warn",
                        event_type="session.rate_limit_retry",
                        entity_id=session_id,
                        owner=owner,
                        message=f"Rate limit 429 — retrying {cand_acc} ({retry_count}/{max_retries})",
                        payload={"retry_count": retry_count, "delay_s": delay},
                    )
                    await asyncio.sleep(delay)

                except ProviderError as exc:
                    self.last_retry_count = retry_count
                    # HARD INVARIANT (P0-03): Ambiguous successful allocation MUST stay CLEANUP_PENDING!
                    if exc.details.get("ambiguous_allocation") or exc.code == "allocation_identity_missing":
                        pending_fields: dict[str, Any] = {
                            "status": "CLEANUP_PENDING",
                            "error": str(exc),
                            "stop_reason": exc.code,
                        }
                        if exc.details.get("provider_id"):
                            pending_fields["provider_id"] = str(exc.details["provider_id"])
                        if exc.details.get("returned_accelerator"):
                            pending_fields["accelerator"] = str(exc.details["returned_accelerator"])
                        if exc.details.get("observed_rate_per_hour") is not None:
                            pending_fields["rate_per_hour"] = float(
                                exc.details["observed_rate_per_hour"]
                            )
                        if exc.details.get("observed_vram_total_mb") is not None:
                            pending_fields["vram_total_mb"] = float(
                                exc.details["observed_vram_total_mb"]
                            )
                        await self.repos.sessions.update(
                            session_id,
                            pending_fields,
                            expected_status="STARTING",
                        )
                        await self.events.publish(
                            level="error",
                            event_type="session.cleanup_pending",
                            entity_id=session_id,
                            owner=owner,
                            message=f"Ambiguous allocation for '{session_name}' ({exc.code}); retained as CLEANUP_PENDING",
                            payload={"code": exc.code},
                        )
                    else:
                        await self.repos.sessions.update(
                            session_id,
                            {
                                "status": "ERROR",
                                "allocation_phase": "VERIFIED_ABSENT",
                                "stopped_at": now_ms(),
                                "error": str(exc),
                                "stop_reason": exc.code,
                            },
                            expected_status="STARTING",
                        )
                    raise

                except Exception as exc:
                    self.last_retry_count = retry_count
                    await self.repos.sessions.update(
                        session_id,
                        {
                            "status": "ERROR",
                            "allocation_phase": "VERIFIED_ABSENT",
                            "stopped_at": now_ms(),
                            "error": str(exc),
                            "stop_reason": "provider_error",
                        },
                        expected_status="STARTING",
                    )
                    raise

            assert allocated is not None
            spec = GPU_BY_ID.get(actual_acc)
            rate = spec.rate_per_hour if spec else allocated.rate_per_hour
            vram_mb = float(spec.vram_gb * 1024) if spec else allocated.vram_total_mb
            ts = now_ms()

            async with self._session_lock_registry.lock(session_id):
                if self._stop_all_in_progress or self._emergency_stop_epoch != start_epoch:
                    terminated_ok = await self._terminate_late_allocation(
                        session_id,
                        allocated.provider_id,
                        session_name,
                        "emergency_stop_during_start",
                        owner=owner,
                    )
                    msg = (
                        f"Emergency Stop occurred while '{session_name}' was starting; late runtime terminated and verified absent."
                        if terminated_ok
                        else f"Emergency Stop occurred while '{session_name}' was starting; late runtime cleanup is pending verification (CLEANUP_PENDING)."
                    )
                    raise ProviderError(
                        msg,
                        code="session_stopped_during_start",
                        status_code=409,
                        details={"cleanup_pending": not terminated_ok, "provider_id": allocated.provider_id},
                    )

                # BE-P1-04 / P1-REM-02: Re-verify non-admin quota & access_epoch right before committing STARTING -> RUNNING!
                if not is_admin:
                    fresh_quota = await self.repos.user_quotas.get(owner)
                    expected_epoch = int(session.get("access_epoch") or 1)
                    quota_revoked = False
                    if fresh_quota is None:
                        quota_revoked = (principal_quota is None) or (
                            session.get("quota_revision") is not None
                        )
                    else:
                        q_enabled = bool(fresh_quota.get("compute_enabled"))
                        q_epoch = int(fresh_quota.get("access_epoch") or 1)
                        q_exp = fresh_quota.get("expires_at_ms")
                        if (
                            not q_enabled
                            or q_epoch != expected_epoch
                            or (q_exp is not None and ts >= int(q_exp))
                        ):
                            quota_revoked = True
                    if quota_revoked:
                        terminated_ok = await self._terminate_late_allocation(
                            session_id,
                            allocated.provider_id,
                            session_name,
                            "compute_revoked_during_start",
                            owner=owner,
                        )
                        msg = (
                            f"Compute access for '{owner}' was revoked while '{session_name}' was starting; "
                            "late runtime terminated and verified absent."
                            if terminated_ok
                            else f"Compute access for '{owner}' was revoked while '{session_name}' was starting; "
                            "late runtime cleanup is pending verification (CLEANUP_PENDING)."
                        )
                        raise AuthForbiddenError(msg, code="compute_revoked_during_start")

                updated = await self.repos.sessions.update(
                    session_id,
                    {
                        "provider_id": allocated.provider_id,
                        "accelerator": actual_acc,
                        "status": "RUNNING",
                        "allocation_phase": "IDENTIFIED",
                        "started_at": ts,
                        "last_activity_at": ts,
                        "last_accounted_at": ts,
                        "rate_per_hour": rate,
                        "vram_total_mb": vram_mb,
                        "error": None,
                    },
                    expected_status="STARTING",
                )
                if updated is None:
                    terminated_ok = await self._terminate_late_allocation(
                        session_id,
                        allocated.provider_id,
                        session_name,
                        "stopped_during_start",
                        owner=owner,
                    )
                    msg = (
                        f"Session '{session_name}' was stopped while starting; late runtime terminated and verified absent."
                        if terminated_ok
                        else f"Session '{session_name}' was stopped while starting; late runtime cleanup is pending verification (CLEANUP_PENDING)."
                    )
                    raise ProviderError(
                        msg,
                        code="session_stopped_during_start",
                        status_code=409,
                        details={"cleanup_pending": not terminated_ok, "provider_id": allocated.provider_id},
                    )

            await self.tunnels.start(
                session_name=session_name,
                provider_id=allocated.provider_id,
                session_id=session_id,
                owner=owner,
            )
            await self.telemetry.probe_session(session_id)
            updated = await self.repos.sessions.get(session_id) or updated

            fallback_used = actual_acc != requested_acc
            await self.events.publish(
                level="success",
                event_type="session.started",
                entity_id=session_id,
                owner=owner,
                message=(
                    f"Runtime '{session_name}' running on {actual_acc} ({rate:.2f} CU/hr)"
                    + (f" [fallback from {requested_acc}]" if fallback_used else "")
                ),
                payload={
                    "session_id": session_id,
                    "provider_id": allocated.provider_id,
                    "requested_accelerator": requested_acc,
                    "actual_accelerator": actual_acc,
                    "fallback_used": fallback_used,
                    "retry_count": retry_count,
                },
            )
            return {
                "ok": True,
                "session": updated,
                "idempotent_replay": False,
                "fallback_used": fallback_used,
                "requested_accelerator": requested_acc,
                "actual_accelerator": actual_acc,
                "retry_count": retry_count,
            }

        except asyncio.CancelledError:
            # HARD INVARIANT (P0-02): Shield cleanup to completion even under repeated cancellation,
            # preserve allocated_provider_id, and retain CLEANUP_PENDING on uncertain assignment!
            cleanup_task = asyncio.create_task(
                self._cleanup_cancelled_startup(
                    session_id,
                    session_name,
                    known_provider_id=allocated_provider_id,
                    had_started_allocate=had_started_allocate,
                    owner=owner,
                )
            )
            while not cleanup_task.done():
                try:
                    await asyncio.shield(cleanup_task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            raise
        finally:
            self._inflight_start_sessions.discard(session_id)
            self._end_busy(busy_tok)

    async def _mark_aborted_start_stopped(self, session_id: str, reason: str) -> None:
        ts = now_ms()
        await self.repos.sessions.update(
            session_id,
            {
                "status": "STOPPED",
                "allocation_phase": "VERIFIED_ABSENT",
                "stopped_at": ts,
                "release_verified_at_ms": ts,
                "stop_reason": reason,
            },
            expected_status=("STARTING", "STOPPING"),
        )

    async def _terminate_late_allocation(
        self,
        session_id: str,
        provider_id: str,
        session_name: str,
        reason: str,
        *,
        owner: str = "local",
    ) -> bool:
        """Terminate a runtime whose allocate() returned AFTER stop/stop_all already triggered, requiring verified absence.

        Returns True iff termination AND absence verification succeeded (status=STOPPED);
        returns False when retained as CLEANUP_PENDING.
        """
        await self.repos.sessions.update(
            session_id,
            {
                "provider_id": provider_id,
                "status": "CLEANUP_PENDING",
                "stop_reason": reason,
            },
        )
        try:
            try:
                await self.provider.terminate(provider_id, name=session_name)
            except NotFoundError:
                pass
            # HARD INVARIANT (Round 8 P0-02 / Product P0-05): ALWAYS verify absence via list_runtimes()
            # after BOTH normal terminate() AND NotFoundError — NEVER accept unverified no-op!
            try:
                remaining = await self.provider.list_runtimes()
            except Exception as verify_exc:
                raise TerminationError(
                    f"Unable to verify late allocation '{provider_id}' absence after terminate: {verify_exc}"
                ) from verify_exc
            if any(rt.provider_id == provider_id for rt in remaining):
                raise TerminationError(
                    f"Provider still reports late allocation '{provider_id}' active after terminate."
                )
        except Exception as exc:
            await self.repos.sessions.update(
                session_id,
                {
                    "provider_id": provider_id,
                    "status": "CLEANUP_PENDING",
                    "stop_reason": reason,
                    "error": f"Late allocation termination unverified/failed: {exc}",
                },
            )
            await self.events.publish(
                level="error",
                event_type="session.cleanup_pending",
                entity_id=session_id,
                owner=owner,
                message=f"Failed to confirm termination of late allocation {provider_id} for '{session_name}': {exc}",
            )
            return False

        async with self.repos.db.transaction(immediate=True) as conn:
            latest = await self.repos.sessions.get(session_id, conn=conn)
            eff_ts = now_ms()
            final_cu = float((latest or {}).get("cu_used_exact") or (latest or {}).get("cu_used") or 0.0)
            if latest is not None:
                final_cu, _d, eff_ts = await self._accrue_session_until(
                    latest, end_ts=eff_ts, source="session_stop", conn=conn
                )
            await self.repos.sessions.update(
                session_id,
                {
                    "provider_id": provider_id,
                    "status": "STOPPED",
                    "allocation_phase": "VERIFIED_ABSENT",
                    "stopped_at": eff_ts,
                    "stop_decided_at_ms": (latest or {}).get("stop_decided_at_ms") or eff_ts,
                    "stop_requested_at_ms": (latest or {}).get("stop_requested_at_ms") or eff_ts,
                    "release_verified_at_ms": eff_ts,
                    "last_accounted_at": eff_ts,
                    "cu_used": final_cu,
                    "drain_owned": False,
                    "stop_reason": reason,
                    "error": None,
                },
                conn=conn,
            )
        await self.events.publish(
            level="warn",
            event_type="session.late_allocation_terminated",
            entity_id=session_id,
            owner=owner,
            message=f"Terminated and verified absence of late allocation {provider_id} for '{session_name}' ({reason})",
        )
        return True

    async def _protected_provider_ids(self, *, exclude_session_id: str | None = None) -> set[str]:
        """Return all provider_ids already tracked by OTHER active sessions (incl. external_unmanaged)."""
        active = await self.repos.sessions.list_active(
            provider_scope=self.provider_scope, include_external=True
        )
        return {
            str(r["provider_id"])
            for r in active
            if r.get("provider_id") and r["id"] != exclude_session_id
        }

    async def _reconcile_ambiguous_timeout(
        self,
        session_name: str,
        *,
        exclude_session_id: str | None = None,
        before_ids: set[str] | None = None,
        expected_accelerator: str | None = None,
    ) -> tuple[RuntimeAssignment | None, bool, str | None]:
        """Reconcile provider runtimes after timeout using pre-allocation diff + accelerator match.

        HARD INVARIANT (Round 9 P0-NEW-01 / Product P0-06):
        - NEVER adopt a pre-existing untracked external runtime by mutable name!
        - Require a valid pre-allocation `before_ids` snapshot AND match ONLY a single uniquely
          newly-appeared runtime (`provider_id not in before_ids` and `not in protected`) whose
          name AND accelerator match the timed-out request.
        """
        if before_ids is None:
            return (
                None,
                False,
                "Pre-allocation inventory snapshot unavailable; refusing ambiguous mutable-name adoption",
            )
        try:
            runtimes = await self.provider.list_runtimes()
        except Exception as exc:
            return None, False, str(exc)
        protected = await self._protected_provider_ids(exclude_session_id=exclude_session_id)
        exp_acc = expected_accelerator.strip().upper() if expected_accelerator else None
        matches: list[RuntimeAssignment] = []
        for rt in runtimes:
            if rt.provider_id in protected or rt.provider_id in before_ids:
                continue
            if rt.name != session_name:
                continue
            rt_acc = (rt.accelerator or "").strip().upper()
            if not rt_acc or rt_acc == "UNKNOWN":
                continue
            if exp_acc is not None and rt_acc != exp_acc:
                continue
            matches.append(rt)
        if len(matches) == 1:
            return matches[0], True, None
        if len(matches) > 1:
            return (
                None,
                False,
                f"Ambiguous timeout reconciliation: {len(matches)} new runtimes matched '{session_name}'",
            )
        return None, True, None

    async def _cleanup_cancelled_startup(
        self,
        session_id: str,
        session_name: str,
        *,
        known_provider_id: str | None = None,
        had_started_allocate: bool = False,
        owner: str = "local",
    ) -> None:
        """Persist CLEANUP_PENDING first; protect external runtimes; verify absence; retain pending if uncertain."""
        existing_row = None
        with contextlib.suppress(Exception):
            existing_row = await self.repos.sessions.get(session_id)
        effective_pid = known_provider_id or (
            str(existing_row["provider_id"])
            if existing_row and existing_row.get("provider_id")
            else None
        )

        # 1. Persist CLEANUP_PENDING immediately (preserving known provider_id!)
        init_fields: dict[str, Any] = {
            "status": "CLEANUP_PENDING",
            "stop_reason": "cancelled_during_startup",
        }
        if effective_pid:
            init_fields["provider_id"] = effective_pid
        with contextlib.suppress(Exception):
            await self.repos.sessions.update(session_id, init_fields)

        cleanup_errors: list[str] = []
        protected_pids: set[str] = set()
        with contextlib.suppress(Exception):
            protected_pids = await self._protected_provider_ids(exclude_session_id=session_id)

        # 2. If provider_id is ALREADY known AND NOT protected/external, terminate it DIRECTLY!
        if effective_pid and effective_pid in protected_pids:
            # HARD INVARIANT (P0-09): NEVER terminate a protected or quarantined external runtime!
            cleanup_errors.append(
                f"Refused to terminate protected/external identity '{effective_pid}'"
            )
            effective_pid = None
        elif effective_pid:
            try:
                await self.provider.terminate(effective_pid, name=session_name)
            except NotFoundError:
                pass
            except Exception as exc:
                cleanup_errors.append(f"terminate({effective_pid}) failed: {exc}")

        # 3. Inspect live inventory — NEVER terminate any protected/external runtime OR unverified
        # name-only runtime when effective_pid was never delivered (Product P0-06!), and verify
        # known effective_pid is ACTUALLY ABSENT after termination (P0-02!)
        list_ok = True
        try:
            runtimes = await self.provider.list_runtimes()
        except Exception as exc:
            list_ok = False
            cleanup_errors.append(f"list_runtimes failed: {exc}")
            runtimes = []

        if effective_pid:
            for rt in runtimes:
                if rt.provider_id in protected_pids:
                    continue
                if rt.provider_id == effective_pid:
                    # Surviving after first terminate! Retry once, then re-verify!
                    try:
                        await self.provider.terminate(rt.provider_id, name=rt.name)
                    except NotFoundError:
                        pass
                    except Exception as exc:
                        cleanup_errors.append(f"terminate({rt.provider_id}) failed: {exc}")

        # Post-termination verification for known provider_id: surviving no-op terminate OR failed
        # verification MUST stay CLEANUP_PENDING (never fabricate STOPPED!)
        if effective_pid and list_ok and not cleanup_errors:
            try:
                post_check = await self.provider.list_runtimes()
                if any(rt.provider_id == effective_pid for rt in post_check):
                    cleanup_errors.append(
                        f"Runtime {effective_pid} still present in provider inventory after termination"
                    )
            except Exception as exc:
                cleanup_errors.append(f"post-terminate verify failed: {exc}")

        with contextlib.suppress(Exception):
            await self.tunnels.stop(session_name=session_name, session_id=session_id, owner=owner)

        # HARD INVARIANT (P0-02 & Product P0-06): If cancelled AFTER allocate() started but BEFORE
        # provider delivered an endpoint ID, NEVER destroy an unverified name-matched external runtime
        # AND NEVER fabricate STOPPED — retain CLEANUP_PENDING!
        uncertain_unidentified = had_started_allocate and effective_pid is None
        if uncertain_unidentified:
            cleanup_errors.append(
                "Cancelled during in-flight allocation before endpoint confirmation; retaining CLEANUP_PENDING"
            )

        if cleanup_errors:
            err_text = "; ".join(cleanup_errors)
            pending_fields: dict[str, Any] = {
                "status": "CLEANUP_PENDING",
                "stop_reason": "cancelled_during_startup",
                "error": err_text,
            }
            if effective_pid:
                pending_fields["provider_id"] = effective_pid
            with contextlib.suppress(Exception):
                await self.repos.sessions.update(session_id, pending_fields)
                await self.events.publish(
                    level="error",
                    event_type="session.cleanup_pending",
                    entity_id=session_id,
                    owner=owner,
                    message=f"Cancelled startup for '{session_name}' kept CLEANUP_PENDING: {err_text}",
                )
            return

        with contextlib.suppress(Exception):
            async with self.repos.db.transaction(immediate=True) as conn:
                latest_cancel = await self.repos.sessions.get(session_id, conn=conn)
                eff_ts = now_ms()
                final_cu = float(
                    (latest_cancel or {}).get("cu_used_exact")
                    or (latest_cancel or {}).get("cu_used")
                    or 0.0
                )
                if latest_cancel is not None:
                    final_cu, _d, eff_ts = await self._accrue_session_until(
                        latest_cancel, end_ts=eff_ts, source="session_stop", conn=conn
                    )
                stopped_fields: dict[str, Any] = {
                    "status": "STOPPED",
                    "allocation_phase": "VERIFIED_ABSENT",
                    "stopped_at": eff_ts,
                    "stop_decided_at_ms": (latest_cancel or {}).get("stop_decided_at_ms") or eff_ts,
                    "stop_requested_at_ms": (latest_cancel or {}).get("stop_requested_at_ms") or eff_ts,
                    "release_verified_at_ms": eff_ts,
                    "last_accounted_at": eff_ts,
                    "cu_used": final_cu,
                    "stop_reason": "cancelled_during_startup",
                    "error": None,
                }
                if effective_pid:
                    stopped_fields["provider_id"] = effective_pid
                await self.repos.sessions.update(session_id, stopped_fields, conn=conn)
            await self.events.publish(
                level="warn",
                event_type="session.startup_cancelled",
                entity_id=session_id,
                owner=owner,
                message=f"Cancelled startup for '{session_name}' and confirmed remote cleanup",
            )

    def _check_expected_generation(
        self,
        session: dict[str, Any],
        expected_generation: int | None,
    ) -> None:
        if expected_generation is None:
            return
        raw_gen = (
            session.get("generation")
            if session.get("generation") is not None
            else (session.get("probe_generation") or 0)
        )
        current_gen = int(raw_gen)
        if int(expected_generation) != current_gen:
            raise ProviderError(
                f"Session generation mismatch (expected {expected_generation}, actual {current_gen}).",
                code="revision_conflict",
                status_code=409,
                retryable=False,
                details={
                    "session_id": session.get("id"),
                    "expected_generation": int(expected_generation),
                    "actual_generation": current_gen,
                },
            )

    async def stop_session(
        self,
        *,
        session_id: str | None = None,
        session_name: str | None = None,
        expected_owner: str | None = None,
        expected_generation: int | None = None,
        reason: str = "user_requested",
        now: int | None = None,
    ) -> dict[str, Any]:
        """Idempotently stop a GPU session; verifies absence and keeps CLEANUP_PENDING on failure."""
        sess: dict[str, Any] | None = None
        if session_id:
            sess = await self.repos.sessions.get(session_id)
        elif session_name:
            sess = await self.repos.sessions.get_active_by_name(
                session_name, provider_scope=self.provider_scope, include_external=True
            )
        else:
            active = await self.repos.sessions.list_active(
                provider_scope=self.provider_scope,
                owner=expected_owner,
                include_external=(expected_owner is None),
            )
            sess = active[0] if active else None

        if sess is None:
            raise NotFoundError("No matching session found to stop.")

        async with self._session_lock_registry.lock(sess["id"]):
            fresh = await self.repos.sessions.get(sess["id"])
            if fresh is None:
                raise NotFoundError("Session no longer exists.")
            if expected_owner is not None and fresh.get("owner") != expected_owner:
                raise ProviderError(
                    "You do not have permission to stop this GPU session.",
                    code="forbidden",
                    status_code=403,
                )
            self._check_expected_generation(fresh, expected_generation)
            return await self._stop_locked(fresh, reason=reason, now=now)

    async def _stop_locked(
        self,
        session: dict[str, Any],
        *,
        reason: str,
        already_claimed_stopping: bool = False,
        now: int | None = None,
    ) -> dict[str, Any]:
        """Internal stop routine — caller MUST hold `self.get_lock(session['id'])`."""
        session_id = session["id"]
        session_owner = str(session.get("owner") or "local")
        if session["status"] == "STOPPED":
            return {
                "ok": True,
                "already_stopped": True,
                "cleanup_pending": False,
                "session": session,
            }

        prev_status = session["status"]
        provider_id = session.get("provider_id")
        stop_busy_tok = self._begin_busy(f"Stopping runtime '{session['name']}'", session_owner)
        try:
            await self.tunnels.stop(
                session_name=session["name"], session_id=session_id, owner=session_owner
            )
            if self._terminal_manager is not None:
                with contextlib.suppress(Exception):
                    await self._terminal_manager.close_for_session(session_id)
            self.recipes.reset_gpu_recipes(session_id=session_id)

            # HARD INVARIANT (Round 9 P0-01 / P0-06 & P0-09):
            # When provider_id is missing (unidentified pre-ID STARTING/STOPPING/CLEANUP_PENDING):
            # 1) NEVER flip status to STOPPED based on a temporarily empty inventory.
            # 2) NEVER flip CLEANUP_PENDING -> STOPPING before identity exists.
            # 3) NEVER guess & terminate an unverified runtime by mutable `name`!
            # Always accrue elapsed CU from created_at, cancel session jobs, and retain CLEANUP_PENDING!
            if not provider_id:
                ts = now if now is not None else now_ms()
                async with self.repos.db.transaction(immediate=True) as conn:
                    latest = await self.repos.sessions.get(session_id, conn=conn) or session
                    final_cu, _d, eff_ts = await self._accrue_session_until(
                        latest, end_ts=ts, source="accrual", conn=conn
                    )
                    pending = await self.repos.sessions.update(
                        session_id,
                        {
                            "status": "CLEANUP_PENDING",
                            "last_accounted_at": eff_ts,
                            "cu_used": final_cu,
                            "stop_reason": session.get("stop_reason") or reason,
                            "error": session.get("error")
                            or "Unidentified allocation retained as CLEANUP_PENDING (never resolved by mutable name or empty inventory)",
                        },
                        conn=conn,
                    )
                    await self.repos.batch_jobs.mark_session_jobs_cancelling(
                        session_id, reason=reason, provider_scope=self.provider_scope, conn=conn
                    )
                if self._outbox_dispatcher is not None:
                    with contextlib.suppress(Exception):
                        await self._outbox_dispatcher.enqueue_notification(
                            NotificationEvent(
                                event_type="cleanup_pending_alert",
                                principal_id=session_owner,
                                dedupe_key=f"cleanup_pending:{session_id}",
                                occurred_at_ms=ts,
                                payload={
                                    "session_id": session_id,
                                    "session_name": session.get("name"),
                                    "reason": reason,
                                },
                            )
                        )
                return {
                    "ok": False,
                    "already_stopped": False,
                    "cleanup_pending": True,
                    "error": (pending or {}).get("error")
                    or "Unidentified allocation retained as CLEANUP_PENDING until positively reconciled",
                    "session": pending,
                }

            if not already_claimed_stopping and provider_id:
                stop_decided_ts = now if now is not None else now_ms()
                async with self.repos.db.transaction(immediate=True) as conn:
                    await self.repos.sessions.update(
                        session_id,
                        {
                            "status": "STOPPING",
                            "stop_reason": reason,
                            "stop_decided_at_ms": session.get("stop_decided_at_ms") or stop_decided_ts,
                        },
                        conn=conn,
                    )
                    # C4: Mark any RUNNING job on this stopping session CANCELLING in the same txn!
                    await self.repos.batch_jobs.mark_session_jobs_cancelling(
                        session_id, reason=reason, provider_scope=self.provider_scope, conn=conn
                    )

            stop_req_ts = now if now is not None else now_ms()
            if provider_id:
                await self.repos.sessions.update(
                    session_id,
                    {"stop_requested_at_ms": stop_req_ts},
                )
                try:
                    try:
                        await self.provider.terminate(provider_id, name=session["name"])
                    except NotFoundError:
                        pass
                    # HARD INVARIANT (Round 8 P0-02 & Product P0-05): Require confirmed absence via
                    # list_runtimes() after BOTH normal terminate() AND NotFoundError!
                    try:
                        remaining = await self.provider.list_runtimes()
                    except Exception as verify_exc:
                        raise TerminationError(
                            f"Unable to verify runtime '{provider_id}' absence after terminate: {verify_exc}"
                        ) from verify_exc
                    if any(rt.provider_id == provider_id for rt in remaining):
                        raise TerminationError(
                            f"Provider still reports runtime '{provider_id}' active after terminate."
                        )
                except (TerminationError, ProviderError, Exception) as exc:
                    pending = await self.repos.sessions.update(
                        session_id,
                        {
                            "status": "CLEANUP_PENDING",
                            "stop_reason": reason,
                            "error": str(exc),
                        },
                    )
                    await self.events.publish(
                        level="error",
                        event_type="session.cleanup_pending",
                        entity_id=session_id,
                        owner=session_owner,
                        message=f"Termination failed for '{session['name']}'; marked CLEANUP_PENDING: {exc}",
                        payload={"session_id": session_id, "error": redact_sensitive(str(exc))[:240]},
                    )
                    if self._outbox_dispatcher is not None:
                        with contextlib.suppress(Exception):
                            await self._outbox_dispatcher.enqueue_notification(
                                NotificationEvent(
                                    event_type="cleanup_pending_alert",
                                    principal_id=session_owner,
                                    dedupe_key=f"cleanup_pending:{session_id}",
                                    occurred_at_ms=now if now is not None else now_ms(),
                                    payload={
                                        "session_id": session_id,
                                        "session_name": session.get("name"),
                                        "reason": reason,
                                        "error": redact_sensitive(str(exc))[:240],
                                    },
                                )
                            )
                    return {
                        "ok": False,
                        "already_stopped": False,
                        "cleanup_pending": True,
                        "billing_may_continue": True,
                        "all_confirmed_stopped": False,
                        "error": str(exc),
                        "session": pending,
                    }

            release_verified_ts = now if now is not None else now_ms()
            stopped, final_cu = await self.finalize_verified_stop(
                session_id,
                reason=reason,
                release_verified_at_ms=release_verified_ts,
                stop_decided_at_ms=session.get("stop_decided_at_ms") or stop_req_ts,
                stop_requested_at_ms=stop_req_ts,
            )

            self.telemetry.clear_session(session_id)
            self.watchdog.clear_session(session_id)
            if self._usage_cache is not None:
                self._usage_cache.invalidate()

            await self.events.publish(
                level="success",
                event_type="session.stopped",
                entity_id=session_id,
                owner=session_owner,
                message=f"Runtime '{session['name']}' stopped cleanly ({reason}); total {final_cu:.2f} CU",
                payload={"session_id": session_id, "reason": reason, "cu_used": round(final_cu, 4)},
            )
            return {
                "ok": True,
                "already_stopped": False,
                "cleanup_pending": False,
                "billing_may_continue": False,
                "all_confirmed_stopped": True,
                "session": stopped,
            }
        finally:
            self._end_busy(stop_busy_tok)

    async def finalize_verified_stop(
        self,
        session_id: str,
        *,
        reason: str,
        release_verified_at_ms: int,
        stop_decided_at_ms: int | None = None,
        stop_requested_at_ms: int | None = None,
    ) -> tuple[dict[str, Any] | None, float]:
        """C1 unified verified-stop finalizer inside BEGIN IMMEDIATE with split stop clocks, honest accrual & op reconciliation."""
        result: tuple[dict[str, Any] | None, float]
        async with self.repos.db.transaction(immediate=True) as conn:
            latest = await self.repos.sessions.get(session_id, conn=conn)
            if latest is None:
                return None, 0.0
            if latest["status"] == "STOPPED":
                await self.repos.operations.reconcile_session_verified_stopped(
                    session_id,
                    provider_scope=self.provider_scope,
                    updated_at_ms=release_verified_at_ms,
                    conn=conn,
                )
                result = (
                    latest,
                    float(latest.get("cu_used_exact") or latest.get("cu_used") or 0.0),
                )
            else:
                final_cu, _delta, effective_ts = await self._accrue_session_until(
                    latest, end_ts=release_verified_at_ms, source="session_stop", conn=conn
                )
                stopped = await self.repos.sessions.update(
                    session_id,
                    {
                        "status": "STOPPED",
                        "allocation_phase": "VERIFIED_ABSENT",
                        "stopped_at": effective_ts,
                        "stop_decided_at_ms": latest.get("stop_decided_at_ms") or stop_decided_at_ms or effective_ts,
                        "stop_requested_at_ms": latest.get("stop_requested_at_ms") or stop_requested_at_ms or effective_ts,
                        "release_verified_at_ms": effective_ts,
                        "last_accounted_at": effective_ts,
                        "cu_used": final_cu,
                        "gpu_util": None,
                        "vram_used_mb": None,
                        "temp_c": None,
                        "power_w": None,
                        "last_probe_at": None,
                        "idle_since": None,
                        "drain_owned": False,
                        "stop_reason": reason,
                        "error": None,
                    },
                    conn=conn,
                )
                await self.repos.operations.reconcile_session_verified_stopped(
                    session_id,
                    provider_scope=self.provider_scope,
                    updated_at_ms=effective_ts,
                    conn=conn,
                )
                result = (stopped, final_cu)
        if self._terminal_manager is not None:
            with contextlib.suppress(Exception):
                await self._terminal_manager.close_for_session(session_id)
        return result

    async def reconcile_unidentified_absent(
        self,
        session_id: str,
        *,
        expected_owner: str | None = None,
        confirmed: bool = False,
    ) -> dict[str, Any]:
        """Manually reconcile an unidentified CLEANUP_PENDING session after live inventory proves absence."""
        if not confirmed:
            raise ConfigError(
                "Manual reconciliation requires explicit confirmation (confirmed=true).",
                status_code=400,
            )

        existing = await self.repos.sessions.get(session_id)
        if existing is None or existing.get("provider_scope") != self.provider_scope:
            raise NotFoundError(f"Session '{session_id}' not found.")
        if expected_owner is not None and existing.get("owner") != expected_owner:
            raise ProviderError(
                "You do not have permission to reconcile this GPU session.",
                code="forbidden",
                status_code=403,
            )
        if existing.get("status") != "CLEANUP_PENDING" or existing.get("provider_id"):
            raise ProviderError(
                "Only unidentified CLEANUP_PENDING sessions without a provider_id can be reconciled absent.",
                code="invalid_state",
                status_code=409,
            )

        async with self._session_lock_registry.lock(session_id):
            fresh = await self.repos.sessions.get(session_id)
            if fresh is None or fresh.get("provider_scope") != self.provider_scope:
                raise NotFoundError(f"Session '{session_id}' not found.")
            if expected_owner is not None and fresh.get("owner") != expected_owner:
                raise ProviderError(
                    "You do not have permission to reconcile this GPU session.",
                    code="forbidden",
                    status_code=403,
                )
            if fresh.get("status") != "CLEANUP_PENDING" or fresh.get("provider_id"):
                raise ProviderError(
                    "Only unidentified CLEANUP_PENDING sessions without a provider_id can be reconciled absent.",
                    code="invalid_state",
                    status_code=409,
                )

            live_runtimes = await self.provider.list_runtimes()
            active_rows = await self.repos.sessions.list_active(
                provider_scope=self.provider_scope,
                include_external=True,
            )
            tracked_pids = {
                str(r["provider_id"])
                for r in active_rows
                if r.get("id") != session_id and r.get("provider_id")
            }
            target_name = str(fresh.get("name") or "")
            for rt in live_runtimes:
                if rt.provider_id not in tracked_pids or (target_name and rt.name == target_name):
                    raise ProviderError(
                        "Active untracked or matching runtime still present in provider inventory",
                        code="untracked_runtime_present",
                        status_code=409,
                        details={"provider_id": rt.provider_id, "name": rt.name},
                    )

            ts = now_ms()
            async with self.repos.db.transaction(immediate=True) as conn:
                current = await self.repos.sessions.get(session_id, conn=conn)
                if current is None or current.get("provider_scope") != self.provider_scope:
                    raise NotFoundError(f"Session '{session_id}' not found.")
                if expected_owner is not None and current.get("owner") != expected_owner:
                    raise ProviderError(
                        "You do not have permission to reconcile this GPU session.",
                        code="forbidden",
                        status_code=403,
                    )
                if current.get("status") != "CLEANUP_PENDING" or current.get("provider_id"):
                    raise ProviderError(
                        "Only unidentified CLEANUP_PENDING sessions without a provider_id can be reconciled absent.",
                        code="invalid_state",
                        status_code=409,
                    )

                updates: dict[str, Any] = {
                    "status": "STOPPED",
                    "allocation_phase": "VERIFIED_ABSENT",
                    "stopped_at": ts,
                    "release_verified_at_ms": ts,
                    "last_accounted_at": ts,
                    "stop_reason": "manual_reconcile_verified_absent",
                    "error": None,
                    "gpu_util": None,
                    "vram_used_mb": None,
                    "temp_c": None,
                    "power_w": None,
                    "last_probe_at": None,
                    "idle_since": None,
                    "drain_owned": False,
                }
                if current.get("started_at") is None and current.get("cu_used") is None:
                    updates["cu_used"] = 0.0

                stopped = await self.repos.sessions.update(
                    session_id,
                    updates,
                    conn=conn,
                )
                await self.repos.operations.reconcile_session_verified_stopped(
                    session_id,
                    provider_scope=self.provider_scope,
                    updated_at_ms=ts,
                    conn=conn,
                )

        if self._terminal_manager is not None:
            with contextlib.suppress(Exception):
                await self._terminal_manager.close_for_session(session_id)
        self.telemetry.clear_session(session_id)
        self.watchdog.clear_session(session_id)
        if self._usage_cache is not None:
            self._usage_cache.invalidate()

        session_owner = str(fresh.get("owner") or "local")
        await self.events.publish(
            level="info",
            event_type="session.reconciled_absent",
            entity_id=session_id,
            owner=session_owner,
            message=f"Unidentified CLEANUP_PENDING session '{fresh['name']}' reconciled absent after live inventory check.",
            payload={"session_id": session_id, "reason": "manual_reconcile_verified_absent"},
        )
        return {"ok": True, "session": stopped}

    async def request_stop_async(
        self,
        *,
        session_id: str | None = None,
        session_name: str | None = None,
        expected_owner: str | None = None,
        expected_generation: int | None = None,
        reason: str = "user_requested",
    ) -> dict[str, Any]:
        """Canonical async 202 stop: persist STOPPING + operation(PENDING) <= 250ms, verify release in background."""
        sess: dict[str, Any] | None = None
        if session_id:
            sess = await self.repos.sessions.get(session_id)
        elif session_name:
            sess = await self.repos.sessions.get_active_by_name(
                session_name, owner=expected_owner, provider_scope=self.provider_scope, include_external=True
            )
        else:
            active = await self.repos.sessions.list_active(
                provider_scope=self.provider_scope,
                owner=expected_owner,
                include_external=(expected_owner is None),
            )
            sess = active[0] if active else None

        if sess is None:
            raise NotFoundError("No matching session found to stop.")
        if expected_owner is not None and sess.get("owner") != expected_owner:
            raise ProviderError(
                "You do not have permission to stop this GPU session.",
                code="forbidden",
                status_code=403,
            )

        sid = sess["id"]
        owner = str(sess.get("owner") or "local")
        decided_ts = now_ms()
        async with self._session_lock_registry.lock(sid):
            async with self.repos.db.transaction(immediate=True) as conn:
                fresh = await self.repos.sessions.get(sid, conn=conn)
                if fresh is None:
                    raise NotFoundError("Session no longer exists.")
                if expected_owner is not None and fresh.get("owner") != expected_owner:
                    raise ProviderError(
                        "You do not have permission to stop this GPU session.",
                        code="forbidden",
                        status_code=403,
                    )
                self._check_expected_generation(fresh, expected_generation)
                if fresh["status"] == "STOPPED":
                    return await self.repos.operations.create(
                        owner=owner,
                        op_type="stop",
                        status="VERIFIED_STOPPED",
                        target_session_id=sid,
                        all_confirmed_stopped=True,
                        billing_may_continue=False,
                        result={"already_stopped": True, "session_id": sid},
                        conn=conn,
                    )
                if fresh.get("provider_id") and fresh["status"] in ("STARTING", "RUNNING"):
                    await self.repos.sessions.update(
                        sid,
                        {
                            "status": "STOPPING",
                            "stop_reason": reason,
                            "stop_decided_at_ms": fresh.get("stop_decided_at_ms") or decided_ts,
                        },
                        expected_status=("STARTING", "RUNNING"),
                        conn=conn,
                    )
                await self.repos.batch_jobs.mark_session_jobs_cancelling(
                    sid, reason=reason, provider_scope=self.provider_scope, conn=conn
                )
                op = await self.repos.operations.create(
                    owner=owner,
                    op_type="stop",
                    status="PENDING",
                    target_session_id=sid,
                    all_confirmed_stopped=False,
                    billing_may_continue=True,
                    result={"session_id": sid, "reason": reason},
                    conn=conn,
                )

        op_id = op["operation_id"]

        async def _bg_stop() -> None:
            try:
                res = await self.stop_session(
                    session_id=sid,
                    expected_owner=expected_owner,
                    reason=reason,
                )
                if res.get("cleanup_pending"):
                    raw_err = res.get("error")
                    safe_err = redact_sensitive(str(raw_err))[:240] if raw_err else None
                    await self.repos.operations.update(
                        op_id,
                        {
                            "status": "CLEANUP_PENDING",
                            "all_confirmed_stopped": False,
                            "billing_may_continue": True,
                            "error_code": "termination_failed",
                            "result": {"session_id": sid, "error": safe_err},
                        },
                    )
                else:
                    await self.repos.operations.update(
                        op_id,
                        {
                            "status": "VERIFIED_STOPPED",
                            "all_confirmed_stopped": True,
                            "billing_may_continue": False,
                            "result": {"session_id": sid, "already_stopped": bool(res.get("already_stopped"))},
                        },
                    )
            except Exception as exc:
                safe_err = redact_sensitive(str(exc))[:240]
                await self.repos.operations.update(
                    op_id,
                    {
                        "status": "FAILED",
                        "all_confirmed_stopped": False,
                        "billing_may_continue": True,
                        "error_code": type(exc).__name__,
                        "result": {"session_id": sid, "error": safe_err},
                    },
                )

        task = asyncio.create_task(_bg_stop(), name=f"async-stop-{op_id}")
        self._async_ops_tasks.add(task)
        task.add_done_callback(self._async_ops_tasks.discard)
        return op

    async def terminate_sessions_for_owner(
        self,
        owner: str,
        *,
        reason: str = "compute_revoked",
        actor: str = "admin",
        cancel_queued_jobs: bool = True,
        close_connections: bool = True,
        operation_id: str | None = None,
        pre_blocked_job_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Targeted owner compute revocation: optional <=1s WS/SSE close, cancel owner starts, close tunnels, stop owner GPUs ONLY."""
        # 1. Close ONLY this owner's live WS/SSE connections (<= 1s) when close_connections=True
        closed_conns = 0
        if close_connections and self._connections is not None:
            closed_conns = await self._connections.close_for_owner(
                owner, code=4403, reason=reason
            )

        # 2. Cancel in-flight start tasks owned ONLY by `owner`
        owner_tasks = list(self._owner_start_tasks.get(owner, ()))
        for t in owner_tasks:
            if not t.done():
                t.cancel()
        if owner_tasks:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    asyncio.gather(*owner_tasks, return_exceptions=True),
                    timeout=2.0,
                )

        # 3. Close ONLY this owner's SSH tunnels
        with contextlib.suppress(Exception):
            await self.tunnels.close_for_owner(owner, reason=reason)

        # 4. Block queued/waiting jobs belonging to `owner` (collecting exact IDs)
        newly_blocked_ids: list[str] = []
        if cancel_queued_jobs:
            newly_blocked_ids = await self.repos.batch_jobs.block_owner_queued_jobs_with_ids(
                owner, reason=reason, provider_scope=self.provider_scope
            )
        blocked_job_ids = list(dict.fromkeys([*(pre_blocked_job_ids or ()), *newly_blocked_ids]))
        blocked_jobs = len(blocked_job_ids)

        # 5. Stop ONLY active managed sessions owned by `owner` (reuse caller's operation_id if provided!)
        if operation_id is not None:
            op = await self.repos.operations.get(operation_id, provider_scope=self.provider_scope)
            if op is None:
                op = await self.repos.operations.create(
                    owner=owner,
                    op_type="revoke_owner",
                    status="PENDING",
                    access_revoked=True,
                    all_confirmed_stopped=False,
                    billing_may_continue=True,
                    result={
                        "actor": actor,
                        "reason": reason,
                        "closed_connections": closed_conns,
                        "blocked_job_ids": blocked_job_ids,
                    },
                )
        else:
            op = await self.repos.operations.create(
                owner=owner,
                op_type="revoke_owner",
                status="PENDING",
                access_revoked=True,
                all_confirmed_stopped=False,
                billing_may_continue=True,
                result={
                    "actor": actor,
                    "reason": reason,
                    "closed_connections": closed_conns,
                    "blocked_job_ids": blocked_job_ids,
                },
            )
        op_id = op["operation_id"]

        active = await self.repos.sessions.list_active(
            provider_scope=self.provider_scope,
            owner=owner,
            include_external=False,
        )
        if active:
            await self.repos.operations.upsert_targets(
                op_id, [str(s["id"]) for s in active], status="PENDING"
            )
        stopped_ids: list[str] = []
        pending_ids: list[str] = []
        for sess in active:
            sid = sess["id"]
            try:
                res = await self.stop_session(session_id=sid, reason=reason)
                if res.get("cleanup_pending"):
                    pending_ids.append(sid)
                    await self.repos.operations.upsert_targets(
                        op_id, [sid], status="CLEANUP_PENDING"
                    )
                else:
                    stopped_ids.append(sid)
                    await self.repos.operations.upsert_targets(
                        op_id, [sid], status="VERIFIED_STOPPED"
                    )
            except NotFoundError:
                await self.repos.operations.upsert_targets(
                    op_id, [sid], status="VERIFIED_STOPPED"
                )
                continue
            except Exception as exc:
                logger.warning("Failed stopping owner %s session %s: %s", owner, sid, exc)
                pending_ids.append(sid)
                await self.repos.operations.upsert_targets(
                    op_id, [sid], status="CLEANUP_PENDING"
                )

        all_confirmed = len(pending_ids) == 0
        final_status = "VERIFIED_STOPPED" if all_confirmed else "CLEANUP_PENDING"
        updated_op = await self.repos.operations.update(
            op_id,
            {
                "status": final_status,
                "access_revoked": True,
                "all_confirmed_stopped": all_confirmed,
                "billing_may_continue": not all_confirmed,
                "error_code": None if all_confirmed else "termination_failed",
                "result": {
                    "actor": actor,
                    "reason": reason,
                    "closed_connections": closed_conns,
                    "blocked_jobs": blocked_jobs,
                    "blocked_job_ids": blocked_job_ids,
                    "stopped_sessions": stopped_ids,
                    "pending_sessions": pending_ids,
                },
            },
        )
        return {
            "ok": all_confirmed,
            "owner": owner,
            "operation_id": op_id,
            "status": final_status,
            "access_revoked": True,
            "all_confirmed_stopped": all_confirmed,
            "billing_may_continue": not all_confirmed,
            "cleanup_pending": not all_confirmed,
            "closed_connections": closed_conns,
            "blocked_jobs": blocked_jobs,
            "blocked_job_ids": blocked_job_ids,
            "stopped_sessions": stopped_ids,
            "pending_sessions": pending_ids,
            "operation": updated_op or op,
        }

    async def stop_all(
        self,
        *,
        confirmed: bool = False,
        reason: str = "emergency_stop_all",
        operation_id: str | None = None,
    ) -> dict[str, Any]:
        """Emergency Stop All: ref-counted exclusive barrier, joins ALL in-flight starts & verifies absence."""
        if not confirmed:
            raise ConfigError("Emergency Stop All requires confirmed=true.")

        # 1. Close new start admissions immediately & keep closed until ALL overlapping stop_all finish (P0-01!)
        self._stop_all_active_count += 1
        self._stop_all_in_progress = True
        self._emergency_stop_epoch += 1
        with contextlib.suppress(Exception):
            await self._engage_emergency_stop_lock(reason=reason)

        try:
            async with self._stop_all_lock:
                # 2. Cancel & JOIN every in-flight start_session() task (even paused in get_usage/allocate!)
                current = asyncio.current_task()
                inflight = [
                    t
                    for t in list(self._inflight_start_tasks)
                    if t is not current and not t.done()
                ]
                for t in inflight:
                    t.cancel()
                if inflight:
                    await asyncio.gather(*inflight, return_exceptions=True)

                # 3. Stop all active ledger rows (re-queried AFTER in-flight starts finished!)
                active_rows = await self.repos.sessions.list_active(
                    provider_scope=self.provider_scope, include_external=True
                )
                if operation_id and active_rows:
                    await self.repos.operations.upsert_targets(
                        operation_id,
                        [str(r["id"]) for r in active_rows],
                        status="PENDING",
                    )
                unique_stopped_ids: set[str] = set()
                pending_pids: set[str] = set()
                pending_unidentified_ids: set[str] = set()
                reconcile_error: str | None = None

                for row in active_rows:
                    row_id = str(row["id"])
                    try:
                        res = await self.stop_session(session_id=row_id, reason=reason)
                    except NotFoundError:
                        if operation_id:
                            await self.repos.operations.upsert_targets(
                                operation_id, [row_id], status="VERIFIED_STOPPED"
                            )
                        continue
                    except Exception as exc:
                        logger.warning("Emergency Stop All failed for session %s: %s", row_id, exc)
                        row_pid = row.get("provider_id")
                        if row_pid:
                            pending_pids.add(str(row_pid))
                        else:
                            pending_unidentified_ids.add(row_id)
                        if reconcile_error is None:
                            reconcile_error = redact_sensitive(str(exc))[:240]
                        if operation_id:
                            await self.repos.operations.upsert_targets(
                                operation_id, [row_id], status="CLEANUP_PENDING"
                            )
                        continue
                    post_row = res.get("session") or row
                    post_pid = post_row.get("provider_id") or row.get("provider_id")
                    if res.get("cleanup_pending"):
                        if post_pid:
                            pending_pids.add(str(post_pid))
                        else:
                            pending_unidentified_ids.add(row_id)
                        if operation_id:
                            await self.repos.operations.upsert_targets(
                                operation_id, [row_id], status="CLEANUP_PENDING"
                            )
                    else:
                        if operation_id:
                            await self.repos.operations.upsert_targets(
                                operation_id, [row_id], status="VERIFIED_STOPPED"
                            )
                        if not res.get("already_stopped"):
                            unique_stopped_ids.add(str(post_pid or row_id))

                # 4. Sweep live provider inventory WITHOUT double-counting survivors (Backend P2-09 / Product P0-05!)
                inventory_list_ok = True
                try:
                    remote_runtimes = await self.provider.list_runtimes()
                except Exception as exc:
                    inventory_list_ok = False
                    reconcile_error = str(exc)
                    await self.events.publish(
                        level="error",
                        event_type="session.stop_all_reconcile_failed",
                        message=f"Emergency Stop All could not verify remote provider inventory: {reconcile_error}",
                        payload={"error": reconcile_error},
                    )
                    remote_runtimes = []

                swept_candidates: set[str] = set()
                sweep_errors: list[str] = []
                for rt in remote_runtimes:
                    try:
                        await self.provider.terminate(rt.provider_id, name=rt.name)
                        swept_candidates.add(rt.provider_id)
                    except NotFoundError:
                        swept_candidates.add(rt.provider_id)
                    except Exception as exc:
                        pending_pids.add(rt.provider_id)
                        sweep_errors.append(str(exc))

                # 5. Final authoritative verification: finalize DB rows for confirmed-gone swept runtimes,
                # credit ONLY verified absences, and deduplicate pending keys (zero 1 stopped / 1 pending!).
                surviving_ids: set[str] = set()
                verify_ok = False
                if inventory_list_ok:
                    try:
                        remaining_runtimes = await self.provider.list_runtimes()
                        verify_ok = True
                        surviving_ids = {r.provider_id for r in remaining_runtimes}

                        # Round 9 Product P0-05: Credit BOTH swept runtimes AND positively identified
                        # pending_pids that are now confirmed absent by authoritative final inventory!
                        confirmed_gone_pids = (swept_candidates | set(pending_pids)) - surviving_ids
                        for gone_pid in confirmed_gone_pids:
                            unique_stopped_ids.add(gone_pid)
                            pending_pids.discard(gone_pid)
                            db_row = await self.repos.sessions.get_by_provider_id(
                                gone_pid, provider_scope=self.provider_scope
                            )
                            if db_row is not None and db_row["status"] in {
                                "STARTING",
                                "RUNNING",
                                "STOPPING",
                                "CLEANUP_PENDING",
                            }:
                                async with self._session_lock_registry.lock(db_row["id"]):
                                    async with self.repos.db.transaction(immediate=True) as conn:
                                        latest_r = (
                                            await self.repos.sessions.get(db_row["id"], conn=conn)
                                            or db_row
                                        )
                                        if latest_r["status"] != "STOPPED":
                                            final_cu, _d, eff_ts = await self._accrue_session_until(
                                                latest_r,
                                                end_ts=now_ms(),
                                                source="session_stop",
                                                conn=conn,
                                            )
                                            await self.repos.sessions.update(
                                                db_row["id"],
                                                {
                                                    "status": "STOPPED",
                                                    "allocation_phase": "VERIFIED_ABSENT",
                                                    "stopped_at": eff_ts,
                                                    "stop_decided_at_ms": latest_r.get("stop_decided_at_ms") or eff_ts,
                                                    "stop_requested_at_ms": latest_r.get("stop_requested_at_ms") or eff_ts,
                                                    "release_verified_at_ms": eff_ts,
                                                    "last_accounted_at": eff_ts,
                                                    "cu_used": final_cu,
                                                    "gpu_util": None,
                                                    "vram_used_mb": None,
                                                    "temp_c": None,
                                                    "power_w": None,
                                                    "last_probe_at": None,
                                                    "idle_since": None,
                                                    "drain_owned": False,
                                                    "stop_reason": reason,
                                                    "error": None,
                                                },
                                                conn=conn,
                                            )
                                        await self.repos.operations.reconcile_session_verified_stopped(
                                            db_row["id"],
                                            provider_scope=self.provider_scope,
                                            updated_at_ms=now_ms(),
                                            conn=conn,
                                        )
                                self.telemetry.clear_session(db_row["id"])
                                self.watchdog.clear_session(db_row["id"])
                                pending_unidentified_ids.discard(db_row["id"])
                            elif db_row is not None and db_row["status"] == "STOPPED":
                                await self.repos.operations.reconcile_session_verified_stopped(
                                    db_row["id"],
                                    provider_scope=self.provider_scope,
                                    updated_at_ms=now_ms(),
                                )

                        if remaining_runtimes:
                            for r in remaining_runtimes:
                                pending_pids.add(r.provider_id)
                            ids = ", ".join(r.provider_id for r in remaining_runtimes)
                            reconcile_error = (
                                f"Provider still reports {len(remaining_runtimes)} active runtime(s) after Emergency Stop: {ids}"
                            )
                            for r in remaining_runtimes:
                                row = await self.repos.sessions.get_by_provider_id(
                                    r.provider_id, provider_scope=self.provider_scope
                                )
                                if row is not None and row["status"] == "STOPPED":
                                    await self.repos.sessions.update(
                                        row["id"],
                                        {
                                            "status": "CLEANUP_PENDING",
                                            "stopped_at": None,
                                            "error": "Runtime survived Emergency Stop termination",
                                        },
                                    )
                    except Exception as exc:
                        reconcile_error = str(exc)

                # Round 10 Product P0-05: If final authoritative verification failed OR any runtime
                # was rediscovered/failed termination during Step 4/5:
                # 1) Include all unverified swept_candidates in pending_pids when not verify_ok.
                # 2) Remove EVERY unresolved/surviving/pending ID from unique_stopped_ids (never count 1/1!).
                # 3) Restore any SQLite ledger row falsely marked STOPPED in Step 3 back to CLEANUP_PENDING
                #    AND clear premature `stopped_at=None` (Round 11 Product P2 NEW-01!).
                if not verify_ok:
                    pending_pids |= swept_candidates

                unresolved_pids: set[str] = set(pending_pids) | set(surviving_ids)
                unique_stopped_ids -= unresolved_pids

                for unresolved_pid in unresolved_pids:
                    db_row = await self.repos.sessions.get_by_provider_id(
                        unresolved_pid, provider_scope=self.provider_scope
                    )
                    if db_row is not None and db_row["status"] == "STOPPED":
                        async with self._session_lock_registry.lock(db_row["id"]):
                            await self.repos.sessions.update(
                                db_row["id"],
                                {
                                    "status": "CLEANUP_PENDING",
                                    "stopped_at": None,
                                    "error": reconcile_error
                                    or "Runtime rediscovered or unverified during Emergency Stop All",
                                },
                            )

                if sweep_errors and not verify_ok and reconcile_error is None:
                    reconcile_error = sweep_errors[0]

                stopped_count = len(unique_stopped_ids)

                # Deduplicate final pending count strictly by canonical provider_id (or row_id if unidentified)
                final_pending_keys: set[str] = set(unresolved_pids)
                still_pending = await self.repos.sessions.list_cleanup_pending(
                    provider_scope=self.provider_scope
                )
                for row in still_pending:
                    pid = row.get("provider_id")
                    if pid:
                        final_pending_keys.add(str(pid))
                    else:
                        final_pending_keys.add(str(row["id"]))
                for row_id in pending_unidentified_ids:
                    fresh_r = await self.repos.sessions.get(row_id)
                    if fresh_r is not None and fresh_r["status"] in {"STOPPING", "CLEANUP_PENDING"}:
                        final_pending_keys.add(str(fresh_r.get("provider_id") or row_id))

                cleanup_pending_count: int | None = (
                    None
                    if (reconcile_error is not None and len(final_pending_keys) == 0)
                    else len(final_pending_keys)
                )

                await self.tunnels.stop()
                self.recipes.reset_gpu_recipes()

                all_clean = cleanup_pending_count == 0 and reconcile_error is None
                if all_clean and hasattr(self.repos.operations, "reconcile_stop_all_verified_empty"):
                    await self.repos.operations.reconcile_stop_all_verified_empty(
                        provider_scope=self.provider_scope,
                    )
                safe_reconcile_error = (
                    redact_sensitive(str(reconcile_error))[:240]
                    if reconcile_error is not None
                    else None
                )
                await self.events.publish(
                    level="warn" if all_clean else "error",
                    event_type="session.stop_all",
                    message=(
                        f"Emergency Stop All completed: {stopped_count} stopped, "
                        f"{'unknown' if cleanup_pending_count is None else cleanup_pending_count} pending cleanup"
                        + (f" (reconcile error: {safe_reconcile_error})" if safe_reconcile_error else "")
                    ),
                    payload={
                        "stopped_count": stopped_count,
                        "cleanup_pending_count": cleanup_pending_count,
                        "reconcile_error": safe_reconcile_error,
                    },
                )
                return {
                    "ok": all_clean,
                    "stopped_count": stopped_count,
                    "cleanup_pending_count": cleanup_pending_count,
                    "reconcile_failed": reconcile_error is not None,
                    "error": safe_reconcile_error,
                }
        finally:
            self._stop_all_active_count -= 1
            if self._stop_all_active_count <= 0:
                self._stop_all_active_count = 0
                self._stop_all_in_progress = False

    async def restart_tunnel(
        self,
        *,
        session_name: str = "main",
        session_id: str | None = None,
        expected_owner: str | None = None,
    ) -> dict[str, Any]:
        session: dict[str, Any] | None = None
        if session_id:
            session = await self.repos.sessions.get(session_id)
        else:
            cand = await self.repos.sessions.get_active_by_name(
                session_name, provider_scope=self.provider_scope, include_external=False
            )
            if cand is not None:
                session = cand
            elif session_name != "main":
                raise NotFoundError(f"Active managed session '{session_name}' not found.")
            else:
                running = await self.repos.sessions.list_running(
                    provider_scope=self.provider_scope,
                    owner=expected_owner,
                    include_external=False,
                )
                session = running[0] if running else None

        if session is None:
            raise NotFoundError("No active RUNNING managed session found for tunnel restart.")

        # Acquire per-session lifecycle lock & revalidate ownership + RUNNING state (Backend P1-12!)
        async with self._session_lock_registry.lock(session["id"]):
            fresh = await self.repos.sessions.get(session["id"])
            if (
                fresh is None
                or fresh["status"] != "RUNNING"
                or fresh.get("external_unmanaged")
                or not fresh.get("provider_id")
            ):
                raise NotFoundError("No active RUNNING managed session found for tunnel restart.")
            if expected_owner is not None and fresh.get("owner") != expected_owner:
                raise ProviderError(
                    "You do not have permission to restart tunnels for this session.",
                    code="forbidden",
                    status_code=403,
                )
            status = await self.tunnels.restart(
                session_name=fresh["name"],
                provider_id=str(fresh["provider_id"]),
                session_id=fresh["id"],
                owner=str(fresh.get("owner") or "local"),
            )
            return {"ok": True, "tunnel": status}

    async def exec_preset(
        self,
        *,
        session_name: str = "main",
        preset: str,
        session_id: str | None = None,
        expected_owner: str | None = None,
    ) -> dict[str, Any]:
        cmd = EXEC_PRESETS.get(preset)
        if cmd is None:
            raise ConfigError(
                f"Unknown exec preset '{preset}'. Allowed: {', '.join(sorted(EXEC_PRESETS))}"
            )
        session: dict[str, Any] | None = None
        if session_id:
            session = await self.repos.sessions.get(session_id)
        else:
            cand = await self.repos.sessions.get_active_by_name(
                session_name, provider_scope=self.provider_scope, include_external=False
            )
            if cand is not None:
                session = cand
            elif session_name != "main":
                raise NotFoundError(f"Active managed session '{session_name}' not found.")
            else:
                running = await self.repos.sessions.list_running(
                    provider_scope=self.provider_scope,
                    owner=expected_owner,
                    include_external=False,
                )
                session = running[0] if running else None

        if session is None:
            raise NotFoundError("No active RUNNING managed GPU runtime found for exec preset.")

        # Acquire per-session lifecycle lock & revalidate ownership + RUNNING state (Backend P1-12!)
        async with self._session_lock_registry.lock(session["id"]):
            fresh = await self.repos.sessions.get(session["id"])
            if (
                fresh is None
                or fresh["status"] != "RUNNING"
                or fresh.get("external_unmanaged")
                or not fresh.get("provider_id")
            ):
                raise NotFoundError("No active RUNNING managed GPU runtime found for exec preset.")
            if expected_owner is not None and fresh.get("owner") != expected_owner:
                raise ProviderError(
                    "You do not have permission to run diagnostics on this session.",
                    code="forbidden",
                    status_code=403,
                )
            target_sid = fresh["id"]
            target_pid = str(fresh["provider_id"])
            target_name = fresh["name"]
            await self.repos.sessions.touch_activity_monotonic(target_sid, now_ms())

        res = await self.provider.exec_command(
            target_pid,
            cmd,
            name=target_name,
            timeout_s=self.settings.exec_timeout_s,
        )
        return {
            "ok": res.exit_code == 0,
            "exit_code": res.exit_code,
            "output": res.stdout if res.stdout else res.stderr,
            "stderr": res.stderr,
            "duration_ms": res.duration_ms,
        }
