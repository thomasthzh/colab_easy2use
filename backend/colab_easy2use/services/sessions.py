"""GPU session lifecycle service: full Emergency Stop barrier, shielded cleanup, fresh-balance 503 fallback."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

from ..config import GPU_BY_ID, Settings
from ..db.repositories import Repositories, now_ms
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
from .budget import BudgetExceededError, BudgetService, make_start_fingerprint
from .events import EventBus
from .recipes import RecipeService
from .telemetry import TelemetryService, record_split_accrual
from .tunnels import TunnelService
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
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._name_locks: dict[str, asyncio.Lock] = {}
        self._key_locks: dict[str, asyncio.Lock] = {}

        # Emergency-stop barrier: ref-counted + serialized lock so overlapping stop_all() calls
        # NEVER reopen admission prematurely until ALL stop_all() invocations finish & verify!
        self._emergency_stop_epoch: int = 0
        self._stop_all_lock = asyncio.Lock()
        self._stop_all_active_count: int = 0
        self._stop_all_in_progress: bool = False
        self._inflight_start_tasks: set[asyncio.Task[Any]] = set()
        self._inflight_start_sessions: set[str] = set()
        self._untracked_external: list[dict[str, Any]] = []

        self.busy: bool = False
        self.busy_action: str = ""
        self.busy_owner: str | None = None
        self.last_retry_count: int = 0

    def bind_instance_id(self, instance_id: str) -> None:
        self._instance_id = instance_id

    @property
    def provider_scope(self) -> str:
        return self.settings.provider_scope

    def get_lock(self, session_id: str) -> asyncio.Lock:
        lock = self._session_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[session_id] = lock
        return lock

    def _get_name_lock(self, session_name: str) -> asyncio.Lock:
        lock = self._name_locks.get(session_name)
        if lock is None:
            lock = asyncio.Lock()
            self._name_locks[session_name] = lock
        return lock

    def _get_key_lock(self, request_key: str) -> asyncio.Lock:
        lock = self._key_locks.get(request_key)
        if lock is None:
            lock = asyncio.Lock()
            self._key_locks[request_key] = lock
        return lock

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
            logger.warning("Startup provider reconcile skipped due to error: %s", exc)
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
                            "stopped_at": ts_now,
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
                                    "stopped_at": eff_ts,
                                    "last_accounted_at": eff_ts,
                                    "cu_used": final_cu,
                                    "drain_owned": False,
                                    "stop_reason": "startup_cleanup_recovered",
                                    "error": None,
                                },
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
                                "stopped_at": eff_ts,
                                "last_accounted_at": eff_ts,
                                "cu_used": final_cu,
                                "drain_owned": False,
                                "stop_reason": "reconciled_gone",
                                "error": None,
                            },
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
                                        "stopped_at": eff_ts,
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
                                "stopped_at": eff_ts,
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
                            "stopped_at": eff_ts,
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
        confirmed: bool = False,
        owner: str = "local",
        request_key: str | None = None,
        expected_mock_mode: bool | None = None,
        expected_instance_id: str | None = None,
        shared_worker: bool = False,
        allow_scheduler: bool = False,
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

        # Run inside a dedicated inner task tracked by `_inflight_start_tasks` BEFORE the first await!
        # This lets `stop_all()` cancel & join every in-flight start cleanly WITHOUT cancelling the
        # outer ASGI request coroutine (avoiding Starlette BaseHTTPMiddleware EndOfStream errors).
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
                owner=owner,
                request_key=request_key,
                shared_worker=shared_worker,
                allow_scheduler=allow_scheduler,
                start_epoch=start_epoch,
            ),
            name=f"start-session-{clean_name}",
        )
        self._inflight_start_tasks.add(inner_task)
        try:
            return await inner_task
        except asyncio.CancelledError:
            # Wait for inner task's shielded cleanup to finish even under repeated cancellation!
            if not inner_task.done():
                inner_task.cancel()
            while not inner_task.done():
                try:
                    await asyncio.shield(inner_task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            # If cancellation came from Emergency Stop All, convert to clean HTTP 409 ProviderError!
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
        owner: str,
        request_key: str | None,
        shared_worker: bool,
        allow_scheduler: bool,
        start_epoch: int,
    ) -> dict[str, Any]:
        # Validate provider config BEFORE touching budget or allocate() (0 allocs on invalid config!)
        await self.provider.validate_config()
        self._assert_emergency_barrier(start_epoch, session_name)

        name_lock = self._get_name_lock(session_name)
        key_lock = self._get_key_lock(request_key) if request_key else None

        async with name_lock:
            self._assert_emergency_barrier(start_epoch, session_name)
            if key_lock is not None:
                async with key_lock:
                    return await self._start_serialized(
                        requested_acc=requested_acc,
                        session_name=session_name,
                        high_mem=high_mem,
                        auto_fallback=auto_fallback,
                        fallback_chain=fallback_chain,
                        min_vram_gb=min_vram_gb,
                        require_bf16=require_bf16,
                        cu_cap=cu_cap,
                        owner=owner,
                        request_key=request_key,
                        shared_worker=shared_worker,
                        allow_scheduler=allow_scheduler,
                        start_epoch=start_epoch,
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
                owner=owner,
                request_key=request_key,
                shared_worker=shared_worker,
                allow_scheduler=allow_scheduler,
                start_epoch=start_epoch,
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
        owner: str,
        request_key: str | None,
        shared_worker: bool,
        allow_scheduler: bool,
        start_epoch: int,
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

        usage = await self.provider.get_usage()
        # Re-check barrier IMMEDIATELY after slow get_usage() (closes P0-01!)
        self._assert_emergency_barrier(start_epoch, session_name)
        balance = float(usage.balance)
        balance_observed_at = int(usage.updated_at or now_ms())

        # Atomic BEGIN IMMEDIATE idempotency + compatibility + budget check + STARTING reservation
        session, is_existing = await self.budget.reserve_session_atomically(
            name=session_name,
            accelerator=requested_acc,
            high_mem=high_mem,
            owner=owner,
            balance=balance,
            balance_observed_at=balance_observed_at,
            requested_cu_cap=cu_cap,
            min_vram_gb=min_vram_gb,
            require_bf16=require_bf16,
            auto_fallback=eff_auto_fallback,
            fallback_chain=eff_fallback_chain,
            shared_worker=shared_worker,
            allow_scheduler=allow_scheduler,
            request_key=request_key,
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

        # Candidate list: primary first, then VRAM + BF16 compatible fallback candidates
        candidates: list[str] = [requested_acc]
        if use_fallback:
            for item in raw_chain:
                cand = str(item).strip().upper()
                spec = GPU_BY_ID.get(cand)
                if spec is not None and cand not in candidates:
                    if min_vram_gb > 0 and spec.vram_gb < min_vram_gb:
                        continue
                    if require_bf16 and not spec.supports_bf16:
                        continue
                    candidates.append(cand)

        self.busy = True
        self.busy_action = f"Starting {requested_acc} runtime '{session_name}'"
        self.busy_owner = owner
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
                    allocated = await self.provider.allocate(
                        name=session_name,
                        accelerator=cand_acc,
                        high_mem=high_mem,
                        request_key=request_key,
                    )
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
                    if retry_count >= max_retries:
                        self.last_retry_count = retry_count
                        exc.details["retry_count"] = retry_count
                        await self.repos.sessions.update(
                            session_id,
                            {
                                "status": "ERROR",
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

                    # HARD INVARIANT (P0-04 & P1-15): Refresh authoritative balance BEFORE fallback repricing;
                    # if usage refresh itself fails (no runtime allocated yet!), release STARTING reservation cleanly!
                    try:
                        live_usage = await self.provider.get_usage()
                        balance = float(live_usage.balance)
                        balance_observed_at = int(live_usage.updated_at or now_ms())
                    except Exception as refresh_exc:
                        await self.repos.sessions.update(
                            session_id,
                            {
                                "status": "ERROR",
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
                                min_vram_gb=min_vram_gb,
                                require_bf16=require_bf16,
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
                                min_vram_gb=min_vram_gb,
                                require_bf16=require_bf16,
                            )
                        except BudgetExceededError:
                            await self.repos.sessions.update(
                                session_id,
                                {
                                    "status": "ERROR",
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
                    await asyncio.sleep(0.01 if self.provider.is_mock else min(1.5 * retry_count, 5.0))

                except RateLimitError as exc:
                    if retry_count >= max_retries:
                        self.last_retry_count = retry_count
                        exc.details["retry_count"] = retry_count
                        await self.repos.sessions.update(
                            session_id,
                            {
                                "status": "ERROR",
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
                        else min(float(exc.retry_after_s or (1.5 * retry_count)), 5.0)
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

            sess_lock = self.get_lock(session_id)
            async with sess_lock:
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

                updated = await self.repos.sessions.update(
                    session_id,
                    {
                        "provider_id": allocated.provider_id,
                        "accelerator": actual_acc,
                        "status": "RUNNING",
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
            self.busy = False
            self.busy_action = ""
            self.busy_owner = None

    async def _mark_aborted_start_stopped(self, session_id: str, reason: str) -> None:
        await self.repos.sessions.update(
            session_id,
            {"status": "STOPPED", "stopped_at": now_ms(), "stop_reason": reason},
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
                    "stopped_at": eff_ts,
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

        stopped_fields: dict[str, Any] = {
            "status": "STOPPED",
            "stopped_at": now_ms(),
            "stop_reason": "cancelled_during_startup",
            "error": None,
        }
        if effective_pid:
            stopped_fields["provider_id"] = effective_pid
        with contextlib.suppress(Exception):
            await self.repos.sessions.update(session_id, stopped_fields)
            await self.events.publish(
                level="warn",
                event_type="session.startup_cancelled",
                entity_id=session_id,
                owner=owner,
                message=f"Cancelled startup for '{session_name}' and confirmed remote cleanup",
            )

    async def stop_session(
        self,
        *,
        session_id: str | None = None,
        session_name: str | None = None,
        expected_owner: str | None = None,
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

        lock = self.get_lock(sess["id"])
        async with lock:
            fresh = await self.repos.sessions.get(sess["id"])
            if fresh is None:
                raise NotFoundError("Session no longer exists.")
            if expected_owner is not None and fresh.get("owner") != expected_owner:
                raise ProviderError(
                    "You do not have permission to stop this GPU session.",
                    code="forbidden",
                    status_code=403,
                )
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
        self.busy = True
        self.busy_action = f"Stopping runtime '{session['name']}'"
        self.busy_owner = session_owner
        try:
            await self.tunnels.stop(
                session_name=session["name"], session_id=session_id, owner=session_owner
            )
            self.recipes.reset_gpu_recipes(session_id=session_id)

            # HARD INVARIANT (Round 9 P0-01 / P0-06 & P0-09):
            # When provider_id is missing (unidentified pre-ID STARTING/STOPPING/CLEANUP_PENDING):
            # 1) NEVER flip status to STOPPED based on a temporarily empty inventory.
            # 2) NEVER flip CLEANUP_PENDING -> STOPPING before identity exists.
            # 3) NEVER guess & terminate an unverified runtime by mutable `name`!
            # Always accrue elapsed CU from created_at and retain CLEANUP_PENDING!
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
                return {
                    "ok": False,
                    "already_stopped": False,
                    "cleanup_pending": True,
                    "error": (pending or {}).get("error")
                    or "Unidentified allocation retained as CLEANUP_PENDING until positively reconciled",
                    "session": pending,
                }

            if not already_claimed_stopping and provider_id:
                await self.repos.sessions.update(
                    session_id,
                    {"status": "STOPPING", "stop_reason": reason},
                )

            if provider_id:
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
                        payload={"session_id": session_id, "error": str(exc)},
                    )
                    return {
                        "ok": False,
                        "already_stopped": False,
                        "cleanup_pending": True,
                        "error": str(exc),
                        "session": pending,
                    }

            ts = now if now is not None else now_ms()
            async with self.repos.db.transaction(immediate=True) as conn:
                latest = await self.repos.sessions.get(session_id, conn=conn) or session
                final_cu, _delta, effective_ts = await self._accrue_session_until(
                    latest, end_ts=ts, source="session_stop", conn=conn
                )
                stopped = await self.repos.sessions.update(
                    session_id,
                    {
                        "status": "STOPPED",
                        "stopped_at": effective_ts,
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

            self.telemetry.clear_session(session_id)
            self.watchdog.clear_session(session_id)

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
                "session": stopped,
            }
        finally:
            self.busy = False
            self.busy_action = ""
            self.busy_owner = None

    async def stop_all(
        self, *, confirmed: bool = False, reason: str = "emergency_stop_all"
    ) -> dict[str, Any]:
        """Emergency Stop All: ref-counted exclusive barrier, joins ALL in-flight starts & verifies absence."""
        if not confirmed:
            raise ConfigError("Emergency Stop All requires confirmed=true.")

        # 1. Close new start admissions immediately & keep closed until ALL overlapping stop_all finish (P0-01!)
        self._stop_all_active_count += 1
        self._stop_all_in_progress = True
        self._emergency_stop_epoch += 1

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
                unique_stopped_ids: set[str] = set()
                pending_pids: set[str] = set()
                pending_unidentified_ids: set[str] = set()
                reconcile_error: str | None = None

                for row in active_rows:
                    res = await self.stop_session(session_id=row["id"], reason=reason)
                    post_row = res.get("session") or row
                    post_pid = post_row.get("provider_id") or row.get("provider_id")
                    if res.get("cleanup_pending"):
                        if post_pid:
                            pending_pids.add(str(post_pid))
                        else:
                            pending_unidentified_ids.add(str(row["id"]))
                    elif not res.get("already_stopped"):
                        unique_stopped_ids.add(str(post_pid or row["id"]))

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
                                async with self.get_lock(db_row["id"]):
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
                                                    "stopped_at": eff_ts,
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
                                self.telemetry.clear_session(db_row["id"])
                                self.watchdog.clear_session(db_row["id"])
                                pending_unidentified_ids.discard(db_row["id"])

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
                        async with self.get_lock(db_row["id"]):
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

                cleanup_pending_count = len(final_pending_keys)

                await self.tunnels.stop()
                self.recipes.reset_gpu_recipes()

                all_clean = cleanup_pending_count == 0 and reconcile_error is None
                await self.events.publish(
                    level="warn" if all_clean else "error",
                    event_type="session.stop_all",
                    message=(
                        f"Emergency Stop All completed: {stopped_count} stopped, "
                        f"{cleanup_pending_count} pending cleanup"
                        + (f" (reconcile error: {reconcile_error})" if reconcile_error else "")
                    ),
                    payload={
                        "stopped_count": stopped_count,
                        "cleanup_pending_count": cleanup_pending_count,
                        "reconcile_error": reconcile_error,
                    },
                )
                return {
                    "ok": all_clean,
                    "stopped_count": stopped_count,
                    "cleanup_pending_count": cleanup_pending_count,
                    "reconcile_failed": reconcile_error is not None,
                    "error": reconcile_error,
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
        async with self.get_lock(session["id"]):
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
        async with self.get_lock(session["id"]):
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
