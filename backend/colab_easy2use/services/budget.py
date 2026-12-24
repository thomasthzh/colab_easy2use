"""Atomic CU budget guard, fallback repricing & idempotency binding using SQLite BEGIN IMMEDIATE."""

from __future__ import annotations

import datetime
import hashlib
import json
import math
from typing import Any

from ..config import GPU_BY_ID
from ..db.database import Database
from ..db.repositories import Repositories, now_ms
from ..providers.base import ConfigError, ProviderError


def utc_midnight_ms(ts_ms: int | None = None) -> int:
    """UTC midnight timestamp in milliseconds for daily CU cap accounting."""
    if ts_ms is None:
        dt = datetime.datetime.now(datetime.timezone.utc)
    else:
        dt = datetime.datetime.fromtimestamp(ts_ms / 1000.0, tz=datetime.timezone.utc)
    midnight = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    return int(midnight.timestamp() * 1000)


def make_start_fingerprint(
    *,
    owner: str,
    session_name: str,
    accelerator: str,
    high_mem: bool,
    cu_cap: float | None,
    min_vram_gb: int = 0,
    require_bf16: bool = False,
    auto_fallback: bool | None = None,
    fallback_chain: list[str] | None = None,
    shared_worker: bool = False,
    allow_scheduler: bool = False,
) -> str:
    """Deterministic request fingerprint binding an Idempotency-Key to owner + resolved launch parameters."""
    norm_chain = (
        [str(item).strip().upper() for item in fallback_chain]
        if fallback_chain is not None
        else None
    )
    canonical = json.dumps(
        {
            "owner": owner,
            "session_name": session_name,
            "accelerator": accelerator.upper(),
            "high_mem": bool(high_mem),
            "cu_cap": round(float(cu_cap), 4) if cu_cap is not None else None,
            "min_vram_gb": int(min_vram_gb or 0),
            "require_bf16": bool(require_bf16),
            "auto_fallback": bool(auto_fallback) if auto_fallback is not None else None,
            "fallback_chain": norm_chain,
            "shared_worker": bool(shared_worker),
            "allow_scheduler": bool(allow_scheduler),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


class BudgetExceededError(Exception):
    """Raised before provider.allocate() whenever daily, session, capability, or balance guard fails."""

    code: str = "budget_exceeded"
    status_code: int = 409

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}


class BudgetService:
    """Enforces daily_cu_cap, session_cu_cap, capability constraints & balance reservations atomically."""

    def __init__(
        self,
        db: Database,
        repos: Repositories,
        *,
        provider_scope: str = "mock",
    ) -> None:
        self.db = db
        self.repos = repos
        self.provider_scope = provider_scope
        self.last_settings: dict[str, Any] = {}

    async def get_daily_used(self, *, now: int | None = None) -> float:
        return await self.repos.sessions.sum_daily_cu_used(
            utc_midnight_ms(now), provider_scope=self.provider_scope
        )

    async def get_budget_headroom(
        self, balance: float, *, now: int | None = None
    ) -> dict[str, Any]:
        """Compute current available_to_commit headroom across balance, daily cap, and active reservations."""
        settings = await self.repos.settings.get_all()
        daily_cap = settings.get("daily_cu_cap")
        session_cap = settings.get("session_cu_cap")
        session_cap_f = float(session_cap) if session_cap is not None else None

        daily_used = await self.repos.sessions.sum_daily_cu_used(
            utc_midnight_ms(now), provider_scope=self.provider_scope
        )
        active_reserved = await self.repos.sessions.sum_active_reserved_cu(
            provider_scope=self.provider_scope,
            default_session_cap=session_cap_f,
        )
        available_balance = max(0.0, round(float(balance) - active_reserved, 4))
        daily_remaining: float | None = None
        if daily_cap is not None:
            daily_remaining = max(0.0, round(float(daily_cap) - daily_used - active_reserved, 4))

        bounds = [available_balance]
        if daily_remaining is not None:
            bounds.append(daily_remaining)
        available_to_commit = round(min(bounds), 4)
        min_gpu_rate = min(spec.rate_per_hour for spec in GPU_BY_ID.values())
        return {
            "available_to_commit": available_to_commit,
            "available_balance": available_balance,
            "daily_used": round(daily_used, 4),
            "active_reserved": round(active_reserved, 4),
            "daily_remaining": daily_remaining,
            "min_launch_cu": round(min_gpu_rate, 4),
        }

    async def check_accelerator_affordability(
        self,
        *,
        accelerator: str,
        balance: float,
        balance_observed_at: int | None = None,
        requested_cu_cap: float | None = None,
        exclude_session_id: str | None = None,
        min_vram_gb: int = 0,
        require_bf16: bool = False,
        conn: Any = None,
    ) -> dict[str, Any]:
        """Validate accelerator capabilities + materialized balance/session/daily commitments atomically."""
        acc = accelerator.upper()
        if acc not in GPU_BY_ID:
            raise ConfigError(f"Unsupported accelerator: {accelerator}")
        raw_balance = float(balance)
        if not math.isfinite(raw_balance) or raw_balance <= 0.0:
            raise BudgetExceededError(
                f"Insufficient or invalid CU balance ({raw_balance}) to launch {acc}.",
                details={"balance": raw_balance if math.isfinite(raw_balance) else None, "accelerator": acc},
            )
        spec = GPU_BY_ID[acc]
        if min_vram_gb > 0 and spec.vram_gb < min_vram_gb:
            raise BudgetExceededError(
                f"Accelerator {acc} ({spec.vram_gb} GB VRAM) does not meet required minimum {min_vram_gb} GB VRAM.",
                details={
                    "accelerator": acc,
                    "vram_gb": spec.vram_gb,
                    "min_vram_gb": min_vram_gb,
                },
            )
        if require_bf16 and not spec.supports_bf16:
            raise BudgetExceededError(
                f"Accelerator {acc} does not support native BF16 required by this workload.",
                details={
                    "accelerator": acc,
                    "require_bf16": True,
                    "supports_bf16": False,
                },
            )

        rate = spec.rate_per_hour
        min_launch_cu = round(rate, 4)

        settings = await self.repos.settings.get_all(conn=conn)
        self.last_settings = settings
        daily_cap = settings.get("daily_cu_cap")
        session_cap = settings.get("session_cu_cap")
        session_cap_f = float(session_cap) if session_cap is not None else None
        daily_cap_f = float(daily_cap) if daily_cap is not None else None

        # Reconcile any intervening expenditure recorded after provider's balance observation timestamp (P0-04!)
        intervening_spend = 0.0
        if balance_observed_at is not None:
            intervening_spend = await self.repos.cu_snapshots.sum_spend_after(
                int(balance_observed_at), provider_scope=self.provider_scope, conn=conn
            )
        effective_balance = round(raw_balance - intervening_spend, 4)
        if effective_balance <= 0.0:
            raise BudgetExceededError(
                f"Insufficient live CU balance ({effective_balance:.2f} CU after reconciling {intervening_spend:.4f} CU spend) to launch {acc}.",
                details={
                    "balance": round(raw_balance, 4),
                    "intervening_spend": round(intervening_spend, 4),
                    "effective_balance": effective_balance,
                    "accelerator": acc,
                },
            )

        daily_used = await self.repos.sessions.sum_daily_cu_used(
            utc_midnight_ms(), provider_scope=self.provider_scope, conn=conn
        )
        active_reserved = await self.repos.sessions.sum_active_reserved_cu(
            exclude_session_id=exclude_session_id,
            provider_scope=self.provider_scope,
            default_session_cap=session_cap_f,
            conn=conn,
        )
        committed_daily = round(daily_used + active_reserved, 4)
        available_balance = round(effective_balance - active_reserved, 4)
        remaining_daily = (
            round(daily_cap_f - committed_daily, 4) if daily_cap_f is not None else None
        )

        stored_cu_cap: float | None = None

        if requested_cu_cap is not None:
            # 1a. Explicit session CU cap: MUST be backed by BOTH available balance AND remaining daily cap!
            req_cap = round(float(requested_cu_cap), 4)
            if req_cap <= 0:
                raise BudgetExceededError(
                    "Requested session CU cap must be greater than 0.",
                    details={"requested_cu_cap": req_cap},
                )
            if req_cap < round(rate * 0.25, 4):
                raise BudgetExceededError(
                    f"Requested session cap ({req_cap:.2f} CU) is too small for {acc} ({rate:.2f} CU/hr).",
                    details={
                        "accelerator": acc,
                        "rate_per_hour": rate,
                        "requested_cu_cap": req_cap,
                    },
                )
            if session_cap_f is not None and req_cap > session_cap_f:
                raise BudgetExceededError(
                    f"Requested CU cap ({req_cap:.2f}) exceeds configured session cap ({session_cap_f:.2f}).",
                    details={
                        "requested_cu_cap": req_cap,
                        "session_cap": session_cap_f,
                    },
                )
            if available_balance < req_cap:
                raise BudgetExceededError(
                    f"Insufficient available CU balance ({max(0.0, available_balance):.2f} CU free of "
                    f"{balance:.2f} CU, {active_reserved:.2f} CU reserved) for requested {req_cap:.2f} CU grant on {acc}.",
                    details={
                        "balance": round(balance, 4),
                        "active_reserved": active_reserved,
                        "available_balance": available_balance,
                        "required_cu": req_cap,
                        "accelerator": acc,
                    },
                )
            if remaining_daily is not None and remaining_daily < req_cap:
                raise BudgetExceededError(
                    f"Requested session cap ({req_cap:.2f} CU) exceeds remaining daily budget "
                    f"({max(0.0, remaining_daily):.2f} CU; used {daily_used:.2f} + reserved {active_reserved:.2f} / cap {daily_cap_f:.2f}).",
                    details={
                        "requested_cu_cap": req_cap,
                        "remaining_daily": remaining_daily,
                        "daily_cap": daily_cap_f,
                        "daily_used": daily_used,
                        "active_reserved": active_reserved,
                    },
                )
            stored_cu_cap = req_cap
        elif session_cap_f is not None:
            # 1b. Implicit global session cap: materialize effective grant so competing sessions
            # cannot over-commit global session_cap against daily_cu_cap OR available balance!
            if session_cap_f <= 0 or session_cap_f < min_launch_cu:
                raise BudgetExceededError(
                    f"Configured session CU cap ({session_cap_f:.2f} CU) is below 1h burn rate for {acc} ({rate:.2f} CU/hr).",
                    details={
                        "session_cap": session_cap_f,
                        "rate_per_hour": rate,
                        "accelerator": acc,
                    },
                )
            if available_balance < min_launch_cu:
                raise BudgetExceededError(
                    f"Insufficient available CU balance ({max(0.0, available_balance):.2f} CU free of "
                    f"{balance:.2f} CU, {active_reserved:.2f} CU reserved) to launch {acc} "
                    f"(requires {min_launch_cu:.2f} CU).",
                    details={
                        "balance": round(balance, 4),
                        "active_reserved": active_reserved,
                        "available_balance": available_balance,
                        "required_cu": min_launch_cu,
                        "accelerator": acc,
                    },
                )
            effective_grant = round(min(session_cap_f, available_balance), 4)
            if remaining_daily is not None and remaining_daily < effective_grant:
                raise BudgetExceededError(
                    f"Daily CU cap exceeded: remaining {max(0.0, remaining_daily):.2f} CU "
                    f"(used {daily_used:.2f} + active reserved {active_reserved:.2f} / cap {daily_cap_f:.2f}) "
                    f"cannot cover {effective_grant:.2f} CU session grant for {acc}.",
                    details={
                        "daily_cap": daily_cap_f,
                        "daily_used": daily_used,
                        "active_reserved": active_reserved,
                        "remaining_daily": remaining_daily,
                        "required_cu": effective_grant,
                        "accelerator": acc,
                    },
                )
            stored_cu_cap = effective_grant
        else:
            # 1c. Truly unlimited session (session_cu_cap is None): requires 1h burn floor against
            # balance & daily cap, and retains rolling 1h reservation in sum_active_reserved_cu().
            if available_balance < min_launch_cu:
                raise BudgetExceededError(
                    f"Insufficient available CU balance ({max(0.0, available_balance):.2f} CU free of "
                    f"{balance:.2f} CU, {active_reserved:.2f} CU reserved) to launch {acc} "
                    f"(requires {min_launch_cu:.2f} CU).",
                    details={
                        "balance": round(balance, 4),
                        "active_reserved": active_reserved,
                        "available_balance": available_balance,
                        "required_cu": min_launch_cu,
                        "accelerator": acc,
                    },
                )
            if remaining_daily is not None and remaining_daily < min_launch_cu:
                raise BudgetExceededError(
                    f"Daily CU cap exceeded: remaining {max(0.0, remaining_daily):.2f} CU "
                    f"(used {daily_used:.2f} + active reserved {active_reserved:.2f} / cap {daily_cap_f:.2f}) "
                    f"cannot launch {acc}.",
                    details={
                        "daily_cap": daily_cap_f,
                        "daily_used": daily_used,
                        "active_reserved": active_reserved,
                        "remaining_daily": remaining_daily,
                        "accelerator": acc,
                    },
                )
            stored_cu_cap = None

        return {
            "accelerator": acc,
            "rate_per_hour": rate,
            "effective_cu_cap": stored_cu_cap,
            "daily_used": daily_used,
            "active_reserved": active_reserved,
            "daily_cap": daily_cap_f,
            "session_cap": session_cap_f,
        }

    def _idem_storage_key(self, request_key: str) -> str:
        return f"_idem_start:{self.provider_scope}:{request_key}"

    async def lookup_idempotent_session(
        self,
        *,
        request_key: str,
        owner: str,
        fingerprint: str,
        conn: Any = None,
    ) -> dict[str, Any] | None:
        """Validate scope + owner + full fingerprint for an existing Idempotency-Key; raise 409 on conflict/resolved."""
        record = await self.repos.settings.get_value(
            self._idem_storage_key(request_key), None, conn=conn
        )
        session: dict[str, Any] | None = None
        if isinstance(record, dict) and record.get("session_id"):
            if (
                record.get("provider_scope", self.provider_scope) != self.provider_scope
                or record.get("owner") != owner
                or record.get("fingerprint") != fingerprint
            ):
                raise ProviderError(
                    f"Idempotency-Key '{request_key}' was already used with a different owner or request parameters.",
                    code="idempotency_conflict",
                    status_code=409,
                    retryable=False,
                    details={"request_key": request_key},
                )
            session = await self.repos.sessions.get(
                str(record["session_id"]), provider_scope=self.provider_scope, conn=conn
            )
        else:
            session = await self.repos.sessions.get_by_request_key(
                request_key, provider_scope=self.provider_scope, conn=conn
            )
            if session is not None:
                stored_fp = session.get("request_fingerprint")
                if session.get("owner") != owner or (stored_fp and stored_fp != fingerprint):
                    raise ProviderError(
                        f"Idempotency-Key '{request_key}' was already used with different owner or parameters.",
                        code="idempotency_conflict",
                        status_code=409,
                        retryable=False,
                        details={"request_key": request_key},
                    )

        if session is None:
            return None

        if session["status"] not in {"STARTING", "RUNNING"}:
            raise ProviderError(
                f"Idempotency-Key '{request_key}' already resolved with status '{session['status']}'. "
                "Use a new Idempotency-Key for a fresh launch.",
                code="idempotency_conflict",
                status_code=409,
                retryable=False,
                details={
                    "session_id": session["id"],
                    "status": session["status"],
                    "error": session.get("error"),
                    "stop_reason": session.get("stop_reason"),
                },
            )
        return session

    async def reserve_session_atomically(
        self,
        *,
        name: str,
        accelerator: str,
        high_mem: bool,
        owner: str,
        balance: float,
        balance_observed_at: int | None = None,
        requested_cu_cap: float | None = None,
        min_vram_gb: int = 0,
        require_bf16: bool = False,
        auto_fallback: bool | None = None,
        fallback_chain: list[str] | None = None,
        shared_worker: bool = False,
        allow_scheduler: bool = False,
        request_key: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Atomically check idempotency, active-session compatibility & budget, and reserve a STARTING row."""
        acc = accelerator.upper()
        if acc not in GPU_BY_ID:
            raise ConfigError(f"Unsupported accelerator: {accelerator}")
        spec = GPU_BY_ID[acc]

        async with self.db.transaction(immediate=True) as conn:
            # Resolve effective fallback defaults inside transaction before fingerprinting (P1-10!)
            cur_settings = await self.repos.settings.get_all(conn=conn)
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
                    for x in cur_settings.get("fallback_chain", ["G4", "A100", "L4", "T4"])
                ]
            )
            fingerprint = make_start_fingerprint(
                owner=owner,
                session_name=name,
                accelerator=acc,
                high_mem=high_mem,
                cu_cap=requested_cu_cap,
                min_vram_gb=min_vram_gb,
                require_bf16=require_bf16,
                auto_fallback=eff_auto_fallback,
                fallback_chain=eff_fallback_chain,
                shared_worker=shared_worker,
                allow_scheduler=allow_scheduler,
            )

            # 1. Atomic Idempotency-Key validation (bound to scope + owner + complete resolved fingerprint!)
            if request_key:
                existing = await self.lookup_idempotent_session(
                    request_key=request_key,
                    owner=owner,
                    fingerprint=fingerprint,
                    conn=conn,
                )
                if existing is not None:
                    return existing, True

            # 2. Check existing active managed session with the same name
            active_same = await self.repos.sessions.get_active_by_name(
                name, provider_scope=self.provider_scope, include_external=False, conn=conn
            )
            if active_same is not None:
                if active_same["status"] in {"STOPPING", "CLEANUP_PENDING"}:
                    raise ProviderError(
                        f"Session '{name}' is currently '{active_same['status']}' and cannot be reused yet.",
                        code="session_conflict",
                        status_code=409,
                        retryable=False,
                        details={"session_id": active_same["id"], "status": active_same["status"]},
                    )

                if active_same.get("owner") != owner:
                    raise ProviderError(
                        f"Active session '{name}' belongs to another owner. Use a distinct session_name.",
                        code="session_conflict",
                        status_code=409,
                        retryable=False,
                        details={"session_id": active_same["id"]},
                    )

                active_spec = GPU_BY_ID.get(active_same["accelerator"].upper(), spec)
                same_acc = active_same["accelerator"].upper() == acc
                same_high_mem = bool(active_same["high_mem"]) == bool(high_mem)
                same_shared = bool(active_same.get("shared_worker", False)) == bool(shared_worker)
                same_allow_sched = bool(active_same.get("allow_scheduler", False)) == bool(
                    allow_scheduler
                )
                existing_cap = active_same.get("cu_cap")
                cap_tighter = requested_cu_cap is not None and (
                    existing_cap is None or float(requested_cu_cap) < float(existing_cap)
                )
                vram_insufficient = min_vram_gb > 0 and active_spec.vram_gb < min_vram_gb
                bf16_insufficient = require_bf16 and not active_spec.supports_bf16
                if (
                    not same_acc
                    or not same_high_mem
                    or not same_shared
                    or not same_allow_sched
                    or cap_tighter
                    or vram_insufficient
                    or bf16_insufficient
                ):
                    raise ProviderError(
                        f"Active session '{name}' already running on {active_same['accelerator']} "
                        f"with incompatible parameters (requested {acc}). Stop it or use a distinct session_name.",
                        code="session_conflict",
                        status_code=409,
                        retryable=False,
                        details={
                            "session_id": active_same["id"],
                            "active_accelerator": active_same["accelerator"],
                            "requested_accelerator": acc,
                        },
                    )

                if request_key:
                    await self.repos.settings.set_internal(
                        self._idem_storage_key(request_key),
                        {
                            "session_id": active_same["id"],
                            "provider_scope": self.provider_scope,
                            "owner": owner,
                            "fingerprint": fingerprint,
                        },
                        conn=conn,
                    )
                return active_same, True

            # 3. Validate capabilities + materialized balance/session/daily commitments atomically
            check = await self.check_accelerator_affordability(
                accelerator=acc,
                balance=balance,
                balance_observed_at=balance_observed_at,
                requested_cu_cap=requested_cu_cap,
                min_vram_gb=min_vram_gb,
                require_bf16=require_bf16,
                conn=conn,
            )

            # 4. Insert STARTING reservation row + scoped idempotency record in same BEGIN IMMEDIATE txn
            ts = now_ms()
            session = await self.repos.sessions.create(
                {
                    "owner": owner,
                    "provider_scope": self.provider_scope,
                    "name": name,
                    "accelerator": acc,
                    "high_mem": high_mem,
                    "min_vram_gb": int(min_vram_gb or 0),
                    "require_bf16": bool(require_bf16),
                    "shared_worker": bool(shared_worker),
                    "allow_scheduler": bool(allow_scheduler),
                    "status": "STARTING",
                    "created_at": ts,
                    "last_activity_at": ts,
                    "last_accounted_at": ts,
                    "vram_total_mb": float(spec.vram_gb * 1024),
                    "cu_used": 0.0,
                    "cu_cap": check["effective_cu_cap"],
                    "rate_per_hour": spec.rate_per_hour,
                    "request_key": f"{self.provider_scope}:{request_key}" if request_key else None,
                    "request_fingerprint": fingerprint,
                },
                conn=conn,
            )
            if request_key:
                await self.repos.settings.set_internal(
                    self._idem_storage_key(request_key),
                    {
                        "session_id": session["id"],
                        "provider_scope": self.provider_scope,
                        "owner": owner,
                        "fingerprint": fingerprint,
                    },
                    conn=conn,
                )
            return session, False

    async def atomic_reprice_session(
        self,
        *,
        session_id: str,
        new_accelerator: str,
        balance: float,
        balance_observed_at: int | None = None,
        requested_cu_cap: float | None = None,
        min_vram_gb: int = 0,
        require_bf16: bool = False,
    ) -> dict[str, Any]:
        """Atomically verify live balance + intervening spend & reprice a STARTING session to a fallback candidate."""
        acc = new_accelerator.upper()
        if acc not in GPU_BY_ID:
            raise ConfigError(f"Unsupported fallback accelerator: {new_accelerator}")
        spec = GPU_BY_ID[acc]

        async with self.db.transaction(immediate=True) as conn:
            current = await self.repos.sessions.get(
                session_id, provider_scope=self.provider_scope, conn=conn
            )
            if current is None or current["status"] != "STARTING":
                raise ProviderError(
                    f"Session '{session_id}' is no longer STARTING (status={current['status'] if current else 'missing'}).",
                    code="session_stopped_during_start",
                    status_code=409,
                    retryable=False,
                )

            check = await self.check_accelerator_affordability(
                accelerator=acc,
                balance=balance,
                balance_observed_at=balance_observed_at,
                requested_cu_cap=requested_cu_cap,
                exclude_session_id=session_id,
                min_vram_gb=min_vram_gb,
                require_bf16=require_bf16,
                conn=conn,
            )

            updated = await self.repos.sessions.update(
                session_id,
                {
                    "accelerator": acc,
                    "rate_per_hour": spec.rate_per_hour,
                    "vram_total_mb": float(spec.vram_gb * 1024),
                    "cu_cap": check["effective_cu_cap"],
                },
                expected_status="STARTING",
                conn=conn,
            )
            if updated is None:
                raise ProviderError(
                    f"Session '{session_id}' transitioned out of STARTING during fallback reprice.",
                    code="session_stopped_during_start",
                    status_code=409,
                    retryable=False,
                )
            return updated
