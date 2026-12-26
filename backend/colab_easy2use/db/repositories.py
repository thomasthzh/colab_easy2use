"""Typed SQLite repositories for all 6 canonical colab_easy2use tables with full scope & owner isolation."""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from collections.abc import Sequence
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP
from typing import Any

import aiosqlite

from ..auth.base import (
    MICRO_CU_SCALE,
    ComputePolicyProjection,
    PolicyProjectionDecision,
    QuotaProfile,
    build_frozen_quota_profile,
    canonical_policy_payload_hash,
    evaluate_policy_projection_transition,
)
from ..config import GPU_BY_ID
from ..observability.redact import DEFAULT_LOG_RING_BYTES, redact_log_tail, redact_sensitive
from .database import Database


def now_ms() -> int:
    return int(time.time() * 1000)


def _round_cu(value: float | None) -> float:
    return round(float(value or 0.0), 4)


def _round_cu_internal(value: float | None) -> float:
    """High-precision internal CU accumulator to avoid cumulative per-probe rounding drift."""
    return round(float(value or 0.0), 6)


def _cu_to_uc(value: float | int | Decimal) -> int:
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    return int((dec * Decimal(MICRO_CU_SCALE)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def normalize_default_session_name(owner: str, name: str | None) -> str:
    """Normalize blank or default multi-user session names to owner-scoped `u-{owner}-main`."""
    cleaned = (name or "").strip()
    owner_clean = (owner or "local").strip() or "local"
    if owner_clean == "local":
        return cleaned or "main"
    if not cleaned or cleaned == "main":
        slug = _SAFE_NAME_RE.sub("-", owner_clean).strip("-").lower()[:28] or "user"
        return f"u-{slug}-main"
    return cleaned


class PreconditionRequiredError(Exception):
    """Raised when a mutating OCC endpoint omits expected_revision (HTTP 428)."""

    code: str = "precondition_required"
    status_code: int = 428

    def __init__(self, resource: str = "resource", message: str | None = None) -> None:
        super().__init__(
            message or f"expected_revision is required to modify {resource}"
        )
        self.resource = resource


class RevisionConflictError(Exception):
    """Raised when an optimistic concurrency revision check fails (HTTP 409)."""

    code: str = "revision_conflict"
    status_code: int = 409

    def __init__(
        self,
        expected: int,
        actual: int,
        *,
        current: dict[str, Any] | None = None,
        resource: str = "settings",
    ) -> None:
        super().__init__(f"{resource.capitalize()} revision conflict: expected {expected}, actual {actual}")
        self.expected = expected
        self.actual = actual
        self.current = current
        self.resource = resource


class DatasetConflictError(Exception):
    """Raised when an optimistic concurrency check fails during dataset update (HTTP 409)."""

    code: str = "dataset_conflict"
    status_code: int = 409

    def __init__(self, current: dict[str, Any], message: str | None = None) -> None:
        super().__init__(
            message or "Dataset was modified concurrently; refresh before saving"
        )
        self.current = current


class SessionsRepository:
    """CRUD & ledger queries for `sessions_ledger` (auto-scoped to `default_scope`)."""

    ACTIVE_STATUSES: tuple[str, ...] = ("STARTING", "RUNNING", "STOPPING", "CLEANUP_PENDING")
    BILLABLE_STATUSES: tuple[str, ...] = ("STARTING", "RUNNING", "STOPPING", "CLEANUP_PENDING")

    def __init__(self, db: Database, *, default_scope: str = "mock") -> None:
        self.db = db
        self.default_scope = default_scope

    def _scope(self, provider_scope: str | None) -> str:
        return self.default_scope if provider_scope is None else provider_scope

    @staticmethod
    def decode(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["high_mem"] = bool(out.get("high_mem", 0))
        out["require_bf16"] = bool(out.get("require_bf16", 0))
        out["external_unmanaged"] = bool(out.get("external_unmanaged", 0))
        out["shared_worker"] = bool(out.get("shared_worker", 0))
        out["allow_scheduler"] = bool(out.get("allow_scheduler", 0))
        out["drain_owned"] = bool(out.get("drain_owned", 0))
        out["min_vram_gb"] = int(out.get("min_vram_gb") or 0)
        out["probe_generation"] = int(out.get("probe_generation") or 0)
        raw_cu = float(out.get("cu_used") or 0.0)
        out["cu_used_exact"] = _round_cu_internal(raw_cu)
        out["cu_used"] = _round_cu(raw_cu)
        out["rate_per_hour"] = _round_cu(out.get("rate_per_hour", 0.0))
        if out.get("cu_cap") is not None:
            out["cu_cap"] = _round_cu(out["cu_cap"])
        out["allocation_phase"] = str(out.get("allocation_phase") or "IDENTIFIED")
        out["stop_buffer_uc"] = int(out.get("stop_buffer_uc") or 0)
        out["access_epoch"] = int(out.get("access_epoch") or 1)
        raw_recipes = out.get("active_recipes_json") or "[]"
        try:
            parsed = json.loads(raw_recipes)
            out["active_recipes"] = parsed if isinstance(parsed, list) else []
        except Exception:
            out["active_recipes"] = []
        return out

    async def get(
        self,
        session_id: str,
        *,
        provider_scope: str | None = None,
        all_scopes: bool = False,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any] | None:
        if all_scopes:
            sql = "SELECT * FROM sessions_ledger WHERE id = ?"
            params: tuple[Any, ...] = (session_id,)
        else:
            sql = "SELECT * FROM sessions_ledger WHERE id = ? AND provider_scope = ?"
            params = (session_id, self._scope(provider_scope))
        if conn is not None:
            async with conn.execute(sql, params) as cur:
                row = await cur.fetchone()
                return self.decode(dict(row) if row is not None else None)
        return self.decode(await self.db.fetchone(sql, params))

    async def get_by_request_key(
        self,
        request_key: str,
        *,
        owner: str | None = None,
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any] | None:
        scope = self._scope(provider_scope)
        if owner is not None:
            sql = "SELECT * FROM sessions_ledger WHERE request_key = ? AND provider_scope = ? AND owner = ?"
            params: tuple[Any, ...] = (request_key, scope, owner)
        else:
            sql = "SELECT * FROM sessions_ledger WHERE request_key = ? AND provider_scope = ?"
            params = (request_key, scope)
        if conn is not None:
            async with conn.execute(sql, params) as cur:
                row = await cur.fetchone()
                return self.decode(dict(row) if row is not None else None)
        return self.decode(await self.db.fetchone(sql, params))

    async def get_by_provider_id(
        self,
        provider_id: str,
        *,
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any] | None:
        scope = self._scope(provider_scope)
        sql = (
            "SELECT * FROM sessions_ledger WHERE provider_id = ? AND provider_scope = ? "
            "ORDER BY created_at DESC LIMIT 1"
        )
        params: tuple[Any, ...] = (provider_id, scope)
        if conn is not None:
            async with conn.execute(sql, params) as cur:
                row = await cur.fetchone()
                return self.decode(dict(row) if row is not None else None)
        return self.decode(await self.db.fetchone(sql, params))

    async def get_active_by_name(
        self,
        name: str,
        *,
        owner: str | None = None,
        provider_scope: str | None = None,
        include_external: bool = False,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any] | None:
        scope = self._scope(provider_scope)
        placeholders = ",".join("?" for _ in self.ACTIVE_STATUSES)
        clauses = ["name = ?", "provider_scope = ?", f"status IN ({placeholders})"]
        params_list: list[Any] = [name, scope, *self.ACTIVE_STATUSES]
        if owner is not None:
            clauses.append("owner = ?")
            params_list.append(owner)
        if not include_external:
            clauses.append("COALESCE(external_unmanaged, 0) = 0")
        sql = (
            f"SELECT * FROM sessions_ledger "
            f"WHERE {' AND '.join(clauses)} "
            f"ORDER BY created_at DESC LIMIT 1"
        )
        if conn is not None:
            async with conn.execute(sql, params_list) as cur:
                row = await cur.fetchone()
                return self.decode(dict(row) if row is not None else None)
        return self.decode(await self.db.fetchone(sql, params_list))

    async def list_active(
        self,
        *,
        provider_scope: str | None = None,
        owner: str | None = None,
        include_external: bool = True,
        conn: aiosqlite.Connection | None = None,
    ) -> list[dict[str, Any]]:
        scope = self._scope(provider_scope)
        placeholders = ",".join("?" for _ in self.ACTIVE_STATUSES)
        clauses = ["provider_scope = ?", f"status IN ({placeholders})"]
        params: list[Any] = [scope, *self.ACTIVE_STATUSES]
        if owner is not None:
            clauses.append("owner = ?")
            params.append(owner)
        if not include_external:
            clauses.append("COALESCE(external_unmanaged, 0) = 0")
        sql = f"SELECT * FROM sessions_ledger WHERE {' AND '.join(clauses)} ORDER BY created_at DESC"
        if conn is not None:
            async with conn.execute(sql, params) as cur:
                rows = [dict(r) for r in await cur.fetchall()]
        else:
            rows = await self.db.fetchall(sql, params)
        return [self.decode(r) for r in rows if r is not None]  # type: ignore[misc]

    async def list_running(
        self,
        *,
        provider_scope: str | None = None,
        owner: str | None = None,
        include_external: bool = False,
    ) -> list[dict[str, Any]]:
        scope = self._scope(provider_scope)
        clauses = ["status = 'RUNNING'", "provider_scope = ?"]
        params: list[Any] = [scope]
        if owner is not None:
            clauses.append("owner = ?")
            params.append(owner)
        if not include_external:
            clauses.append("COALESCE(external_unmanaged, 0) = 0")
        sql = f"SELECT * FROM sessions_ledger WHERE {' AND '.join(clauses)} ORDER BY created_at DESC"
        rows = await self.db.fetchall(sql, params)
        return [self.decode(r) for r in rows if r is not None]  # type: ignore[misc]

    async def list_cleanup_pending(
        self, *, provider_scope: str | None = None
    ) -> list[dict[str, Any]]:
        """List managed sessions stuck in STOPPING or CLEANUP_PENDING awaiting confirmed teardown."""
        scope = self._scope(provider_scope)
        rows = await self.db.fetchall(
            """
            SELECT * FROM sessions_ledger
            WHERE provider_scope = ?
              AND status IN ('STOPPING', 'CLEANUP_PENDING')
              AND COALESCE(external_unmanaged, 0) = 0
            ORDER BY created_at ASC
            """,
            (scope,),
        )
        return [self.decode(r) for r in rows if r is not None]  # type: ignore[misc]

    async def list_recent(
        self,
        limit: int = 50,
        *,
        provider_scope: str | None = None,
        owner: str | None = None,
    ) -> list[dict[str, Any]]:
        scope = self._scope(provider_scope)
        if owner is not None:
            rows = await self.db.fetchall(
                "SELECT * FROM sessions_ledger WHERE provider_scope = ? AND owner = ? ORDER BY created_at DESC LIMIT ?",
                (scope, owner, limit),
            )
        else:
            rows = await self.db.fetchall(
                "SELECT * FROM sessions_ledger WHERE provider_scope = ? ORDER BY created_at DESC LIMIT ?",
                (scope, limit),
            )
        return [self.decode(r) for r in rows if r is not None]  # type: ignore[misc]

    async def create(
        self, data: dict[str, Any], *, conn: aiosqlite.Connection | None = None
    ) -> dict[str, Any]:
        ts = int(data.get("created_at") or now_ms())
        session_id = str(data.get("id") or f"sess_{uuid.uuid4().hex[:12]}")
        active_recipes = data.get("active_recipes", [])
        active_recipes_json = (
            data["active_recipes_json"]
            if "active_recipes_json" in data
            else json.dumps(active_recipes)
        )
        default_phase = (
            "IDENTIFIED"
            if data.get("provider_id")
            else ("RESERVED" if str(data.get("status") or "STARTING") == "STARTING" else "IDENTIFIED")
        )
        values = (
            session_id,
            data.get("provider_id"),
            str(data.get("provider_scope") or self.default_scope),
            str(data.get("owner") or "local"),
            data.get("billing_owner"),
            str(data.get("name") or "main"),
            str(data["accelerator"]),
            1 if data.get("high_mem") else 0,
            int(data.get("min_vram_gb") or 0),
            1 if data.get("require_bf16") else 0,
            str(data.get("status") or "STARTING"),
            str(data.get("allocation_phase") or default_phase),
            ts,
            data.get("started_at"),
            data.get("stopped_at"),
            data.get("stop_decided_at_ms"),
            data.get("stop_requested_at_ms"),
            data.get("release_verified_at_ms"),
            data.get("last_activity_at", ts),
            data.get("last_gpu_busy_at"),
            data.get("last_probe_at"),
            data.get("last_accounted_at"),
            data.get("idle_reset_at"),
            int(data.get("probe_generation") or 0),
            1 if data.get("external_unmanaged") else 0,
            1 if data.get("shared_worker") else 0,
            1 if data.get("allow_scheduler") else 0,
            1 if data.get("drain_owned") else 0,
            data.get("gpu_util"),
            data.get("vram_used_mb"),
            data.get("vram_total_mb"),
            data.get("temp_c"),
            data.get("power_w"),
            data.get("idle_since"),
            _round_cu_internal(data.get("cu_used", 0.0)),
            _round_cu(data["cu_cap"]) if data.get("cu_cap") is not None else None,
            max(0, int(data.get("stop_buffer_uc") or 0)),
            _round_cu(data.get("rate_per_hour", 0.0)),
            data.get("stop_reason"),
            data.get("request_key"),
            data.get("request_fingerprint"),
            max(1, int(data.get("access_epoch") or 1)),
            data.get("quota_revision"),
            data.get("quota_snapshot_json"),
            int(data.get("revision") or 1),
            data.get("error"),
            active_recipes_json,
        )
        sql = """
            INSERT INTO sessions_ledger (
                id, provider_id, provider_scope, owner, billing_owner, name, accelerator, high_mem,
                min_vram_gb, require_bf16, status, allocation_phase, created_at, started_at, stopped_at,
                stop_decided_at_ms, stop_requested_at_ms, release_verified_at_ms,
                last_activity_at, last_gpu_busy_at, last_probe_at, last_accounted_at,
                idle_reset_at, probe_generation, external_unmanaged, shared_worker,
                allow_scheduler, drain_owned, gpu_util, vram_used_mb, vram_total_mb, temp_c, power_w,
                idle_since, cu_used, cu_cap, stop_buffer_uc, rate_per_hour, stop_reason, request_key,
                request_fingerprint, access_epoch, quota_revision, quota_snapshot_json,
                revision, error, active_recipes_json
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
        """
        if conn is not None:
            await conn.execute(sql, values)
        else:
            await self.db.execute_write(sql, values)

        row_dict = {
            "id": values[0],
            "provider_id": values[1],
            "provider_scope": values[2],
            "owner": values[3],
            "billing_owner": values[4],
            "name": values[5],
            "accelerator": values[6],
            "high_mem": values[7],
            "min_vram_gb": values[8],
            "require_bf16": values[9],
            "status": values[10],
            "allocation_phase": values[11],
            "created_at": values[12],
            "started_at": values[13],
            "stopped_at": values[14],
            "stop_decided_at_ms": values[15],
            "stop_requested_at_ms": values[16],
            "release_verified_at_ms": values[17],
            "last_activity_at": values[18],
            "last_gpu_busy_at": values[19],
            "last_probe_at": values[20],
            "last_accounted_at": values[21],
            "idle_reset_at": values[22],
            "probe_generation": values[23],
            "external_unmanaged": values[24],
            "shared_worker": values[25],
            "allow_scheduler": values[26],
            "drain_owned": values[27],
            "gpu_util": values[28],
            "vram_used_mb": values[29],
            "vram_total_mb": values[30],
            "temp_c": values[31],
            "power_w": values[32],
            "idle_since": values[33],
            "cu_used": values[34],
            "cu_cap": values[35],
            "stop_buffer_uc": values[36],
            "rate_per_hour": values[37],
            "stop_reason": values[38],
            "request_key": values[39],
            "request_fingerprint": values[40],
            "access_epoch": values[41],
            "quota_revision": values[42],
            "quota_snapshot_json": values[43],
            "revision": values[44],
            "error": values[45],
            "active_recipes_json": values[46],
        }
        created = self.decode(row_dict)
        assert created is not None
        return created

    async def update(
        self,
        session_id: str,
        fields: dict[str, Any],
        *,
        expected_status: str | Sequence[str] | None = None,
        provider_scope: str | None = None,
        all_scopes: bool = False,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any] | None:
        if not fields:
            return await self.get(session_id, all_scopes=True, conn=conn)

        allowed = {
            "provider_id",
            "provider_scope",
            "owner",
            "billing_owner",
            "name",
            "accelerator",
            "high_mem",
            "min_vram_gb",
            "require_bf16",
            "status",
            "allocation_phase",
            "created_at",
            "started_at",
            "stopped_at",
            "stop_decided_at_ms",
            "stop_requested_at_ms",
            "release_verified_at_ms",
            "last_activity_at",
            "last_gpu_busy_at",
            "last_probe_at",
            "last_accounted_at",
            "idle_reset_at",
            "probe_generation",
            "external_unmanaged",
            "shared_worker",
            "allow_scheduler",
            "drain_owned",
            "gpu_util",
            "vram_used_mb",
            "vram_total_mb",
            "temp_c",
            "power_w",
            "idle_since",
            "cu_used",
            "cu_cap",
            "stop_buffer_uc",
            "rate_per_hour",
            "stop_reason",
            "request_fingerprint",
            "access_epoch",
            "quota_revision",
            "quota_snapshot_json",
            "error",
            "active_recipes_json",
        }
        payload = dict(fields)
        if "active_recipes" in payload:
            payload["active_recipes_json"] = json.dumps(payload.pop("active_recipes"))
        for bool_col in (
            "high_mem",
            "require_bf16",
            "external_unmanaged",
            "shared_worker",
            "allow_scheduler",
            "drain_owned",
        ):
            if bool_col in payload:
                payload[bool_col] = 1 if payload[bool_col] else 0
        if "cu_used" in payload and payload["cu_used"] is not None:
            payload["cu_used"] = _round_cu_internal(payload["cu_used"])
        if "rate_per_hour" in payload and payload["rate_per_hour"] is not None:
            payload["rate_per_hour"] = _round_cu(payload["rate_per_hour"])
        if "cu_cap" in payload and payload["cu_cap"] is not None:
            payload["cu_cap"] = _round_cu(payload["cu_cap"])

        assignments: list[str] = []
        params: list[Any] = []
        for k, v in payload.items():
            if k in allowed:
                assignments.append(f"{k} = ?")
                params.append(v)

        if not assignments:
            return await self.get(
                session_id, provider_scope=provider_scope, all_scopes=all_scopes, conn=conn
            )

        assignments.append("revision = revision + 1")
        where_clauses = ["id = ?"]
        params.append(session_id)
        if not all_scopes:
            where_clauses.append("provider_scope = ?")
            params.append(self._scope(provider_scope))

        if expected_status is not None:
            if isinstance(expected_status, str):
                where_clauses.append("status = ?")
                params.append(expected_status)
            else:
                statuses = tuple(expected_status)
                placeholders = ",".join("?" for _ in statuses)
                where_clauses.append(f"status IN ({placeholders})")
                params.extend(statuses)

        sql = f"UPDATE sessions_ledger SET {', '.join(assignments)} WHERE {' AND '.join(where_clauses)}"
        if conn is not None:
            cur = await conn.execute(sql, params)
            if cur.rowcount == 0:
                return None
            return await self.get(
                session_id, provider_scope=provider_scope, all_scopes=all_scopes, conn=conn
            )

        async with self.db.transaction(immediate=True) as tx_conn:
            cur = await tx_conn.execute(sql, params)
            if cur.rowcount == 0:
                return None
            return await self.get(
                session_id, provider_scope=provider_scope, all_scopes=all_scopes, conn=tx_conn
            )

    async def invalidate_telemetry_atomic(
        self,
        session_id: str,
        ts: int,
        *,
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> bool:
        """Atomically clear all sensor fields & bump probe_generation in SQL (zero read-modify-write race)."""
        scope = self._scope(provider_scope)
        sql = """
            UPDATE sessions_ledger
            SET gpu_util = NULL,
                vram_used_mb = NULL,
                temp_c = NULL,
                power_w = NULL,
                last_probe_at = NULL,
                idle_since = NULL,
                idle_reset_at = MAX(COALESCE(idle_reset_at, 0), ?),
                probe_generation = COALESCE(probe_generation, 0) + 1,
                revision = revision + 1
            WHERE id = ? AND provider_scope = ? AND status = 'RUNNING'
        """
        if conn is not None:
            cur = await conn.execute(sql, (ts, session_id, scope))
            return cur.rowcount > 0
        async with self.db.transaction(immediate=True) as tx_conn:
            cur = await tx_conn.execute(sql, (ts, session_id, scope))
            return cur.rowcount > 0

    async def touch_activity_monotonic(
        self,
        session_id: str,
        ts: int,
        *,
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> None:
        """Monotonically advance `last_activity_at = MAX(last_activity_at, ts)` without regressive overwrites."""
        scope = self._scope(provider_scope)
        sql = """
            UPDATE sessions_ledger
            SET last_activity_at = MAX(COALESCE(last_activity_at, 0), ?),
                idle_since = CASE WHEN ? >= COALESCE(last_activity_at, 0) THEN NULL ELSE idle_since END,
                revision = revision + 1
            WHERE id = ? AND provider_scope = ? AND status = 'RUNNING' AND COALESCE(external_unmanaged, 0) = 0
        """
        if conn is not None:
            await conn.execute(sql, (ts, ts, session_id, scope))
        else:
            await self.db.execute_write(sql, (ts, ts, session_id, scope))

    async def sum_daily_cu_used(
        self,
        since_ms: int,
        *,
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> float:
        """Compute CU consumed overlapping the current UTC day [since_ms, now] within provider_scope."""
        scope = self._scope(provider_scope)

        # 1. Per-session accrued deltas recorded today in cu_snapshots (single-source elapsed accruals)
        snap_sql = """
            SELECT
                c.session_id AS session_id,
                COALESCE(SUM(CASE WHEN c.delta < 0 THEN -c.delta ELSE 0.0 END), 0.0) AS today_delta
            FROM cu_snapshots c
            LEFT JOIN sessions_ledger s ON s.id = c.session_id
            WHERE c.sampled_at >= ?
              AND c.provider_scope = ?
              AND c.source IN ('accrual', 'session_stop')
              AND (s.id IS NULL OR COALESCE(s.external_unmanaged, 0) = 0)
            GROUP BY c.session_id
        """
        if conn is not None:
            async with conn.execute(snap_sql, (since_ms, scope)) as cur:
                snap_rows = [dict(r) for r in await cur.fetchall()]
        else:
            snap_rows = await self.db.fetchall(snap_sql, (since_ms, scope))

        snapped_by_sess: dict[str | None, float] = {}
        for r in snap_rows:
            snapped_by_sess[r["session_id"]] = _round_cu_internal(r["today_delta"])

        # 2. Managed sessions overlapping today
        sess_sql = """
            SELECT id, created_at, started_at, stopped_at, last_accounted_at, last_probe_at, cu_used
            FROM sessions_ledger
            WHERE provider_scope = ?
              AND COALESCE(external_unmanaged, 0) = 0
              AND (
                created_at >= ?
                OR COALESCE(last_accounted_at, last_probe_at, stopped_at, 0) >= ?
                OR status IN ('STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING')
              )
        """
        sess_params = (scope, since_ms, since_ms)
        if conn is not None:
            async with conn.execute(sess_sql, sess_params) as cur:
                sess_rows = [dict(r) for r in await cur.fetchall()]
        else:
            sess_rows = await self.db.fetchall(sess_sql, sess_params)

        total = float(snapped_by_sess.pop(None, 0.0))
        seen_ids: set[str] = set()
        for r in sess_rows:
            sid = str(r["id"])
            seen_ids.add(sid)
            snapped = snapped_by_sess.get(sid, 0.0)
            cu_used = float(r["cu_used"] or 0.0)
            created_at = int(r["created_at"] or 0)
            if created_at >= since_ms:
                total += max(snapped, cu_used)
            elif snapped > 0.0:
                total += snapped
            elif cu_used > 0.0:
                start_ts = int(r["started_at"] or created_at)
                end_ts = int(
                    r["last_accounted_at"] or r["last_probe_at"] or r["stopped_at"] or now_ms()
                )
                if end_ts > since_ms:
                    total_span = max(1, end_ts - start_ts)
                    today_span = max(0, end_ts - max(start_ts, since_ms))
                    total += cu_used * (today_span / total_span)

        for sid, val in snapped_by_sess.items():
            if sid is not None and sid not in seen_ids:
                total += val

        return _round_cu(total)

    async def sum_active_reserved_cu(
        self,
        *,
        exclude_session_id: str | None = None,
        provider_scope: str | None = None,
        default_session_cap: float | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> float:
        """Reserved CU commitments across ALL managed billable sessions (STARTING|RUNNING|STOPPING|CLEANUP_PENDING).

        - Explicit/materialized `cu_cap`: remaining authorized exposure `MAX(0, cu_cap - cu_used)`.
        - Implicit global `default_session_cap` when `cu_cap IS NULL`: `MAX(0, MAX(rate_per_hour, default_session_cap) - cu_used)`.
        - Truly unlimited sessions (`cu_cap IS NULL` and `default_session_cap is None`): rolling 1-hour floor `MAX(rate_per_hour, 0)` even after `cu_used >= rate_per_hour`!
        """
        scope = self._scope(provider_scope)
        clauses = [
            "provider_scope = ?",
            "status IN ('STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING')",
            "COALESCE(external_unmanaged, 0) = 0",
        ]
        params: list[Any] = [scope]
        if exclude_session_id is not None:
            clauses.append("id != ?")
            params.append(exclude_session_id)

        if default_session_cap is not None:
            sql = f"""
                SELECT COALESCE(
                    SUM(
                        CASE
                            WHEN cu_cap IS NOT NULL THEN MAX(0.0, cu_cap - cu_used)
                            ELSE MAX(0.0, MAX(rate_per_hour, ?) - cu_used)
                        END
                    ),
                    0.0
                ) AS reserved
                FROM sessions_ledger
                WHERE {' AND '.join(clauses)}
            """
            full_params: list[Any] = [float(default_session_cap), *params]
        else:
            sql = f"""
                SELECT COALESCE(
                    SUM(
                        CASE
                            WHEN cu_cap IS NOT NULL THEN MAX(0.0, cu_cap - cu_used)
                            ELSE MAX(rate_per_hour, 0.0)
                        END
                    ),
                    0.0
                ) AS reserved
                FROM sessions_ledger
                WHERE {' AND '.join(clauses)}
            """
            full_params = params

        if conn is not None:
            async with conn.execute(sql, full_params) as cur:
                row = await cur.fetchone()
                return _round_cu(row["reserved"] if row else 0.0)
        row = await self.db.fetchone(sql, full_params)
        return _round_cu(row["reserved"] if row else 0.0)

    async def touch_activity_coalesced(
        self,
        session_id: str,
        ts: int,
        *,
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> None:
        """Update last_activity_at monotonically WITHOUT bumping revision (Blueprint §6.3)."""
        scope = self._scope(provider_scope)
        sql = """
            UPDATE sessions_ledger
            SET last_activity_at = CASE
                    WHEN last_activity_at IS NULL OR last_activity_at < ? THEN ?
                    ELSE last_activity_at
                END
            WHERE id = ? AND provider_scope = ?
        """
        if conn is not None:
            await conn.execute(sql, (ts, ts, session_id, scope))
        else:
            await self.db.execute_write(sql, (ts, ts, session_id, scope))

    async def count_active_managed(
        self,
        *,
        owner: str | None = None,
        exclude_session_id: str | None = None,
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> int:
        scope = self._scope(provider_scope)
        clauses = [
            "provider_scope = ?",
            "status IN ('STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING')",
            "COALESCE(external_unmanaged, 0) = 0",
            "COALESCE(allocation_phase, 'IDENTIFIED') != 'VERIFIED_ABSENT'",
        ]
        params: list[Any] = [scope]
        if owner is not None:
            clauses.append("COALESCE(billing_owner, owner) = ?")
            params.append(owner)
        if exclude_session_id is not None:
            clauses.append("id != ?")
            params.append(exclude_session_id)
        sql = f"SELECT COUNT(*) AS cnt FROM sessions_ledger WHERE {' AND '.join(clauses)}"
        if conn is not None:
            async with conn.execute(sql, params) as cur:
                row = await cur.fetchone()
                return int(row["cnt"] if row else 0)
        row = await self.db.fetchone(sql, params)
        return int(row["cnt"] if row else 0)

    async def sum_active_reserved_uc(
        self,
        *,
        owner: str | None = None,
        exclude_owners: Sequence[str] | None = None,
        exclude_session_id: str | None = None,
        provider_scope: str | None = None,
        default_session_cap_uc: int | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> tuple[int, int]:
        """Compute exact integer microCU active reservation R_w and persisted stop_buffer_uc G_i.

        For each active managed session i (STARTING|RUNNING|STOPPING|CLEANUP_PENDING, non-external,
        allocation_phase != VERIFIED_ABSENT):
        - If cu_cap IS NOT NULL: max(0, Q_i + G_i - U_i) where Q_i = cu_cap_uc, G_i = stop_buffer_uc
        - If cu_cap IS NULL: rolling 1h reservation = max(default_session_cap_uc, ceil(rate_uc)) + G_i
        Returns `(total_reserved_uc, stop_buffer_reserved_uc)`.
        """
        scope = self._scope(provider_scope)
        clauses = [
            "provider_scope = ?",
            "status IN ('STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING')",
            "COALESCE(external_unmanaged, 0) = 0",
            "COALESCE(allocation_phase, 'IDENTIFIED') != 'VERIFIED_ABSENT'",
        ]
        params: list[Any] = [scope]
        if owner is not None:
            clauses.append("COALESCE(billing_owner, owner) = ?")
            params.append(owner)
        if exclude_owners:
            excl = tuple(str(o) for o in exclude_owners)
            ph = ",".join("?" for _ in excl)
            clauses.append(f"COALESCE(billing_owner, owner) NOT IN ({ph})")
            params.extend(excl)
        if exclude_session_id is not None:
            clauses.append("id != ?")
            params.append(exclude_session_id)

        sql = (
            "SELECT status, cu_cap, cu_used, rate_per_hour, COALESCE(stop_buffer_uc, 0) AS stop_buffer_uc "
            f"FROM sessions_ledger WHERE {' AND '.join(clauses)}"
        )
        if conn is not None:
            async with conn.execute(sql, params) as cur:
                rows = [dict(r) for r in await cur.fetchall()]
        else:
            rows = await self.db.fetchall(sql, params)

        total_reserved_uc = 0
        total_buffer_uc = 0
        for row in rows:
            buf_uc = max(0, int(row.get("stop_buffer_uc") or 0))
            used_uc = max(0, _cu_to_uc(row.get("cu_used") or 0.0))
            rate_dec = Decimal(str(row.get("rate_per_hour") or 0.0))
            one_hour_uc = int(
                (rate_dec * Decimal(MICRO_CU_SCALE)).to_integral_value(rounding=ROUND_CEILING)
            )
            if row.get("cu_cap") is not None:
                cap_uc = max(0, _cu_to_uc(row["cu_cap"]))
                rem_uc = max(0, cap_uc + buf_uc - used_uc)
            else:
                # AL-P1-02: Unlimited/rolling session (cu_cap IS NULL) holds stable 1h rate + stop buffer
                # so mid-session global session_cu_cap edits never drop active reservation to 0.
                rem_uc = max(0, one_hour_uc) + buf_uc
            if str(row.get("status") or "") == "CLEANUP_PENDING":
                # AL-P1-02: Retain at least one stop_buffer_uc cushion while release verification is pending.
                rem_uc = max(buf_uc, rem_uc)
            total_reserved_uc += rem_uc
            total_buffer_uc += buf_uc
        return total_reserved_uc, total_buffer_uc

    async def sum_ledger_consumed_uc(
        self,
        *,
        since_ms: int | None = None,
        owner: str | None = None,
        exclude_owners: Sequence[str] | None = None,
        provider_scope: str | None = None,
        include_external: bool = False,
        conn: aiosqlite.Connection | None = None,
    ) -> int:
        """Query exact integer microCU consumption directly from the single-source `member_usage_ledger` VIEW."""
        scope = self._scope(provider_scope)
        clauses = ["provider_scope = ?"]
        params: list[Any] = [scope]
        if since_ms is not None:
            clauses.append("sampled_at >= ?")
            params.append(int(since_ms))
        if owner is not None:
            clauses.append("owner = ?")
            params.append(owner)
        if exclude_owners:
            excl = tuple(str(o) for o in exclude_owners)
            ph = ",".join("?" for _ in excl)
            clauses.append(f"owner NOT IN ({ph})")
            params.extend(excl)
        if not include_external:
            clauses.append("COALESCE(external_unmanaged, 0) = 0")

        sql = (
            "SELECT COALESCE(SUM(consumed_uc), 0) AS total_uc "
            f"FROM member_usage_ledger WHERE {' AND '.join(clauses)}"
        )
        if conn is not None:
            async with conn.execute(sql, params) as cur:
                row = await cur.fetchone()
                return int(row["total_uc"] if row else 0)
        row = await self.db.fetchone(sql, params)
        return int(row["total_uc"] if row else 0)

    async def list_owner_ledger_summary(
        self,
        *,
        provider_scope: str | None = None,
        since_ms: int | None = None,
        include_external: bool = False,
    ) -> list[dict[str, Any]]:
        """Aggregate `member_usage_ledger` grouped by owner for admin cross-member ledger views."""
        scope = self._scope(provider_scope)
        clauses = ["provider_scope = ?"]
        params: list[Any] = [scope]
        if since_ms is not None:
            clauses.append("sampled_at >= ?")
            params.append(int(since_ms))
        if not include_external:
            clauses.append("COALESCE(external_unmanaged, 0) = 0")
        rows = await self.db.fetchall(
            f"""
            SELECT
                owner,
                COUNT(DISTINCT session_id) AS session_count,
                COALESCE(SUM(consumed_uc), 0) AS consumed_uc,
                COALESCE(SUM(consumed_cu), 0.0) AS consumed_cu,
                MAX(sampled_at) AS last_sampled_at
            FROM member_usage_ledger
            WHERE {' AND '.join(clauses)}
            GROUP BY owner
            ORDER BY consumed_uc DESC, owner ASC
            """,
            params,
        )
        return [
            {
                "owner": str(r["owner"]),
                "session_count": int(r["session_count"] or 0),
                "consumed_uc": int(r["consumed_uc"] or 0),
                "consumed_cu": _round_cu(int(r["consumed_uc"] or 0) / float(MICRO_CU_SCALE)),
                "last_sampled_at": int(r["last_sampled_at"]) if r.get("last_sampled_at") else None,
            }
            for r in rows
        ]

    async def analytics_summary(
        self, *, provider_scope: str | None = None, owner: str | None = None
    ) -> dict[str, Any]:
        scope = self._scope(provider_scope)
        clauses = ["provider_scope = ?", "COALESCE(external_unmanaged, 0) = 0"]
        params: list[Any] = [scope]
        if owner is not None:
            clauses.append("owner = ?")
            params.append(owner)
        row = await self.db.fetchone(
            f"""
            SELECT
                COUNT(*) AS total_sessions,
                COALESCE(SUM(cu_used), 0.0) AS total_cu_spent
            FROM sessions_ledger
            WHERE {' AND '.join(clauses)}
            """,
            params,
        )
        return {
            "total_sessions": int(row["total_sessions"] if row else 0),
            "total_cu_spent": _round_cu(row["total_cu_spent"] if row else 0.0),
        }

    async def by_accelerator_summary(
        self, *, provider_scope: str | None = None, owner: str | None = None
    ) -> list[dict[str, Any]]:
        scope = self._scope(provider_scope)
        clauses = ["provider_scope = ?", "COALESCE(external_unmanaged, 0) = 0"]
        params: list[Any] = [scope]
        if owner is not None:
            clauses.append("owner = ?")
            params.append(owner)
        rows = await self.db.fetchall(
            f"""
            SELECT
                accelerator,
                COUNT(*) AS sessions,
                COALESCE(SUM(cu_used), 0.0) AS cu_spent,
                COALESCE(AVG(cu_used), 0.0) AS avg_cu
            FROM sessions_ledger
            WHERE {' AND '.join(clauses)}
            GROUP BY accelerator
            ORDER BY cu_spent DESC, sessions DESC
            """,
            params,
        )
        return [
            {
                "accelerator": r["accelerator"],
                "sessions": int(r["sessions"]),
                "cu_spent": _round_cu(r["cu_spent"]),
                "avg_cu": _round_cu(r["avg_cu"]),
            }
            for r in rows
        ]


class CuSnapshotsRepository:
    """Mode-scoped ledger queries for `cu_snapshots`."""

    def __init__(self, db: Database, *, default_scope: str = "mock") -> None:
        self.db = db
        self.default_scope = default_scope

    def _scope(self, provider_scope: str | None) -> str:
        return self.default_scope if provider_scope is None else provider_scope

    async def record(
        self,
        *,
        balance: float,
        rate_per_hour: float = 0.0,
        delta: float = 0.0,
        source: str = "provider",
        session_id: str | None = None,
        provider_scope: str | None = None,
        sampled_at: int | None = None,
        sample_key: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any] | None:
        ts = int(sampled_at or now_ms())
        scope = self._scope(provider_scope)
        scoped_key: str | None = None
        if sample_key:
            prefix = f"{scope}::"
            scoped_key = sample_key if sample_key.startswith(prefix) else f"{prefix}{sample_key}"

        sql = """
            INSERT OR IGNORE INTO cu_snapshots (
                session_id, provider_scope, sampled_at, balance, rate_per_hour, delta, source, sample_key
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = (
            session_id,
            scope,
            ts,
            _round_cu(balance),
            _round_cu(rate_per_hour),
            _round_cu_internal(delta),
            source,
            scoped_key,
        )
        if conn is not None:
            cur = await conn.execute(sql, params)
            if scoped_key:
                async with conn.execute(
                    "SELECT * FROM cu_snapshots WHERE sample_key = ? AND provider_scope = ?",
                    (scoped_key, scope),
                ) as sel:
                    row = await sel.fetchone()
                    return dict(row) if row is not None else None
            if cur.rowcount > 0 and cur.lastrowid:
                async with conn.execute(
                    "SELECT * FROM cu_snapshots WHERE id = ?", (cur.lastrowid,)
                ) as sel:
                    row = await sel.fetchone()
                    return dict(row) if row is not None else None
            return None

        async with self.db.transaction(immediate=True) as tx_conn:
            cur = await tx_conn.execute(sql, params)
            if scoped_key:
                async with tx_conn.execute(
                    "SELECT * FROM cu_snapshots WHERE sample_key = ? AND provider_scope = ?",
                    (scoped_key, scope),
                ) as sel:
                    row = await sel.fetchone()
                    return dict(row) if row is not None else None
            if cur.rowcount > 0 and cur.lastrowid:
                async with tx_conn.execute(
                    "SELECT * FROM cu_snapshots WHERE id = ?", (cur.lastrowid,)
                ) as sel:
                    row = await sel.fetchone()
                    return dict(row) if row is not None else None
            return None

    async def latest(
        self, *, source: str | None = None, provider_scope: str | None = None
    ) -> dict[str, Any] | None:
        scope = self._scope(provider_scope)
        if source:
            return await self.db.fetchone(
                "SELECT * FROM cu_snapshots WHERE provider_scope = ? AND source = ? ORDER BY sampled_at DESC, id DESC LIMIT 1",
                (scope, source),
            )
        return await self.db.fetchone(
            "SELECT * FROM cu_snapshots WHERE provider_scope = ? ORDER BY sampled_at DESC, id DESC LIMIT 1",
            (scope,),
        )

    async def latest_authoritative(
        self,
        provider_scope: str | None = None,
        *,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any] | None:
        """Return latest authoritative balance snapshot strictly within `provider_scope` (BE-P0-04 / AL-P0-01)."""
        scope = self._scope(provider_scope)
        sql = """
            SELECT * FROM cu_snapshots
            WHERE provider_scope = ?
              AND source NOT IN ('accrual', 'session_stop')
            ORDER BY sampled_at DESC, id DESC
            LIMIT 1
        """
        if conn is not None:
            async with conn.execute(sql, (scope,)) as cur:
                row = await cur.fetchone()
                return dict(row) if row is not None else None
        return await self.db.fetchone(sql, (scope,))

    async def has_authoritative_snapshot(
        self,
        *,
        as_of_ts: int | None = None,
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> bool:
        scope = self._scope(provider_scope)
        sql = """
            SELECT 1 FROM cu_snapshots
            WHERE provider_scope = ? AND source NOT IN ('accrual', 'session_stop')
            LIMIT 1
        """
        if conn is not None:
            async with conn.execute(sql, (scope,)) as cur:
                return (await cur.fetchone()) is not None
        return (await self.db.fetchone(sql, (scope,))) is not None

    async def sum_spend_after(
        self,
        after_ts: int,
        *,
        after_id: int | None = None,
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> float:
        """Sum all accrual/session_stop CU consumption after `(after_ts, after_id)` (closing same-ms race, AL-P1-02)."""
        scope = self._scope(provider_scope)
        ts_val = int(after_ts)
        eff_anchor_id = after_id
        if eff_anchor_id is None:
            anchor_sql = """
                SELECT MAX(id) AS max_id FROM cu_snapshots
                WHERE provider_scope = ?
                  AND sampled_at = ?
                  AND source NOT IN ('accrual', 'session_stop')
            """
            if conn is not None:
                async with conn.execute(anchor_sql, (scope, ts_val)) as cur:
                    arow = await cur.fetchone()
                    if arow is not None and arow["max_id"] is not None:
                        eff_anchor_id = int(arow["max_id"])
            else:
                arow = await self.db.fetchone(anchor_sql, (scope, ts_val))
                if arow is not None and arow.get("max_id") is not None:
                    eff_anchor_id = int(arow["max_id"])

        if eff_anchor_id is not None:
            sql = """
                SELECT delta, sampled_at, sample_key
                FROM cu_snapshots
                WHERE provider_scope = ?
                  AND (sampled_at > ? OR (sampled_at = ? AND id > ?))
                  AND source IN ('accrual', 'session_stop')
                  AND delta < 0
            """
            params: tuple[Any, ...] = (scope, ts_val, ts_val, int(eff_anchor_id))
        else:
            sql = """
                SELECT delta, sampled_at, sample_key
                FROM cu_snapshots
                WHERE provider_scope = ?
                  AND sampled_at >= ?
                  AND source IN ('accrual', 'session_stop')
                  AND delta < 0
            """
            params = (scope, ts_val)

        if conn is not None:
            async with conn.execute(sql, params) as cur:
                rows = [dict(r) for r in await cur.fetchall()]
        else:
            rows = await self.db.fetchall(sql, params)
        return _round_cu_internal(self._sum_prorated_deltas(rows, ts_val))

    @staticmethod
    def _sum_prorated_deltas(rows: list[dict[str, Any]], anchor_ts: int) -> float:
        """Prorate consumption intervals encoded in `sample_key` (`src:sid:start:end`) straddling `anchor_ts`."""
        total = 0.0
        for row in rows:
            raw_delta = float(row.get("delta") or 0.0)
            if raw_delta >= 0:
                continue
            amt = -raw_delta
            skey = str(row.get("sample_key") or "")
            parts = skey.split(":")
            if len(parts) >= 4 and parts[-2].isdigit() and parts[-1].isdigit():
                c_start = int(parts[-2])
                c_end = int(parts[-1])
                if c_start < anchor_ts < c_end and c_end > c_start:
                    frac = (c_end - anchor_ts) / float(c_end - c_start)
                    total += amt * frac
                    continue
            total += amt
        return total

    async def estimated_current_balance(
        self,
        *,
        delta_cu: float = 0.0,
        as_of_ts: int | None = None,
        interval_start: int | None = None,
        interval_end: int | None = None,
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> float:
        """Carry forward authoritative balance anchored by `(sampled_at, id)`, prorating straddling intervals."""
        scope = self._scope(provider_scope)
        ts = int(as_of_ts or now_ms())
        anchor_sql = """
            SELECT id, sampled_at, balance FROM cu_snapshots
            WHERE provider_scope = ?
              AND source NOT IN ('accrual', 'session_stop')
              AND sampled_at <= ?
            ORDER BY sampled_at DESC, id DESC
            LIMIT 1
        """
        if conn is not None:
            async with conn.execute(anchor_sql, (scope, ts)) as cur:
                anchor = await cur.fetchone()
        else:
            anchor = await self.db.fetchone(anchor_sql, (scope, ts))

        if anchor is None:
            fb_sql = """
                SELECT id, sampled_at, balance FROM cu_snapshots
                WHERE provider_scope = ? AND source NOT IN ('accrual', 'session_stop')
                ORDER BY sampled_at DESC, id DESC
                LIMIT 1
            """
            if conn is not None:
                async with conn.execute(fb_sql, (scope,)) as cur:
                    anchor = await cur.fetchone()
            else:
                anchor = await self.db.fetchone(fb_sql, (scope,))
            if anchor is None:
                return 0.0

        anchor_id = int(anchor["id"])
        anchor_ts = int(anchor["sampled_at"])
        anchor_bal = float(anchor["balance"] or 0.0)

        since_sql = """
            SELECT delta, sampled_at, sample_key
            FROM cu_snapshots
            WHERE provider_scope = ?
              AND (sampled_at > ? OR (sampled_at = ? AND id > ?))
              AND sampled_at <= ?
              AND source IN ('accrual', 'session_stop')
              AND delta < 0
        """
        if conn is not None:
            async with conn.execute(since_sql, (scope, anchor_ts, anchor_ts, anchor_id, ts)) as cur:
                rows = [dict(r) for r in await cur.fetchall()]
        else:
            rows = await self.db.fetchall(since_sql, (scope, anchor_ts, anchor_ts, anchor_id, ts))

        subsequent = self._sum_prorated_deltas(rows, anchor_ts)
        pending_delta = max(0.0, float(delta_cu))
        if (
            pending_delta > 0.0
            and interval_start is not None
            and interval_end is not None
            and interval_end > interval_start
        ):
            if interval_end <= anchor_ts:
                pending_delta = 0.0
            elif interval_start < anchor_ts < interval_end:
                pending_delta = pending_delta * (
                    (interval_end - anchor_ts) / float(interval_end - interval_start)
                )
        return _round_cu(max(0.0, anchor_bal - subsequent - pending_delta))

    async def list_recent(
        self,
        limit: int = 120,
        *,
        provider_scope: str | None = None,
        owner: str | None = None,
    ) -> list[dict[str, Any]]:
        scope = self._scope(provider_scope)
        if owner is not None:
            # Round 10 P2 R8-05: Push owner filter into SQL BEFORE LIMIT so foreign snapshots cannot starve owner!
            rows = await self.db.fetchall(
                """
                SELECT cs.*
                FROM cu_snapshots cs
                INNER JOIN sessions_ledger sl ON cs.session_id = sl.id
                WHERE cs.provider_scope = ? AND sl.owner = ?
                ORDER BY cs.sampled_at DESC, cs.id DESC
                LIMIT ?
                """,
                (scope, owner, limit),
            )
        else:
            rows = await self.db.fetchall(
                "SELECT * FROM cu_snapshots WHERE provider_scope = ? ORDER BY sampled_at DESC, id DESC LIMIT ?",
                (scope, limit),
            )
        rows.reverse()
        return rows


class BatchJobsRepository:
    """Persistent mode- and owner-scoped queue queries for `batch_jobs` with atomic claim & attempt guards."""

    def __init__(self, db: Database, *, default_scope: str = "mock") -> None:
        self.db = db
        self.default_scope = default_scope

    def _scope(self, provider_scope: str | None) -> str:
        return self.default_scope if provider_scope is None else provider_scope

    @staticmethod
    def decode(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["estimated_cu"] = _round_cu(out.get("estimated_cu", 0.0))
        out["cu_used"] = _round_cu(out.get("cu_used", 0.0))
        out["progress_pct"] = round(float(out.get("progress_pct") or 0.0), 1)
        try:
            parsed = json.loads(out.get("payload_json") or "{}")
            out["payload"] = parsed if isinstance(parsed, dict) else {}
        except Exception:
            out["payload"] = {}
        return out

    async def get(
        self,
        job_id: str,
        *,
        provider_scope: str | None = None,
        all_scopes: bool = False,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any] | None:
        if all_scopes:
            sql = "SELECT * FROM batch_jobs WHERE id = ?"
            params: tuple[Any, ...] = (job_id,)
        else:
            sql = "SELECT * FROM batch_jobs WHERE id = ? AND provider_scope = ?"
            params = (job_id, self._scope(provider_scope))
        if conn is not None:
            async with conn.execute(sql, params) as cur:
                row = await cur.fetchone()
                return self.decode(dict(row) if row is not None else None)
        return self.decode(await self.db.fetchone(sql, params))

    async def get_by_request_key(
        self,
        request_key: str,
        *,
        owner: str | None = None,
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any] | None:
        scope = self._scope(provider_scope)
        if owner is not None:
            sql = "SELECT * FROM batch_jobs WHERE request_key = ? AND provider_scope = ? AND owner = ?"
            params: tuple[Any, ...] = (request_key, scope, owner)
        else:
            sql = "SELECT * FROM batch_jobs WHERE request_key = ? AND provider_scope = ?"
            params = (request_key, scope)
        if conn is not None:
            async with conn.execute(sql, params) as cur:
                row = await cur.fetchone()
                return self.decode(dict(row) if row is not None else None)
        return self.decode(await self.db.fetchone(sql, params))

    async def list_narrow(
        self,
        limit: int = 200,
        *,
        provider_scope: str | None = None,
        owner: str | None = None,
    ) -> list[dict[str, Any]]:
        """List batch jobs without streaming full `log_text` blobs (<= 128 KiB payload discipline)."""
        scope = self._scope(provider_scope)
        clauses = ["provider_scope = ?"]
        params: list[Any] = [scope]
        if owner is not None:
            clauses.append("owner = ?")
            params.append(owner)
        params.append(limit)
        rows = await self.db.fetchall(
            f"""
            SELECT
                id, owner, provider_scope, session_id, dataset_id, dataset_snapshot_sha256,
                name, job_type, payload_json, accelerator_pref, estimated_cu, cu_used,
                status, priority, retries, max_retries, progress_pct, progress_seq,
                created_at, started_at, finished_at, exit_code, LENGTH(log_text) AS log_bytes,
                artifact_checksum, error, request_key, request_fingerprint, attempt_id, worker_id
            FROM batch_jobs
            WHERE {' AND '.join(clauses)}
            ORDER BY
                CASE status
                    WHEN 'RUNNING' THEN 0
                    WHEN 'CANCELLING' THEN 0
                    WHEN 'QUEUED' THEN 1
                    WHEN 'WAITING_GPU' THEN 1
                    WHEN 'BLOCKED_QUOTA' THEN 2
                    WHEN 'PAUSED' THEN 2
                    ELSE 3
                END ASC,
                priority DESC,
                created_at ASC
            LIMIT ?
            """,
            params,
        )
        out: list[dict[str, Any]] = []
        for r in rows:
            decoded = self.decode(r)
            if decoded is not None:
                decoded["log_text"] = ""
                out.append(decoded)
        return out

    async def get_log_tail(
        self,
        job_id: str,
        *,
        after: int = 0,
        max_bytes: int = DEFAULT_LOG_RING_BYTES,
        provider_scope: str | None = None,
    ) -> dict[str, Any] | None:
        scope = self._scope(provider_scope)
        row = await self.db.fetchone(
            "SELECT id, owner, status, progress_seq, log_text FROM batch_jobs WHERE id = ? AND provider_scope = ?",
            (job_id, scope),
        )
        if row is None:
            return None
        full_log = str(row.get("log_text") or "")
        cursor = max(0, int(after))
        chunk = full_log[cursor:]
        if len(chunk.encode("utf-8", errors="replace")) > max_bytes:
            chunk = redact_log_tail(chunk, max_bytes=max_bytes)
        return {
            "job_id": str(row["id"]),
            "owner": str(row["owner"]),
            "status": str(row["status"]),
            "progress_seq": int(row.get("progress_seq") or 0),
            "cursor": len(full_log),
            "chunk": chunk,
        }

    async def block_owner_queued_jobs(
        self,
        owner: str,
        *,
        reason: str = "Owner compute paused or revoked",
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> int:
        scope = self._scope(provider_scope)
        sql = """
            UPDATE batch_jobs
            SET status = 'BLOCKED_QUOTA',
                error = ?,
                progress_seq = progress_seq + 1
            WHERE provider_scope = ?
              AND owner = ?
              AND status IN ('QUEUED', 'WAITING_GPU')
        """
        if conn is not None:
            cur = await conn.execute(sql, (reason, scope, owner))
            return int(cur.rowcount or 0)
        async with self.db.transaction(immediate=True) as tx_conn:
            cur = await tx_conn.execute(sql, (reason, scope, owner))
            return int(cur.rowcount or 0)

    async def mark_session_jobs_cancelling(
        self,
        session_id: str,
        *,
        reason: str = "Session stopping",
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> int:
        scope = self._scope(provider_scope)
        sql = """
            UPDATE batch_jobs
            SET status = 'CANCELLING',
                error = COALESCE(error, ?),
                progress_seq = progress_seq + 1
            WHERE provider_scope = ?
              AND session_id = ?
              AND status = 'RUNNING'
        """
        if conn is not None:
            cur = await conn.execute(sql, (reason, scope, session_id))
            return int(cur.rowcount or 0)
        async with self.db.transaction(immediate=True) as tx_conn:
            cur = await tx_conn.execute(sql, (reason, scope, session_id))
            return int(cur.rowcount or 0)

    async def list_all(
        self,
        limit: int = 200,
        *,
        provider_scope: str | None = None,
        owner: str | None = None,
    ) -> list[dict[str, Any]]:
        scope = self._scope(provider_scope)
        clauses = ["provider_scope = ?"]
        params: list[Any] = [scope]
        if owner is not None:
            clauses.append("owner = ?")
            params.append(owner)
        params.append(limit)
        rows = await self.db.fetchall(
            f"""
            SELECT * FROM batch_jobs
            WHERE {' AND '.join(clauses)}
            ORDER BY
                CASE status
                    WHEN 'RUNNING' THEN 0
                    WHEN 'QUEUED' THEN 1
                    WHEN 'WAITING_GPU' THEN 1
                    WHEN 'PAUSED' THEN 2
                    ELSE 3
                END ASC,
                priority DESC,
                created_at ASC
            LIMIT ?
            """,
            params,
        )
        return [self.decode(r) for r in rows if r is not None]  # type: ignore[misc]

    async def sum_pending_estimated_cu(
        self, *, provider_scope: str | None = None, owner: str | None = None
    ) -> float:
        scope = self._scope(provider_scope)
        clauses = ["provider_scope = ?", "status IN ('QUEUED', 'WAITING_GPU', 'RUNNING', 'PAUSED')"]
        params: list[Any] = [scope]
        if owner is not None:
            clauses.append("owner = ?")
            params.append(owner)
        row = await self.db.fetchone(
            f"SELECT COALESCE(SUM(estimated_cu), 0.0) AS total FROM batch_jobs WHERE {' AND '.join(clauses)}",
            params,
        )
        return _round_cu(row["total"] if row else 0.0)

    async def completed_job_cu_stats(
        self, *, provider_scope: str | None = None, owner: str | None = None
    ) -> dict[str, Any]:
        """Compute completed job count and total attributed job CU strictly from completed jobs."""
        scope = self._scope(provider_scope)
        clauses = ["provider_scope = ?", "status = 'SUCCEEDED'"]
        params: list[Any] = [scope]
        if owner is not None:
            clauses.append("owner = ?")
            params.append(owner)
        row = await self.db.fetchone(
            f"""
            SELECT COUNT(*) AS cnt, COALESCE(SUM(cu_used), 0.0) AS total_job_cu
            FROM batch_jobs
            WHERE {' AND '.join(clauses)}
            """,
            params,
        )
        cnt = int(row["cnt"] if row else 0)
        tot = _round_cu(row["total_job_cu"] if row else 0.0)
        return {
            "completed_jobs": cnt,
            "total_job_cu": tot,
            "avg_cu_per_job": _round_cu(tot / cnt) if cnt > 0 else 0.0,
        }

    async def list_by_status(
        self, statuses: Sequence[str], *, provider_scope: str | None = None
    ) -> list[dict[str, Any]]:
        if not statuses:
            return []
        scope = self._scope(provider_scope)
        placeholders = ",".join("?" for _ in statuses)
        sql = (
            f"SELECT * FROM batch_jobs WHERE provider_scope = ? AND status IN ({placeholders}) "
            f"ORDER BY priority DESC, created_at ASC"
        )
        rows = await self.db.fetchall(sql, (scope, *statuses))
        return [self.decode(r) for r in rows if r is not None]  # type: ignore[misc]

    async def next_runnable(
        self, *, provider_scope: str | None = None, conn: aiosqlite.Connection | None = None
    ) -> dict[str, Any] | None:
        scope = self._scope(provider_scope)
        sql = """
            SELECT * FROM batch_jobs
            WHERE provider_scope = ? AND status IN ('QUEUED', 'WAITING_GPU')
            ORDER BY priority DESC, created_at ASC
            LIMIT 1
        """
        if conn is not None:
            async with conn.execute(sql, (scope,)) as cur:
                row = await cur.fetchone()
                return self.decode(dict(row) if row is not None else None)
        return self.decode(await self.db.fetchone(sql, (scope,)))

    async def claim_next_runnable(
        self,
        *,
        worker_id: str,
        attempt_id: str,
        session_id: str,
        provider_scope: str | None = None,
        compatible_accelerators: Sequence[str] | None = None,
    ) -> dict[str, Any] | None:
        """Atomically verify session RUNNING + non-external + ownership AND claim next runnable job inside BEGIN IMMEDIATE."""
        scope = self._scope(provider_scope)
        async with self.db.transaction(immediate=True) as conn:
            # 1. Re-verify target session INSIDE the SAME transaction (closes P0-06, Security P0-01 & Product P1-02!)
            async with conn.execute(
                """
                SELECT id, owner, status, provider_scope, external_unmanaged, shared_worker, allow_scheduler
                FROM sessions_ledger
                WHERE id = ?
                """,
                (session_id,),
            ) as cur:
                sess = await cur.fetchone()

            if (
                sess is None
                or sess["status"] != "RUNNING"
                or sess["provider_scope"] != scope
                or int(sess["external_unmanaged"] or 0) != 0
            ):
                return None

            session_owner = str(sess["owner"] or "local")
            is_shared_worker = int(sess["shared_worker"] or 0) == 1
            allow_scheduler = int(sess["allow_scheduler"] or 0) == 1
            # HARD INVARIANT (Product P1-02): NEVER commandeer an interactive GPU unless explicitly opted-in!
            if not (allow_scheduler or is_shared_worker):
                return None

            # 2. Select highest-priority compatible job matching owner (unless explicit shared_worker=1)
            clauses = ["provider_scope = ?", "status IN ('QUEUED', 'WAITING_GPU')"]
            params: list[Any] = [scope]
            if not is_shared_worker:
                clauses.append("owner = ?")
                params.append(session_owner)
            if compatible_accelerators is not None:
                if not compatible_accelerators:
                    return None
                ph = ",".join("?" for _ in compatible_accelerators)
                clauses.append(f"accelerator_pref IN ({ph})")
                params.extend(compatible_accelerators)

            sql = f"""
                SELECT * FROM batch_jobs
                WHERE {' AND '.join(clauses)}
                ORDER BY priority DESC, created_at ASC
                LIMIT 1
            """
            async with conn.execute(sql, params) as cur:
                row = await cur.fetchone()
            if row is None:
                return None

            job_id = str(row["id"])
            ts = now_ms()
            upd = await conn.execute(
                """
                UPDATE batch_jobs
                SET status = 'RUNNING',
                    session_id = ?,
                    started_at = ?,
                    progress_pct = 5.0,
                    progress_seq = progress_seq + 1,
                    error = NULL,
                    attempt_id = ?,
                    worker_id = ?
                WHERE id = ? AND status IN ('QUEUED', 'WAITING_GPU')
                """,
                (session_id, ts, attempt_id, worker_id, job_id),
            )
            if upd.rowcount == 0:
                return None

            # Persist per-session drain ownership atomically in the SAME transaction!
            await conn.execute(
                "UPDATE sessions_ledger SET drain_owned = 1, revision = revision + 1 WHERE id = ? AND status = 'RUNNING'",
                (session_id,),
            )
            return await self.get(job_id, all_scopes=True, conn=conn)

    async def has_running_jobs(
        self, session_id: str | None = None, *, conn: aiosqlite.Connection | None = None
    ) -> bool:
        if session_id is not None:
            sql = "SELECT 1 AS hit FROM batch_jobs WHERE status = 'RUNNING' AND session_id = ? LIMIT 1"
            params: tuple[Any, ...] = (session_id,)
        else:
            sql = "SELECT 1 AS hit FROM batch_jobs WHERE status = 'RUNNING' AND provider_scope = ? LIMIT 1"
            params = (self.default_scope,)
        if conn is not None:
            async with conn.execute(sql, params) as cur:
                return (await cur.fetchone()) is not None
        return (await self.db.fetchone(sql, params)) is not None

    async def counts(
        self,
        *,
        provider_scope: str | None = None,
        owner: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, int]:
        scope = self._scope(provider_scope)
        if owner is not None:
            sql = "SELECT status, COUNT(*) AS cnt FROM batch_jobs WHERE provider_scope = ? AND owner = ? GROUP BY status"
            params: tuple[Any, ...] = (scope, owner)
        else:
            sql = "SELECT status, COUNT(*) AS cnt FROM batch_jobs WHERE provider_scope = ? GROUP BY status"
            params = (scope,)
        if conn is not None:
            async with conn.execute(sql, params) as cur:
                rows = [dict(r) for r in await cur.fetchall()]
        else:
            rows = await self.db.fetchall(sql, params)
        by_status = {str(r["status"]): int(r["cnt"]) for r in rows}
        return {
            "pending": by_status.get("QUEUED", 0) + by_status.get("WAITING_GPU", 0),
            "running": by_status.get("RUNNING", 0),
            "paused": by_status.get("PAUSED", 0),
            "succeeded": by_status.get("SUCCEEDED", 0),
            "failed": by_status.get("FAILED", 0),
            "cancelled": by_status.get("CANCELLED", 0),
        }

    async def create(
        self, data: dict[str, Any], *, conn: aiosqlite.Connection | None = None
    ) -> dict[str, Any]:
        ts = int(data.get("created_at") or now_ms())
        job_id = str(data.get("id") or f"job_{uuid.uuid4().hex[:12]}")
        payload_json = (
            data["payload_json"]
            if "payload_json" in data
            else json.dumps(data.get("payload", {}))
        )
        sql = """
            INSERT INTO batch_jobs (
                id, owner, provider_scope, session_id, dataset_id, dataset_snapshot_sha256,
                name, job_type, payload_json, accelerator_pref, estimated_cu, cu_used, status,
                priority, retries, max_retries, progress_pct, progress_seq, created_at, started_at,
                finished_at, exit_code, log_text, artifact_checksum, error,
                request_key, request_fingerprint, attempt_id, worker_id
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
        """
        params = (
            job_id,
            str(data.get("owner") or "local"),
            str(data.get("provider_scope") or self.default_scope),
            data.get("session_id"),
            data.get("dataset_id"),
            data.get("dataset_snapshot_sha256"),
            str(data["name"]),
            str(data["job_type"]),
            payload_json,
            str(data.get("accelerator_pref") or "L4"),
            _round_cu(data.get("estimated_cu", 0.0)),
            _round_cu(data.get("cu_used", 0.0)),
            str(data.get("status") or "QUEUED"),
            int(data.get("priority", 100)),
            int(data.get("retries", 0)),
            int(data.get("max_retries", 1)),
            float(data.get("progress_pct", 0.0)),
            int(data.get("progress_seq", 0)),
            ts,
            data.get("started_at"),
            data.get("finished_at"),
            data.get("exit_code"),
            redact_log_tail(str(data.get("log_text") or "")),
            data.get("artifact_checksum"),
            data.get("error"),
            data.get("request_key"),
            data.get("request_fingerprint"),
            data.get("attempt_id"),
            data.get("worker_id"),
        )
        if conn is not None:
            await conn.execute(sql, params)
            created = await self.get(job_id, all_scopes=True, conn=conn)
        else:
            async with self.db.transaction(immediate=True) as tx_conn:
                await tx_conn.execute(sql, params)
                created = await self.get(job_id, all_scopes=True, conn=tx_conn)
        assert created is not None
        return created

    async def find_idempotent(
        self,
        request_key: str,
        *,
        owner: str = "local",
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any] | None:
        """Look up an existing job by scoped or legacy request_key."""
        scope = self._scope(provider_scope)
        scoped_key = f"{scope}:{owner}:{request_key}"
        legacy_key = f"{scope}:{request_key}"
        existing = await self.get_by_request_key(scoped_key, owner=owner, provider_scope=scope, conn=conn)
        if existing is None:
            existing = await self.get_by_request_key(legacy_key, owner=owner, provider_scope=scope, conn=conn)
        if existing is None:
            existing = await self.get_by_request_key(str(request_key), owner=owner, provider_scope=scope, conn=conn)
        return existing

    async def create_idempotent(
        self,
        data: dict[str, Any],
        *,
        conn: aiosqlite.Connection | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Atomically fetch-or-create a job inside BEGIN IMMEDIATE scoped to (provider_scope, owner, request_key)."""
        request_key = data.get("request_key")
        if not request_key:
            return await self.create(data, conn=conn), False

        scope = str(data.get("provider_scope") or self.default_scope)
        owner = str(data.get("owner") or "local")
        scoped_key = f"{scope}:{owner}:{request_key}"

        async def _run(tx_conn: aiosqlite.Connection) -> tuple[dict[str, Any], bool]:
            existing = await self.find_idempotent(
                str(request_key), owner=owner, provider_scope=scope, conn=tx_conn
            )
            if existing is not None:
                return existing, True
            payload = dict(data)
            payload["request_key"] = scoped_key
            created = await self.create(payload, conn=tx_conn)
            return created, False

        if conn is not None:
            return await _run(conn)
        async with self.db.transaction(immediate=True) as tx_conn:
            return await _run(tx_conn)

    async def update(
        self,
        job_id: str,
        fields: dict[str, Any],
        *,
        expected_status: str | Sequence[str] | None = None,
        expected_attempt_id: str | None = None,
        expected_progress_seq: int | None = None,
        provider_scope: str | None = None,
    ) -> dict[str, Any] | None:
        scope = self._scope(provider_scope)
        if not fields:
            return await self.get(job_id, provider_scope=scope)
        allowed = {
            "session_id",
            "dataset_id",
            "dataset_snapshot_sha256",
            "name",
            "job_type",
            "payload_json",
            "accelerator_pref",
            "estimated_cu",
            "cu_used",
            "status",
            "priority",
            "retries",
            "max_retries",
            "progress_pct",
            "progress_seq",
            "started_at",
            "finished_at",
            "exit_code",
            "log_text",
            "artifact_checksum",
            "error",
            "attempt_id",
            "worker_id",
        }
        payload = dict(fields)
        if "payload" in payload:
            payload["payload_json"] = json.dumps(payload.pop("payload"))
        if "estimated_cu" in payload and payload["estimated_cu"] is not None:
            payload["estimated_cu"] = _round_cu(payload["estimated_cu"])
        if "cu_used" in payload and payload["cu_used"] is not None:
            payload["cu_used"] = _round_cu(payload["cu_used"])
        if "log_text" in payload and payload["log_text"] is not None:
            payload["log_text"] = redact_log_tail(str(payload["log_text"]))

        assignments: list[str] = []
        params: list[Any] = []
        for k, v in payload.items():
            if k in allowed:
                assignments.append(f"{k} = ?")
                params.append(v)
        if not assignments:
            return await self.get(job_id, provider_scope=scope)

        if "progress_seq" not in payload:
            assignments.append("progress_seq = progress_seq + 1")

        where = ["id = ?", "provider_scope = ?"]
        params.append(job_id)
        params.append(scope)
        if expected_status is not None:
            if isinstance(expected_status, str):
                where.append("status = ?")
                params.append(expected_status)
            else:
                st = tuple(expected_status)
                where.append(f"status IN ({','.join('?' for _ in st)})")
                params.extend(st)
        if expected_attempt_id is not None:
            where.append("attempt_id = ?")
            params.append(expected_attempt_id)
        if expected_progress_seq is not None:
            where.append("progress_seq = ?")
            params.append(int(expected_progress_seq))

        async with self.db.transaction(immediate=True) as conn:
            cur = await conn.execute(
                f"UPDATE batch_jobs SET {', '.join(assignments)} WHERE {' AND '.join(where)}",
                params,
            )
            if cur.rowcount == 0:
                return None
            return await self.get(job_id, provider_scope=scope, conn=conn)

    async def append_log(
        self, job_id: str, text: str, *, expected_attempt_id: str | None = None
    ) -> None:
        safe_text = redact_sensitive(text)
        async with self.db.transaction(immediate=True) as conn:
            if expected_attempt_id is not None:
                async with conn.execute(
                    "SELECT log_text FROM batch_jobs WHERE id = ? AND provider_scope = ? AND attempt_id = ?",
                    (job_id, self.default_scope, expected_attempt_id),
                ) as cur:
                    row = await cur.fetchone()
                if row is None:
                    return
                merged = redact_log_tail(str(row["log_text"] or "") + safe_text)
                await conn.execute(
                    "UPDATE batch_jobs SET log_text = ? WHERE id = ? AND provider_scope = ? AND attempt_id = ?",
                    (merged, job_id, self.default_scope, expected_attempt_id),
                )
            else:
                async with conn.execute(
                    "SELECT log_text FROM batch_jobs WHERE id = ? AND provider_scope = ?",
                    (job_id, self.default_scope),
                ) as cur:
                    row = await cur.fetchone()
                if row is None:
                    return
                merged = redact_log_tail(str(row["log_text"] or "") + safe_text)
                await conn.execute(
                    "UPDATE batch_jobs SET log_text = ? WHERE id = ? AND provider_scope = ?",
                    (merged, job_id, self.default_scope),
                )

    async def has_compatible_work(
        self,
        compatible_accelerators: Sequence[str],
        *,
        owner: str | None = None,
        provider_scope: str | None = None,
    ) -> bool:
        """Check whether ANY queued, waiting, or running job compatible with this worker remains."""
        scope = self._scope(provider_scope)
        compat = [str(a).upper() for a in compatible_accelerators]
        if not compat:
            return False
        placeholders = ",".join("?" for _ in compat)
        params: list[Any] = [scope, *compat]
        owner_clause = ""
        if owner is not None:
            owner_clause = " AND owner = ?"
            params.append(owner)
        row = await self.db.fetchone(
            f"""
            SELECT 1 AS ok FROM batch_jobs
            WHERE provider_scope = ?
              AND status IN ('QUEUED', 'WAITING_GPU', 'RUNNING')
              AND UPPER(accelerator_pref) IN ({placeholders})
              {owner_clause}
            LIMIT 1
            """,
            params,
        )
        return row is not None

    async def block_owner_queued_jobs_with_ids(
        self,
        owner: str,
        *,
        reason: str = "compute_revoked",
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> list[str]:
        """Atomically block QUEUED/WAITING_GPU jobs for `owner` and return exact blocked job IDs."""
        scope = self._scope(provider_scope)

        async def _run(tx_conn: aiosqlite.Connection) -> list[str]:
            async with tx_conn.execute(
                """
                SELECT id FROM batch_jobs
                WHERE provider_scope = ?
                  AND owner = ?
                  AND status IN ('QUEUED', 'WAITING_GPU')
                ORDER BY created_at ASC
                """,
                (scope, owner),
            ) as cur:
                ids = [str(r["id"]) for r in await cur.fetchall()]
            if not ids:
                return []
            placeholders = ",".join("?" for _ in ids)
            await tx_conn.execute(
                f"""
                UPDATE batch_jobs
                SET status = 'BLOCKED_QUOTA',
                    progress_seq = progress_seq + 1,
                    error = ?
                WHERE id IN ({placeholders})
                  AND status IN ('QUEUED', 'WAITING_GPU')
                """,
                [reason, *ids],
            )
            return ids

        if conn is not None:
            return await _run(conn)
        async with self.db.transaction(immediate=True) as tx_conn:
            return await _run(tx_conn)

    async def delete(
        self,
        job_id: str,
        *,
        exclude_statuses: Sequence[str] | None = None,
        provider_scope: str | None = None,
    ) -> bool:
        scope = self._scope(provider_scope)
        where = ["id = ?", "provider_scope = ?"]
        params: list[Any] = [job_id, scope]
        if exclude_statuses:
            excl = tuple(exclude_statuses)
            where.append(f"status NOT IN ({','.join('?' for _ in excl)})")
            params.extend(excl)
        async with self.db.transaction(immediate=True) as conn:
            cur = await conn.execute(
                f"DELETE FROM batch_jobs WHERE {' AND '.join(where)}",
                params,
            )
            return cur.rowcount > 0


class DatasetsRepository:
    """Owner-scoped CRUD for `datasets` (SQL-level owner filter BEFORE LIMIT)."""

    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def decode(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        try:
            parsed = json.loads(out.get("validation_errors_json") or "[]")
            out["validation_errors"] = parsed if isinstance(parsed, list) else []
        except Exception:
            out["validation_errors"] = []
        return out

    async def get(self, dataset_id: str) -> dict[str, Any] | None:
        return self.decode(
            await self.db.fetchone("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
        )

    async def list_all(
        self, limit: int = 100, *, owner: str | None = None
    ) -> list[dict[str, Any]]:
        if owner is not None:
            rows = await self.db.fetchall(
                "SELECT * FROM datasets WHERE owner = ? ORDER BY updated_at DESC LIMIT ?",
                (owner, limit),
            )
        else:
            rows = await self.db.fetchall(
                "SELECT * FROM datasets ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            )
        return [self.decode(r) for r in rows if r is not None]  # type: ignore[misc]

    async def create(self, data: dict[str, Any]) -> dict[str, Any]:
        ts = int(data.get("created_at") or now_ms())
        dataset_id = str(data.get("id") or f"ds_{uuid.uuid4().hex[:12]}")
        errors_json = (
            data["validation_errors_json"]
            if "validation_errors_json" in data
            else json.dumps(data.get("validation_errors", []))
        )
        sql = """
            INSERT INTO datasets (
                id, owner, name, format, row_count, valid_rows, invalid_rows,
                size_bytes, sha256, content_text, validation_errors_json,
                revision, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        content_text = str(data.get("content_text", ""))
        sha256 = str(data["sha256"])
        row_count = int(data.get("row_count", 0))
        size_bytes = int(data.get("size_bytes", 0))
        params = (
            dataset_id,
            str(data.get("owner") or "local"),
            str(data["name"]),
            str(data["format"]),
            row_count,
            int(data.get("valid_rows", 0)),
            int(data.get("invalid_rows", 0)),
            size_bytes,
            sha256,
            content_text,
            errors_json,
            int(data.get("revision") or 1),
            ts,
            int(data.get("updated_at") or ts),
        )
        async with self.db.transaction(immediate=True) as conn:
            await conn.execute(sql, params)
            if sha256:
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO dataset_snapshots
                        (sha256, content_text, line_count, byte_size, created_at_ms)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (sha256, content_text, row_count, size_bytes, ts),
                )
            async with conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)) as cur:
                row = await cur.fetchone()
        created = self.decode(dict(row) if row is not None else None)
        assert created is not None
        return created

    async def update(
        self,
        dataset_id: str,
        fields: dict[str, Any],
        *,
        expected_revision: int | None = None,
        require_revision: bool = False,
        expected_updated_at: int | None = None,
        expected_sha256: str | None = None,
    ) -> dict[str, Any] | None:
        if require_revision and expected_revision is None:
            raise PreconditionRequiredError("dataset")
        allowed = {
            "name",
            "format",
            "row_count",
            "valid_rows",
            "invalid_rows",
            "size_bytes",
            "sha256",
            "content_text",
            "validation_errors_json",
            "updated_at",
        }
        payload = dict(fields)
        if "validation_errors" in payload:
            payload["validation_errors_json"] = json.dumps(payload.pop("validation_errors"))

        async with self.db.transaction(immediate=True) as conn:
            async with conn.execute(
                "SELECT * FROM datasets WHERE id = ?",
                (dataset_id,),
            ) as cur:
                existing_row = await cur.fetchone()
            if existing_row is None:
                return None
            existing = self.decode(dict(existing_row))
            assert existing is not None

            existing_revision = int(existing.get("revision") or 1)
            existing_updated_at = int(existing["updated_at"])
            existing_sha256 = str(existing["sha256"])
            if expected_revision is not None and existing_revision != int(expected_revision):
                raise RevisionConflictError(
                    int(expected_revision),
                    existing_revision,
                    current=existing,
                    resource="dataset",
                )
            if expected_updated_at is not None and existing_updated_at != int(expected_updated_at):
                raise DatasetConflictError(current=existing)
            if expected_sha256 is not None and existing_sha256 != str(expected_sha256):
                raise DatasetConflictError(current=existing)

            requested_ts = int(payload.get("updated_at") or 0)
            payload["updated_at"] = max(now_ms(), requested_ts, existing_updated_at + 1)

            assignments: list[str] = []
            params: list[Any] = []
            for k, v in payload.items():
                if k in allowed:
                    assignments.append(f"{k} = ?")
                    params.append(v)
            if not assignments:
                return existing

            assignments.append("revision = revision + 1")

            where_clauses = ["id = ?"]
            params.append(dataset_id)
            if expected_revision is not None:
                where_clauses.append("revision = ?")
                params.append(int(expected_revision))
            if expected_updated_at is not None:
                where_clauses.append("updated_at = ?")
                params.append(int(expected_updated_at))
            if expected_sha256 is not None:
                where_clauses.append("sha256 = ?")
                params.append(str(expected_sha256))

            cur = await conn.execute(
                f"UPDATE datasets SET {', '.join(assignments)} WHERE {' AND '.join(where_clauses)}",
                params,
            )
            if cur.rowcount != 1:
                async with conn.execute(
                    "SELECT * FROM datasets WHERE id = ?",
                    (dataset_id,),
                ) as latest_cur:
                    latest_row = await latest_cur.fetchone()
                if latest_row is None:
                    return None
                latest = self.decode(dict(latest_row))
                assert latest is not None
                raise DatasetConflictError(current=latest)

            new_sha = str(payload.get("sha256") or existing_sha256)
            new_content = str(payload.get("content_text") if "content_text" in payload else existing.get("content_text") or "")
            new_rows = int(payload.get("row_count") if "row_count" in payload else existing.get("row_count") or 0)
            new_bytes = int(payload.get("size_bytes") if "size_bytes" in payload else existing.get("size_bytes") or 0)
            if new_sha:
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO dataset_snapshots
                        (sha256, content_text, line_count, byte_size, created_at_ms)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (new_sha, new_content, new_rows, new_bytes, int(payload["updated_at"])),
                )
            if existing_sha256 and existing_sha256 != new_sha:
                await conn.execute(
                    """
                    DELETE FROM dataset_snapshots
                    WHERE sha256 = ?
                      AND NOT EXISTS (SELECT 1 FROM batch_jobs WHERE dataset_snapshot_sha256 = ?)
                      AND NOT EXISTS (SELECT 1 FROM datasets WHERE sha256 = ?)
                    """,
                    (existing_sha256, existing_sha256, existing_sha256),
                )

            async with conn.execute(
                "SELECT * FROM datasets WHERE id = ?",
                (dataset_id,),
            ) as updated_cur:
                updated_row = await updated_cur.fetchone()
            return self.decode(dict(updated_row) if updated_row is not None else None)

    async def delete(
        self,
        dataset_id: str,
        *,
        expected_revision: int | None = None,
        require_revision: bool = False,
    ) -> bool:
        if require_revision and expected_revision is None:
            raise PreconditionRequiredError("dataset")
        async with self.db.transaction(immediate=True) as conn:
            async with conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)) as cur:
                row = await cur.fetchone()
            if row is None:
                return False
            existing = self.decode(dict(row))
            assert existing is not None
            actual_rev = int(existing.get("revision") or 1)
            if expected_revision is not None and actual_rev != int(expected_revision):
                raise RevisionConflictError(
                    int(expected_revision),
                    actual_rev,
                    current=existing,
                    resource="dataset",
                )
            old_sha = str(existing.get("sha256") or "")
            await conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
            if old_sha:
                await conn.execute(
                    """
                    DELETE FROM dataset_snapshots
                    WHERE sha256 = ?
                      AND NOT EXISTS (SELECT 1 FROM batch_jobs WHERE dataset_snapshot_sha256 = ?)
                      AND NOT EXISTS (SELECT 1 FROM datasets WHERE sha256 = ?)
                    """,
                    (old_sha, old_sha, old_sha),
                )
            return True


class SettingsRepository:
    """Persisted runtime settings with OCC, strict non-null validation, and self-healing reads."""

    META_KEY = "_meta_revision"

    NON_NULLABLE_KEYS: frozenset[str] = frozenset(
        {
            "watchdog_enabled",
            "idle_minutes",
            "gpu_busy_pct",
            "max_runtime_minutes",
            "auto_fallback",
            "fallback_chain",
            "auto_stop_on_drain",
            "queue_paused",
            "juicer_mode",
            "theme",
            "language",
            "estimated_cu_saved",
        }
    )

    def __init__(
        self,
        db: Database,
        defaults: dict[str, Any] | None = None,
        *,
        provider_scope: str = "mock",
    ) -> None:
        self.db = db
        self.defaults: dict[str, Any] = dict(defaults or {})
        self.provider_scope = provider_scope
        self.cached_cu_saved: float | None = None

    def _storage_key(self, key: str) -> str:
        """Namespace ALL scopes ('mock::*' and 'cli::*') so shared SQLite DBs stay isolated
        while unprefixed keys unambiguously identify pre-scope legacy settings to migrate!"""
        prefix = f"{self.provider_scope}::"
        return key if key.startswith(prefix) else f"{prefix}{key}"

    def _meta_key(self) -> str:
        return self._storage_key(self.META_KEY)

    def _unwrap_key(self, stored_key: str) -> str | None:
        """Return logical key if stored_key belongs to this provider_scope, else None."""
        prefix = f"{self.provider_scope}::"
        if not stored_key.startswith(prefix):
            return None
        return stored_key[len(prefix) :]

    def _validate_updates(self, updates: dict[str, Any]) -> dict[str, Any]:
        from ..providers.base import ConfigError

        cleaned: dict[str, Any] = {}
        for key, value in updates.items():
            if key in {"revision", self.META_KEY}:
                continue
            if key.startswith("_"):
                cleaned[key] = value
                continue
            if key in self.NON_NULLABLE_KEYS and value is None:
                raise ConfigError(f"Setting '{key}' cannot be null.", details={"field": key})
            if key in {"watchdog_enabled", "auto_fallback", "auto_stop_on_drain", "queue_paused"}:
                if not isinstance(value, bool):
                    raise ConfigError(f"Setting '{key}' must be a boolean.", details={"field": key})
                cleaned[key] = value
            elif key == "idle_minutes":
                if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) < 1 or int(value) > 720:
                    raise ConfigError("Setting 'idle_minutes' must be between 1 and 720.", details={"field": key})
                cleaned[key] = int(value)
            elif key == "gpu_busy_pct":
                if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) < 1 or int(value) > 100:
                    raise ConfigError("Setting 'gpu_busy_pct' must be between 1 and 100.", details={"field": key})
                cleaned[key] = int(value)
            elif key == "max_runtime_minutes":
                if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) < 1:
                    raise ConfigError("Setting 'max_runtime_minutes' must be >= 1.", details={"field": key})
                cleaned[key] = int(value)
            elif key in {"daily_cu_cap", "session_cu_cap"}:
                if value is None:
                    cleaned[key] = None
                elif isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) < 0:
                    raise ConfigError(f"Setting '{key}' must be null or >= 0.", details={"field": key})
                else:
                    cleaned[key] = _round_cu(float(value))
            elif key == "fallback_chain":
                if not isinstance(value, list):
                    raise ConfigError("Setting 'fallback_chain' must be a list of GPU IDs.", details={"field": key})
                normalized = [str(item).strip().upper() for item in value if str(item).strip()]
                invalid = [g for g in normalized if g not in GPU_BY_ID]
                if invalid:
                    raise ConfigError(
                        f"Unsupported accelerators in fallback_chain: {invalid}",
                        details={"field": key, "invalid": invalid},
                    )
                cleaned[key] = normalized
            elif key == "juicer_mode":
                if str(value) not in {"economy", "balanced", "fastest"}:
                    raise ConfigError("Setting 'juicer_mode' must be economy|balanced|fastest.", details={"field": key})
                cleaned[key] = str(value)
            elif key == "theme":
                if str(value) not in {"dark", "light"}:
                    raise ConfigError("Setting 'theme' must be dark|light.", details={"field": key})
                cleaned[key] = str(value)
            elif key == "language":
                if str(value) not in {"zh", "en"}:
                    raise ConfigError("Setting 'language' must be zh|en.", details={"field": key})
                cleaned[key] = str(value)
            elif key == "estimated_cu_saved":
                if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) < 0:
                    raise ConfigError("Setting 'estimated_cu_saved' must be >= 0.", details={"field": key})
                cleaned[key] = _round_cu(float(value))
            else:
                cleaned[key] = value
        return cleaned

    def _sanitize_read(self, raw: dict[str, Any]) -> dict[str, Any]:
        out = dict(self.defaults)
        out.update(raw)

        for key in ("watchdog_enabled", "auto_fallback", "auto_stop_on_drain", "queue_paused"):
            if not isinstance(out.get(key), bool):
                out[key] = bool(self.defaults.get(key, True if key != "queue_paused" else False))

        def _safe_int(k: str, fallback: int, lo: int, hi: int) -> int:
            v = out.get(k)
            if v is None or isinstance(v, bool):
                return fallback
            try:
                iv = int(v)
                return max(lo, min(hi, iv))
            except (TypeError, ValueError):
                return fallback

        out["idle_minutes"] = _safe_int("idle_minutes", int(self.defaults.get("idle_minutes", 45)), 1, 720)
        out["gpu_busy_pct"] = _safe_int("gpu_busy_pct", int(self.defaults.get("gpu_busy_pct", 5)), 1, 100)
        out["max_runtime_minutes"] = _safe_int(
            "max_runtime_minutes", int(self.defaults.get("max_runtime_minutes", 720)), 1, 10080
        )

        for cap_key in ("daily_cu_cap", "session_cu_cap"):
            v = out.get(cap_key)
            if v is not None:
                try:
                    fv = float(v)
                    out[cap_key] = _round_cu(max(0.0, fv))
                except (TypeError, ValueError):
                    out[cap_key] = self.defaults.get(cap_key)

        if not isinstance(out.get("fallback_chain"), list):
            out["fallback_chain"] = list(self.defaults.get("fallback_chain", ["G4", "A100", "L4", "T4"]))
        else:
            out["fallback_chain"] = [
                str(g).strip().upper()
                for g in out["fallback_chain"]
                if str(g).strip().upper() in GPU_BY_ID
            ]

        if out.get("juicer_mode") not in {"economy", "balanced", "fastest"}:
            out["juicer_mode"] = str(self.defaults.get("juicer_mode", "balanced"))
        if out.get("theme") not in {"dark", "light"}:
            out["theme"] = str(self.defaults.get("theme", "light"))
        if out.get("language") not in {"zh", "en"}:
            out["language"] = str(self.defaults.get("language", "zh"))

        try:
            saved = float(out.get("estimated_cu_saved") or 0.0)
            out["estimated_cu_saved"] = _round_cu(max(0.0, saved))
        except (TypeError, ValueError):
            out["estimated_cu_saved"] = 0.0

        return out

    async def ensure_defaults(self) -> None:
        ts = now_ms()
        meta_key = self._meta_key()
        async with self.db.transaction(immediate=True) as conn:
            # Round 7 P0-02: If this scope has not yet been initialized, migrate any pre-scope
            # unprefixed legacy rows (keys without '::') into this scope BEFORE writing defaults!
            async with conn.execute(
                "SELECT 1 FROM settings WHERE key = ?", (meta_key,)
            ) as cur:
                already_initialized = (await cur.fetchone()) is not None

            if not already_initialized:
                async with conn.execute(
                    "SELECT key, value_json, revision, updated_at FROM settings WHERE instr(key, '::') = 0"
                ) as cur:
                    legacy_rows = [dict(r) for r in await cur.fetchall()]
                if legacy_rows:
                    max_rev = 1
                    for lrow in legacy_rows:
                        lkey = str(lrow["key"])
                        lrev = int(lrow.get("revision") or 1)
                        max_rev = max(max_rev, lrev)
                        target_key = (
                            meta_key
                            if lkey in {self.META_KEY, "__meta__"}
                            else self._storage_key(lkey)
                        )
                        await conn.execute(
                            """
                            INSERT OR IGNORE INTO settings (key, value_json, revision, updated_at)
                            VALUES (?, ?, ?, ?)
                            """,
                            (
                                target_key,
                                lrow["value_json"],
                                lrev,
                                int(lrow.get("updated_at") or ts),
                            ),
                        )
                    await conn.execute(
                        """
                        INSERT OR IGNORE INTO settings (key, value_json, revision, updated_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (meta_key, json.dumps({"revision": max_rev}), max_rev, ts),
                    )

            await conn.execute(
                """
                INSERT OR IGNORE INTO settings (key, value_json, revision, updated_at)
                VALUES (?, ?, 1, ?)
                """,
                (meta_key, json.dumps({"revision": 1}), ts),
            )
            for key, value in self.defaults.items():
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO settings (key, value_json, revision, updated_at)
                    VALUES (?, ?, 1, ?)
                    """,
                    (self._storage_key(key), json.dumps(value), ts),
                )

    async def get_all(self, *, conn: aiosqlite.Connection | None = None) -> dict[str, Any]:
        if conn is not None:
            async with conn.execute("SELECT key, value_json, revision FROM settings") as cur:
                rows = [dict(r) for r in await cur.fetchall()]
        else:
            rows = await self.db.fetchall("SELECT key, value_json, revision FROM settings")

        raw: dict[str, Any] = {}
        revision = 1
        for row in rows:
            logical_key = self._unwrap_key(str(row["key"]))
            if logical_key is None:
                continue
            if logical_key == self.META_KEY:
                revision = int(row["revision"] or 1)
                continue
            if logical_key.startswith("_"):
                continue
            try:
                raw[logical_key] = json.loads(row["value_json"])
            except Exception:
                raw[logical_key] = row["value_json"]
        result = self._sanitize_read(raw)
        result["revision"] = revision
        saved_val = float(result.get("estimated_cu_saved") or 0.0)
        if self.cached_cu_saved is None or saved_val > self.cached_cu_saved:
            self.cached_cu_saved = saved_val
        return result

    async def get_value(
        self, key: str, default: Any = None, *, conn: aiosqlite.Connection | None = None
    ) -> Any:
        skey = self._storage_key(key)
        sql = "SELECT value_json FROM settings WHERE key = ?"
        if conn is not None:
            async with conn.execute(sql, (skey,)) as cur:
                row = await cur.fetchone()
        else:
            row = await self.db.fetchone(sql, (skey,))
        if row is None:
            return self.defaults.get(key, default)
        try:
            val = json.loads(row["value_json"])
            if key in self.NON_NULLABLE_KEYS and val is None:
                return self.defaults.get(key, default)
            return val
        except Exception:
            return default

    async def get_internal(
        self, key: str, default: Any = None, *, conn: aiosqlite.Connection | None = None
    ) -> Any:
        skey = self._storage_key(key)
        sql = "SELECT value_json FROM settings WHERE key = ?"
        if conn is not None:
            async with conn.execute(sql, (skey,)) as cur:
                row = await cur.fetchone()
        else:
            row = await self.db.fetchone(sql, (skey,))
        if row is None:
            return default
        try:
            return json.loads(row["value_json"])
        except Exception:
            return default

    async def set_internal(
        self, key: str, value: Any, *, conn: aiosqlite.Connection | None = None
    ) -> None:
        ts = now_ms()
        skey = self._storage_key(key)
        sql = """
            INSERT INTO settings (key, value_json, revision, updated_at)
            VALUES (?, ?, 1, ?)
            ON CONFLICT(key) DO UPDATE SET
                value_json = excluded.value_json,
                updated_at = excluded.updated_at
        """
        params = (skey, json.dumps(value), ts)
        if conn is not None:
            await conn.execute(sql, params)
        else:
            await self.db.execute_write(sql, params)

    async def delete_internal(
        self, key: str, *, conn: aiosqlite.Connection | None = None
    ) -> None:
        skey = self._storage_key(key)
        if conn is not None:
            await conn.execute("DELETE FROM settings WHERE key = ?", (skey,))
        else:
            await self.db.execute_write("DELETE FROM settings WHERE key = ?", (skey,))

    async def patch(
        self,
        updates: dict[str, Any],
        *,
        expected_revision: int | None = None,
        require_revision: bool = False,
    ) -> dict[str, Any]:
        if require_revision and expected_revision is None:
            raise PreconditionRequiredError("settings")
        cleaned = self._validate_updates(updates)
        ts = now_ms()
        meta_key = self._meta_key()
        async with self.db.transaction(immediate=True) as conn:
            async with conn.execute(
                "SELECT revision FROM settings WHERE key = ?", (meta_key,)
            ) as cur:
                meta = await cur.fetchone()
            current_rev = int(meta["revision"]) if meta else 1

            if expected_revision is not None and expected_revision != current_rev:
                current_snapshot = await self.get_all(conn=conn)
                raise RevisionConflictError(
                    expected_revision,
                    current_rev,
                    current=current_snapshot,
                    resource="settings",
                )

            new_rev = current_rev + 1
            await conn.execute(
                """
                INSERT INTO settings (key, value_json, revision, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    revision = excluded.revision,
                    updated_at = excluded.updated_at
                """,
                (meta_key, json.dumps({"revision": new_rev}), new_rev, ts),
            )
            for key, value in cleaned.items():
                await conn.execute(
                    """
                    INSERT INTO settings (key, value_json, revision, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        revision = excluded.revision,
                        updated_at = excluded.updated_at
                    """,
                    (self._storage_key(key), json.dumps(value), new_rev, ts),
                )
            return await self.get_all(conn=conn)

    async def increment_cu_saved(
        self, delta_cu: float, *, credit_key: str | None = None
    ) -> float:
        """Idempotently credit estimated CU saved scoped to provider_scope."""
        if delta_cu <= 0:
            val = await self.get_value("estimated_cu_saved", 0.0)
            return _round_cu(val)
        ts = now_ms()
        saved_key = self._storage_key("estimated_cu_saved")
        async with self.db.transaction(immediate=True) as conn:
            if credit_key:
                marker = f"_cu_saved_credit:{credit_key}"
                smarker = self._storage_key(marker)
                async with conn.execute(
                    "SELECT 1 FROM settings WHERE key = ?", (smarker,)
                ) as cur:
                    if await cur.fetchone() is not None:
                        return _round_cu(
                            await self.get_value("estimated_cu_saved", 0.0, conn=conn)
                        )
                await self.set_internal(marker, {"delta": _round_cu(delta_cu), "ts": ts}, conn=conn)

            current = _round_cu(await self.get_value("estimated_cu_saved", 0.0, conn=conn))
            updated = _round_cu(current + delta_cu)
            await conn.execute(
                """
                INSERT INTO settings (key, value_json, revision, updated_at)
                VALUES (?, ?, 1, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    revision = settings.revision + 1,
                    updated_at = excluded.updated_at
                """,
                (saved_key, json.dumps(updated), ts),
            )
            self.cached_cu_saved = updated
            return updated


class EventLogsRepository:
    """Append-only mode- & owner-scoped queries for `event_logs`."""

    def __init__(self, db: Database, *, default_scope: str = "mock") -> None:
        self.db = db
        self.default_scope = default_scope

    def _scope(self, provider_scope: str | None) -> str:
        return self.default_scope if provider_scope is None else provider_scope

    @staticmethod
    def decode(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        try:
            parsed = json.loads(out.get("payload_json") or "{}")
            out["payload"] = parsed if isinstance(parsed, dict) else {}
        except Exception:
            out["payload"] = {}
        return out

    async def append(
        self,
        *,
        level: str,
        event_type: str,
        message: str,
        entity_id: str | None = None,
        owner: str | None = None,
        provider_scope: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ts = now_ms()
        safe_level = level if level in {"info", "warn", "error", "success"} else "info"
        scope = self._scope(provider_scope)
        payload_dict = dict(payload or {})
        effective_owner = owner or (
            str(payload_dict["owner"]) if payload_dict.get("owner") else None
        )
        if effective_owner and "owner" not in payload_dict:
            payload_dict["owner"] = effective_owner
        payload_json = json.dumps(payload_dict, default=str)
        async with self.db.transaction(immediate=True) as conn:
            cur = await conn.execute(
                """
                INSERT INTO event_logs (created_at, level, type, entity_id, owner, provider_scope, message, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, safe_level, event_type, entity_id, effective_owner, scope, message, payload_json),
            )
            row_id = int(cur.lastrowid or 0)
            async with conn.execute("SELECT * FROM event_logs WHERE id = ?", (row_id,)) as sel:
                row = await sel.fetchone()
        decoded = self.decode(dict(row) if row is not None else None)
        assert decoded is not None
        return decoded

    async def list_after(
        self,
        after_id: int = 0,
        limit: int = 100,
        *,
        owner: str | None = None,
        provider_scope: str | None = None,
    ) -> list[dict[str, Any]]:
        scope = self._scope(provider_scope)
        if owner is not None:
            # Round 12 P2 NEW-03: Exclude foreign-owner & foreign-entity events BEFORE SQL LIMIT on replay too!
            rows = await self.db.fetchall(
                """
                SELECT * FROM event_logs
                WHERE id > ? AND provider_scope = ?
                  AND (
                      owner = ?
                      OR (
                          owner IS NULL
                          AND (
                              entity_id IS NULL
                              OR entity_id IN (SELECT id FROM sessions_ledger WHERE owner = ?)
                              OR entity_id IN (SELECT id FROM batch_jobs WHERE owner = ?)
                              OR entity_id IN (SELECT id FROM datasets WHERE owner = ?)
                              OR (
                                  entity_id NOT IN (SELECT id FROM sessions_ledger)
                                  AND entity_id NOT IN (SELECT id FROM batch_jobs)
                                  AND entity_id NOT IN (SELECT id FROM datasets)
                              )
                          )
                      )
                  )
                ORDER BY id ASC LIMIT ?
                """,
                (after_id, scope, owner, owner, owner, owner, limit),
            )
        else:
            rows = await self.db.fetchall(
                "SELECT * FROM event_logs WHERE id > ? AND provider_scope = ? ORDER BY id ASC LIMIT ?",
                (after_id, scope, limit),
            )
        return [self.decode(r) for r in rows if r is not None]  # type: ignore[misc]

    async def list_recent(
        self,
        limit: int = 50,
        *,
        owner: str | None = None,
        provider_scope: str | None = None,
    ) -> list[dict[str, Any]]:
        scope = self._scope(provider_scope)
        if owner is not None:
            # Round 10 P2 R8-05: Filter out foreign-owner AND foreign-entity events BEFORE SQL LIMIT!
            rows = await self.db.fetchall(
                """
                SELECT * FROM event_logs
                WHERE provider_scope = ?
                  AND (
                      owner = ?
                      OR (
                          owner IS NULL
                          AND (
                              entity_id IS NULL
                              OR entity_id IN (SELECT id FROM sessions_ledger WHERE owner = ?)
                              OR entity_id IN (SELECT id FROM batch_jobs WHERE owner = ?)
                              OR entity_id IN (SELECT id FROM datasets WHERE owner = ?)
                              OR (
                                  entity_id NOT IN (SELECT id FROM sessions_ledger)
                                  AND entity_id NOT IN (SELECT id FROM batch_jobs)
                                  AND entity_id NOT IN (SELECT id FROM datasets)
                              )
                          )
                      )
                  )
                ORDER BY id DESC LIMIT ?
                """,
                (scope, owner, owner, owner, owner, limit),
            )
        else:
            rows = await self.db.fetchall(
                "SELECT * FROM event_logs WHERE provider_scope = ? ORDER BY id DESC LIMIT ?",
                (scope, limit),
            )
        rows.reverse()
        return [self.decode(r) for r in rows if r is not None]  # type: ignore[misc]

    async def get_watermark(self, *, provider_scope: str | None = None) -> int:
        scope = self._scope(provider_scope)
        row = await self.db.fetchone(
            "SELECT COALESCE(MAX(id), 0) AS wm FROM event_logs WHERE provider_scope = ?",
            (scope,),
        )
        return int(row["wm"] if row else 0)

    async def get_oldest_id(self, *, provider_scope: str | None = None) -> int:
        scope = self._scope(provider_scope)
        row = await self.db.fetchone(
            "SELECT COALESCE(MIN(id), 0) AS oldest FROM event_logs WHERE provider_scope = ?",
            (scope,),
        )
        return int(row["oldest"] if row else 0)


class DatasetSnapshotsRepository:
    """Content-addressed immutable dataset snapshot store (`dataset_snapshots`)."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def put(
        self,
        content_text: str,
        *,
        sha256: str | None = None,
        line_count: int | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any]:
        raw = content_text or ""
        raw_bytes = raw.encode("utf-8")
        digest = sha256 or hashlib.sha256(raw_bytes).hexdigest()
        lines = line_count if line_count is not None else len([ln for ln in raw.splitlines() if ln.strip()])
        ts = now_ms()
        sql = """
            INSERT OR IGNORE INTO dataset_snapshots
                (sha256, content_text, line_count, byte_size, created_at_ms)
            VALUES (?, ?, ?, ?, ?)
        """
        params = (digest, raw, int(lines), len(raw_bytes), ts)
        if conn is not None:
            await conn.execute(sql, params)
            async with conn.execute(
                "SELECT * FROM dataset_snapshots WHERE sha256 = ?", (digest,)
            ) as cur:
                row = await cur.fetchone()
                return dict(row) if row is not None else {
                    "sha256": digest,
                    "content_text": raw,
                    "line_count": int(lines),
                    "byte_size": len(raw_bytes),
                    "created_at_ms": ts,
                }
        async with self.db.transaction(immediate=True) as tx_conn:
            await tx_conn.execute(sql, params)
            async with tx_conn.execute(
                "SELECT * FROM dataset_snapshots WHERE sha256 = ?", (digest,)
            ) as cur:
                row = await cur.fetchone()
                assert row is not None
                return dict(row)

    async def get(
        self, sha256: str, *, conn: aiosqlite.Connection | None = None
    ) -> dict[str, Any] | None:
        sql = "SELECT * FROM dataset_snapshots WHERE sha256 = ?"
        if conn is not None:
            async with conn.execute(sql, (sha256,)) as cur:
                row = await cur.fetchone()
                return dict(row) if row is not None else None
        return await self.db.fetchone(sql, (sha256,))


class UserQuotasRepository:
    """OCC-protected pure compute policy projection (`user_quotas`, `user_quota_accelerators`, `quota_audit_log`)."""

    def __init__(self, db: Database, *, default_scope: str = "mock") -> None:
        self.db = db
        self.default_scope = default_scope

    async def _load_accelerators(
        self, owner: str, conn: aiosqlite.Connection | None = None
    ) -> tuple[str, ...]:
        sql = "SELECT accelerator FROM user_quota_accelerators WHERE owner = ? ORDER BY accelerator ASC"
        if conn is not None:
            async with conn.execute(sql, (owner,)) as cur:
                rows = await cur.fetchall()
        else:
            rows = await self.db.fetchall(sql, (owner,))
        return tuple(str(r["accelerator"]).upper() for r in rows)

    def _row_to_dict(
        self, row: dict[str, Any], accelerators: tuple[str, ...]
    ) -> dict[str, Any]:
        return {
            "owner": str(row["owner"]),
            "compute_enabled": bool(row.get("compute_enabled", 0)),
            "plan_name": str(row.get("plan_name") or "learner"),
            "daily_cu_cap_uc": int(row["daily_cu_cap_uc"]) if row.get("daily_cu_cap_uc") is not None else None,
            "period_cu_cap_uc": int(row["period_cu_cap_uc"]) if row.get("period_cu_cap_uc") is not None else None,
            "session_cu_cap_uc": int(row["session_cu_cap_uc"]) if row.get("session_cu_cap_uc") is not None else None,
            "allowed_accelerators": list(accelerators),
            "max_concurrent_sessions": int(row.get("max_concurrent_sessions") if row.get("max_concurrent_sessions") is not None else 1),
            "max_idle_minutes": int(row["max_idle_minutes"]) if row.get("max_idle_minutes") is not None else None,
            "max_runtime_minutes": int(row["max_runtime_minutes"]) if row.get("max_runtime_minutes") is not None else None,
            "expires_at_ms": int(row["expires_at_ms"]) if row.get("expires_at_ms") is not None else None,
            "access_epoch": int(row.get("access_epoch") or 1),
            "source_revision": int(row.get("source_revision") or 1),
            "policy_payload_hash": str(row.get("policy_payload_hash") or ""),
            "revision": int(row.get("revision") or 1),
            "policy_source": str(row.get("policy_source") or "core"),
            "updated_by": str(row.get("updated_by") or "system"),
            "updated_at_ms": int(row.get("updated_at_ms") or 0),
        }

    @staticmethod
    def dict_to_profile(record: dict[str, Any]) -> QuotaProfile:
        return QuotaProfile(
            compute_enabled=bool(record.get("compute_enabled", False)),
            plan_name=str(record.get("plan_name") or "learner"),
            daily_cu_cap_uc=record.get("daily_cu_cap_uc"),
            period_cu_cap_uc=record.get("period_cu_cap_uc"),
            session_cu_cap_uc=record.get("session_cu_cap_uc"),
            allowed_accelerators=tuple(
                str(a).strip().upper()
                for a in (record.get("allowed_accelerators") or ())
                if str(a).strip()
            ),
            max_concurrent_sessions=int(record.get("max_concurrent_sessions") if record.get("max_concurrent_sessions") is not None else 1),
            max_idle_minutes=record.get("max_idle_minutes"),
            max_runtime_minutes=record.get("max_runtime_minutes"),
            expires_at_ms=record.get("expires_at_ms"),
            access_epoch=int(record.get("access_epoch") or 1),
            source_revision=int(record.get("source_revision") or 1),
            policy_payload_hash=str(record.get("policy_payload_hash") or ""),
        )

    async def get(
        self, owner: str, *, conn: aiosqlite.Connection | None = None
    ) -> dict[str, Any] | None:
        sql = "SELECT * FROM user_quotas WHERE owner = ?"
        if conn is not None:
            async with conn.execute(sql, (owner,)) as cur:
                row = await cur.fetchone()
                raw = dict(row) if row is not None else None
        else:
            raw = await self.db.fetchone(sql, (owner,))
        if raw is None:
            return None
        accs = await self._load_accelerators(owner, conn=conn)
        return self._row_to_dict(raw, accs)

    async def get_profile(
        self, owner: str, *, conn: aiosqlite.Connection | None = None
    ) -> QuotaProfile | None:
        rec = await self.get(owner, conn=conn)
        return self.dict_to_profile(rec) if rec is not None else None

    async def list_all(self, *, limit: int = 500) -> list[dict[str, Any]]:
        rows = await self.db.fetchall(
            "SELECT * FROM user_quotas ORDER BY updated_at_ms DESC, owner ASC LIMIT ?",
            (limit,),
        )
        if not rows:
            return []
        owners = [str(r["owner"]) for r in rows]
        acc_map: dict[str, list[str]] = {}
        if len(owners) <= 900:
            placeholders = ",".join("?" for _ in owners)
            acc_rows = await self.db.fetchall(
                f"SELECT owner, accelerator FROM user_quota_accelerators "
                f"WHERE owner IN ({placeholders}) ORDER BY owner ASC, accelerator ASC",
                tuple(owners),
            )
        else:
            acc_rows = await self.db.fetchall(
                "SELECT owner, accelerator FROM user_quota_accelerators "
                "ORDER BY owner ASC, accelerator ASC"
            )
        for ar in acc_rows:
            acc_map.setdefault(str(ar["owner"]), []).append(str(ar["accelerator"]).upper())
        return [
            self._row_to_dict(r, tuple(acc_map.get(str(r["owner"]), ())))
            for r in rows
        ]

    async def list_audit(
        self, *, owner: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        if owner is not None:
            rows = await self.db.fetchall(
                "SELECT * FROM quota_audit_log WHERE owner = ? ORDER BY id DESC LIMIT ?",
                (owner, limit),
            )
        else:
            rows = await self.db.fetchall(
                "SELECT * FROM quota_audit_log ORDER BY id DESC LIMIT ?",
                (limit,),
            )
        return [dict(r) for r in rows]

    async def _write_policy_row(
        self,
        conn: aiosqlite.Connection,
        *,
        owner: str,
        profile: QuotaProfile,
        new_revision: int,
        policy_source: str,
        updated_by: str,
        ts: int,
        action: str,
        before: dict[str, Any] | None,
        reason: str | None,
    ) -> dict[str, Any]:
        normalized_profile = profile.with_computed_hash()
        await conn.execute(
            """
            INSERT INTO user_quotas (
                owner, compute_enabled, plan_name, daily_cu_cap_uc, period_cu_cap_uc,
                session_cu_cap_uc, max_concurrent_sessions, max_idle_minutes,
                max_runtime_minutes, expires_at_ms, access_epoch, source_revision,
                policy_payload_hash, revision, policy_source, updated_by, updated_at_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(owner) DO UPDATE SET
                compute_enabled = excluded.compute_enabled,
                plan_name = excluded.plan_name,
                daily_cu_cap_uc = excluded.daily_cu_cap_uc,
                period_cu_cap_uc = excluded.period_cu_cap_uc,
                session_cu_cap_uc = excluded.session_cu_cap_uc,
                max_concurrent_sessions = excluded.max_concurrent_sessions,
                max_idle_minutes = excluded.max_idle_minutes,
                max_runtime_minutes = excluded.max_runtime_minutes,
                expires_at_ms = excluded.expires_at_ms,
                access_epoch = excluded.access_epoch,
                source_revision = excluded.source_revision,
                policy_payload_hash = excluded.policy_payload_hash,
                revision = excluded.revision,
                policy_source = excluded.policy_source,
                updated_by = excluded.updated_by,
                updated_at_ms = excluded.updated_at_ms
            """,
            (
                owner,
                1 if normalized_profile.compute_enabled else 0,
                normalized_profile.plan_name,
                normalized_profile.daily_cu_cap_uc,
                normalized_profile.period_cu_cap_uc,
                normalized_profile.session_cu_cap_uc,
                int(normalized_profile.max_concurrent_sessions),
                normalized_profile.max_idle_minutes,
                normalized_profile.max_runtime_minutes,
                normalized_profile.expires_at_ms,
                int(normalized_profile.access_epoch),
                int(normalized_profile.source_revision),
                normalized_profile.policy_payload_hash,
                int(new_revision),
                policy_source,
                updated_by,
                ts,
            ),
        )
        await conn.execute("DELETE FROM user_quota_accelerators WHERE owner = ?", (owner,))
        for acc in normalized_profile.normalized_accelerators():
            await conn.execute(
                "INSERT INTO user_quota_accelerators (owner, accelerator) VALUES (?, ?)",
                (owner, acc),
            )
        after = await self.get(owner, conn=conn)
        assert after is not None
        await conn.execute(
            """
            INSERT INTO quota_audit_log (owner, actor, action, before_json, after_json, reason, created_at_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                owner,
                updated_by,
                action,
                json.dumps(before) if before is not None else None,
                json.dumps(after),
                reason,
                ts,
            ),
        )
        return after

    async def upsert_with_occ(
        self,
        owner: str,
        profile: QuotaProfile,
        *,
        expected_revision: int | None = None,
        require_revision: bool = False,
        unfreeze: bool = False,
        actor: str = "admin",
        policy_source: str = "core",
        reason: str | None = None,
    ) -> dict[str, Any]:
        """OCC-guarded quota policy upsert (428 if missing expected_revision when required, 409 on mismatch/implicit unfreeze)."""
        if require_revision and expected_revision is None:
            raise PreconditionRequiredError("user_quota")

        ts = now_ms()
        async with self.db.transaction(immediate=True) as conn:
            existing = await self.get(owner, conn=conn)
            current_rev = int(existing["revision"]) if existing is not None else 0
            if expected_revision is not None and int(expected_revision) != current_rev:
                raise RevisionConflictError(
                    int(expected_revision),
                    current_rev,
                    current=existing,
                    resource="user_quota",
                )
            if existing is not None:
                prev_enabled = bool(existing.get("compute_enabled", 0))
                prev_epoch = int(existing.get("access_epoch") or 1)
                prev_src = str(existing.get("policy_source") or "core")
                if (
                    not prev_enabled
                    and bool(profile.compute_enabled)
                    and not unfreeze
                    and (prev_epoch > 1 or prev_src == "plugin")
                ):
                    raise RevisionConflictError(
                        prev_epoch,
                        prev_epoch,
                        current=existing,
                        resource="user_quota",
                    )
            new_rev = current_rev + 1
            eff_profile = QuotaProfile(
                compute_enabled=profile.compute_enabled,
                plan_name=profile.plan_name,
                daily_cu_cap_uc=profile.daily_cu_cap_uc,
                period_cu_cap_uc=profile.period_cu_cap_uc,
                session_cu_cap_uc=profile.session_cu_cap_uc,
                allowed_accelerators=profile.normalized_accelerators(),
                max_concurrent_sessions=profile.max_concurrent_sessions,
                max_idle_minutes=profile.max_idle_minutes,
                max_runtime_minutes=profile.max_runtime_minutes,
                expires_at_ms=profile.expires_at_ms,
                access_epoch=max(
                    int(profile.access_epoch),
                    int(existing["access_epoch"]) if existing is not None else 1,
                ),
                source_revision=max(
                    int(profile.source_revision),
                    (int(existing["source_revision"]) + 1) if existing is not None else 1,
                ),
            ).with_computed_hash()
            return await self._write_policy_row(
                conn,
                owner=owner,
                profile=eff_profile,
                new_revision=new_rev,
                policy_source=policy_source,
                updated_by=actor,
                ts=ts,
                action="upsert_occ",
                before=existing,
                reason=reason,
            )

    async def project_policy(
        self,
        projection: ComputePolicyProjection,
        *,
        reason: str | None = None,
    ) -> tuple[PolicyProjectionDecision, dict[str, Any] | None]:
        """Apply replay-proof `(source_revision, access_epoch, policy_payload_hash)` policy projection."""
        ts = int(projection.updated_at_ms or now_ms())
        incoming = projection.profile.with_computed_hash()
        async with self.db.transaction(immediate=True) as conn:
            existing = await self.get(projection.owner, conn=conn)
            existing_profile = self.dict_to_profile(existing) if existing is not None else None
            decision = evaluate_policy_projection_transition(
                existing_profile,
                incoming,
                unfreeze=projection.unfreeze,
            )
            if not decision.accepted:
                return decision, existing
            if decision.outcome == "idempotent_noop":
                return decision, existing

            new_rev = (int(existing["revision"]) + 1) if existing is not None else 1
            saved = await self._write_policy_row(
                conn,
                owner=projection.owner,
                profile=incoming,
                new_revision=new_rev,
                policy_source=projection.policy_source,
                updated_by=projection.updated_by,
                ts=ts,
                action="project_policy",
                before=existing,
                reason=reason or decision.reason,
            )
            return decision, saved

    async def freeze_owner_policy(
        self,
        owner: str,
        *,
        actor: str = "admin",
        reason: str = "compute_revoked",
        terminate_compute: bool = True,
        provider_scope: str | None = None,
    ) -> dict[str, Any]:
        """Core-First atomic freeze: bump BOTH access_epoch & source_revision, block queued jobs, write core_outbox."""
        ts = now_ms()
        scope = self.default_scope if provider_scope is None else provider_scope
        async with self.db.transaction(immediate=True) as conn:
            existing = await self.get(owner, conn=conn)
            existing_profile = self.dict_to_profile(existing) if existing is not None else None
            frozen_profile = build_frozen_quota_profile(existing_profile)
            new_rev = (int(existing["revision"]) + 1) if existing is not None else 1
            saved = await self._write_policy_row(
                conn,
                owner=owner,
                profile=frozen_profile,
                new_revision=new_rev,
                policy_source="core",
                updated_by=actor,
                ts=ts,
                action="freeze_revoke",
                before=existing,
                reason=reason,
            )
            blocked_jobs = await conn.execute(
                """
                UPDATE batch_jobs
                SET status = 'BLOCKED_QUOTA',
                    error = ?,
                    progress_seq = progress_seq + 1
                WHERE provider_scope = ?
                  AND owner = ?
                  AND status IN ('QUEUED', 'WAITING_GPU')
                """,
                (reason, scope, owner),
            )
            dedupe_key = f"revoke:{owner}:{frozen_profile.access_epoch}"
            if terminate_compute:
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO core_outbox (
                        topic, owner, dedupe_key, payload_json, status, attempt_count,
                        next_attempt_at_ms, created_at_ms, updated_at_ms
                    ) VALUES (?, ?, ?, ?, 'PENDING', 0, ?, ?, ?)
                    """,
                    (
                        "REVOKE_OWNER_TERMINATE",
                        owner,
                        dedupe_key,
                        json.dumps(
                            {
                                "owner": owner,
                                "access_epoch": frozen_profile.access_epoch,
                                "source_revision": frozen_profile.source_revision,
                                "reason": reason,
                                "actor": actor,
                            }
                        ),
                        ts,
                        ts,
                        ts,
                    ),
                )
            saved["blocked_jobs_count"] = int(blocked_jobs.rowcount or 0)
            saved["outbox_dedupe_key"] = dedupe_key
            return saved


class OperationsRepository:
    """Canonical asynchronous operations ledger (`operations`)."""

    def __init__(self, db: Database, *, default_scope: str = "mock") -> None:
        self.db = db
        self.default_scope = default_scope

    def _scope(self, provider_scope: str | None) -> str:
        return self.default_scope if provider_scope is None else provider_scope

    @staticmethod
    def decode(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["operation_id"] = str(out["id"])
        out["access_revoked"] = bool(out.get("access_revoked", 0))
        out["all_confirmed_stopped"] = bool(out.get("all_confirmed_stopped", 0))
        out["billing_may_continue"] = bool(out.get("billing_may_continue", 0))
        out["cleanup_pending"] = out.get("status") == "CLEANUP_PENDING"
        out["session_id"] = out.get("target_session_id")
        try:
            parsed = json.loads(out.get("result_json") or "{}")
            out["result"] = parsed if isinstance(parsed, dict) else {}
        except Exception:
            out["result"] = {}
        return out

    async def create(
        self,
        *,
        owner: str,
        op_type: str,
        status: str = "PENDING",
        target_session_id: str | None = None,
        access_revoked: bool = False,
        all_confirmed_stopped: bool = False,
        billing_may_continue: bool = True,
        result: dict[str, Any] | None = None,
        error_code: str | None = None,
        operation_id: str | None = None,
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any]:
        op_id = operation_id or f"op_{uuid.uuid4().hex[:14]}"
        scope = self._scope(provider_scope)
        ts = now_ms()
        params = (
            op_id,
            scope,
            owner,
            op_type,
            target_session_id,
            status,
            1 if access_revoked else 0,
            1 if all_confirmed_stopped else 0,
            1 if billing_may_continue else 0,
            json.dumps(result or {}, default=str),
            error_code,
            ts,
            ts,
        )
        sql = """
            INSERT INTO operations (
                id, provider_scope, owner, op_type, target_session_id, status,
                access_revoked, all_confirmed_stopped, billing_may_continue,
                result_json, error_code, created_at_ms, updated_at_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        if conn is not None:
            await conn.execute(sql, params)
            created = await self.get(op_id, provider_scope=scope, conn=conn)
        else:
            async with self.db.transaction(immediate=True) as tx_conn:
                await tx_conn.execute(sql, params)
                created = await self.get(op_id, provider_scope=scope, conn=tx_conn)
        assert created is not None
        return created

    async def get(
        self,
        operation_id: str,
        *,
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any] | None:
        scope = self._scope(provider_scope)
        sql = "SELECT * FROM operations WHERE id = ? AND provider_scope = ?"
        if conn is not None:
            async with conn.execute(sql, (operation_id, scope)) as cur:
                row = await cur.fetchone()
                return self.decode(dict(row) if row is not None else None)
        return self.decode(await self.db.fetchone(sql, (operation_id, scope)))

    async def update(
        self,
        operation_id: str,
        fields: dict[str, Any],
        *,
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any] | None:
        scope = self._scope(provider_scope)
        allowed = {
            "target_session_id",
            "status",
            "access_revoked",
            "all_confirmed_stopped",
            "billing_may_continue",
            "result_json",
            "error_code",
        }
        payload = dict(fields)
        if "result" in payload:
            payload["result_json"] = json.dumps(payload.pop("result") or {}, default=str)
        for bcol in ("access_revoked", "all_confirmed_stopped", "billing_may_continue"):
            if bcol in payload:
                payload[bcol] = 1 if payload[bcol] else 0
        assignments = ["updated_at_ms = ?"]
        params: list[Any] = [now_ms()]
        for k, v in payload.items():
            if k in allowed:
                assignments.append(f"{k} = ?")
                params.append(v)
        params.extend([operation_id, scope])
        sql = f"UPDATE operations SET {', '.join(assignments)} WHERE id = ? AND provider_scope = ?"
        if conn is not None:
            cur = await conn.execute(sql, params)
            if cur.rowcount == 0:
                return None
            return await self.get(operation_id, provider_scope=scope, conn=conn)
        async with self.db.transaction(immediate=True) as tx_conn:
            cur = await tx_conn.execute(sql, params)
            if cur.rowcount == 0:
                return None
            return await self.get(operation_id, provider_scope=scope, conn=tx_conn)

    async def upsert_targets(
        self,
        operation_id: str,
        session_ids: Sequence[str],
        *,
        status: str = "PENDING",
        updated_at_ms: int | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> None:
        """Record or update per-session operation_targets rows for multi-session operations."""
        unique_ids = list(dict.fromkeys(str(sid) for sid in session_ids if sid))
        if not unique_ids:
            return
        ts = int(updated_at_ms) if updated_at_ms is not None else now_ms()
        sql = """
            INSERT INTO operation_targets (operation_id, session_id, status, updated_at_ms)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(operation_id, session_id) DO UPDATE SET
                status = excluded.status,
                updated_at_ms = excluded.updated_at_ms
        """
        if conn is not None:
            for sid in unique_ids:
                await conn.execute(sql, (operation_id, sid, status, ts))
            return
        async with self.db.transaction(immediate=True) as tx_conn:
            for sid in unique_ids:
                await tx_conn.execute(sql, (operation_id, sid, status, ts))

    async def reconcile_session_verified_stopped(
        self,
        session_id: str,
        *,
        provider_scope: str | None = None,
        updated_at_ms: int | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> int:
        """Reconcile single- and multi-session PENDING/CLEANUP_PENDING operations targeting `session_id` to VERIFIED_STOPPED."""
        scope = self._scope(provider_scope)
        ts = int(updated_at_ms) if updated_at_ms is not None else now_ms()
        direct_sql = """
            UPDATE operations
            SET status = 'VERIFIED_STOPPED',
                all_confirmed_stopped = 1,
                billing_may_continue = 0,
                error_code = NULL,
                updated_at_ms = ?
            WHERE provider_scope = ?
              AND target_session_id = ?
              AND status IN ('PENDING', 'CLEANUP_PENDING')
        """
        targets_sql = """
            UPDATE operation_targets
            SET status = 'VERIFIED_STOPPED',
                updated_at_ms = ?
            WHERE session_id = ?
              AND status IN ('PENDING', 'CLEANUP_PENDING')
        """
        promote_parent_sql = """
            UPDATE operations
            SET status = 'VERIFIED_STOPPED',
                all_confirmed_stopped = 1,
                billing_may_continue = 0,
                error_code = NULL,
                updated_at_ms = ?
            WHERE provider_scope = ?
              AND status IN ('PENDING', 'CLEANUP_PENDING')
              AND EXISTS (
                  SELECT 1 FROM operation_targets ot
                  WHERE ot.operation_id = operations.id AND ot.session_id = ?
              )
              AND NOT EXISTS (
                  SELECT 1 FROM operation_targets ot2
                  WHERE ot2.operation_id = operations.id AND ot2.status != 'VERIFIED_STOPPED'
              )
        """

        async def _run(c: aiosqlite.Connection) -> int:
            cur1 = await c.execute(direct_sql, (ts, scope, session_id))
            await c.execute(targets_sql, (ts, session_id))
            cur2 = await c.execute(promote_parent_sql, (ts, scope, session_id))
            return int(cur1.rowcount or 0) + int(cur2.rowcount or 0)

        if conn is not None:
            return await _run(conn)
        async with self.db.transaction(immediate=True) as tx_conn:
            return await _run(tx_conn)

    async def reconcile_stop_all_verified_empty(
        self,
        *,
        provider_scope: str | None = None,
        updated_at_ms: int | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> int:
        """CRIT-P0-02: Reconcile stale/targetless PENDING or CLEANUP_PENDING stop_all operations once empty inventory is authoritatively verified."""
        scope = self._scope(provider_scope)
        ts = int(updated_at_ms) if updated_at_ms is not None else now_ms()
        sql_ops = """
            UPDATE operations
            SET status = 'VERIFIED_STOPPED',
                all_confirmed_stopped = 1,
                billing_may_continue = 0,
                error_code = NULL,
                updated_at_ms = ?
            WHERE provider_scope = ?
              AND op_type = 'stop_all'
              AND status IN ('PENDING', 'CLEANUP_PENDING')
              AND NOT EXISTS (
                  SELECT 1 FROM sessions_ledger sl
                  WHERE sl.provider_scope = ?
                    AND sl.external_unmanaged = 0
                    AND sl.status IN ('STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING')
              )
        """
        sql_orphans = """
            UPDATE operations
            SET status = 'VERIFIED_STOPPED',
                all_confirmed_stopped = 1,
                billing_may_continue = 0,
                error_code = NULL,
                updated_at_ms = ?
            WHERE provider_scope = ?
              AND target_session_id IS NOT NULL
              AND status IN ('PENDING', 'CLEANUP_PENDING')
              AND EXISTS (
                  SELECT 1 FROM sessions_ledger sl
                  WHERE sl.id = operations.target_session_id
                    AND sl.provider_scope = operations.provider_scope
                    AND sl.status IN ('STOPPED', 'ERROR')
              )
        """

        async def _run(c: aiosqlite.Connection) -> int:
            cur1 = await c.execute(sql_ops, (ts, scope, scope))
            cur2 = await c.execute(sql_orphans, (ts, scope))
            return int(cur1.rowcount or 0) + int(cur2.rowcount or 0)

        if conn is not None:
            return await _run(conn)
        async with self.db.transaction(immediate=True) as tx_conn:
            return await _run(tx_conn)

    async def list_recent(
        self,
        *,
        owner: str | None = None,
        limit: int = 50,
        provider_scope: str | None = None,
    ) -> list[dict[str, Any]]:
        scope = self._scope(provider_scope)
        if owner is not None:
            rows = await self.db.fetchall(
                "SELECT * FROM operations WHERE provider_scope = ? AND owner = ? ORDER BY created_at_ms DESC LIMIT ?",
                (scope, owner, limit),
            )
        else:
            rows = await self.db.fetchall(
                "SELECT * FROM operations WHERE provider_scope = ? ORDER BY created_at_ms DESC LIMIT ?",
                (scope, limit),
            )
        return [self.decode(r) for r in rows if r is not None]  # type: ignore[misc]


class CoreOutboxRepository:
    """Durable at-least-once outbox repository (`core_outbox`)."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def enqueue(
        self,
        *,
        topic: str,
        owner: str,
        dedupe_key: str,
        payload: dict[str, Any],
        delay_ms: int = 0,
        conn: aiosqlite.Connection | None = None,
    ) -> int:
        ts = now_ms()
        next_ts = ts + max(0, int(delay_ms))
        sql = """
            INSERT OR IGNORE INTO core_outbox (
                topic, owner, dedupe_key, payload_json, status, attempt_count,
                next_attempt_at_ms, created_at_ms, updated_at_ms
            ) VALUES (?, ?, ?, ?, 'PENDING', 0, ?, ?, ?)
        """
        params = (topic, owner, dedupe_key, json.dumps(payload, default=str), next_ts, ts, ts)
        if conn is not None:
            cur = await conn.execute(sql, params)
            return int(cur.lastrowid or 0)
        return await self.db.execute_write(sql, params)

    async def claim_due(
        self, *, limit: int = 20, lease_ms: int = 30_000
    ) -> list[dict[str, Any]]:
        ts = now_ms()
        lease_until = ts + max(1000, int(lease_ms))
        async with self.db.transaction(immediate=True) as conn:
            async with conn.execute(
                """
                SELECT * FROM core_outbox
                WHERE (status = 'PENDING' AND next_attempt_at_ms <= ?)
                   OR (status = 'IN_FLIGHT' AND COALESCE(lease_until_ms, 0) <= ?)
                ORDER BY next_attempt_at_ms ASC, id ASC
                LIMIT ?
                """,
                (ts, ts, limit),
            ) as cur:
                rows = [dict(r) for r in await cur.fetchall()]
            claimed: list[dict[str, Any]] = []
            for row in rows:
                upd = await conn.execute(
                    """
                    UPDATE core_outbox
                    SET status = 'IN_FLIGHT',
                        attempt_count = attempt_count + 1,
                        lease_until_ms = ?,
                        updated_at_ms = ?
                    WHERE id = ?
                    """,
                    (lease_until, ts, int(row["id"])),
                )
                if upd.rowcount > 0:
                    row["status"] = "IN_FLIGHT"
                    row["attempt_count"] = int(row["attempt_count"]) + 1
                    row["lease_until_ms"] = lease_until
                    claimed.append(row)
            return claimed

    async def mark_done(self, item_id: int) -> None:
        await self.db.execute_write(
            "UPDATE core_outbox SET status = 'DONE', lease_until_ms = NULL, updated_at_ms = ? WHERE id = ?",
            (now_ms(), int(item_id)),
        )

    async def mark_retry(self, item_id: int, *, error_code: str, delay_ms: int) -> None:
        ts = now_ms()
        await self.db.execute_write(
            """
            UPDATE core_outbox
            SET status = 'PENDING',
                next_attempt_at_ms = ?,
                lease_until_ms = NULL,
                last_error_code = ?,
                updated_at_ms = ?
            WHERE id = ?
            """,
            (ts + max(1000, int(delay_ms)), error_code[:128], ts, int(item_id)),
        )

    async def mark_dead(self, item_id: int, *, error_code: str) -> None:
        await self.db.execute_write(
            """
            UPDATE core_outbox
            SET status = 'DEAD',
                lease_until_ms = NULL,
                last_error_code = ?,
                updated_at_ms = ?
            WHERE id = ?
            """,
            (error_code[:128], now_ms(), int(item_id)),
        )


class PrincipalAliasesRepository:
    """Lookup and management for legacy-to-opaque `principal_aliases`."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def resolve(self, identifier: str) -> str:
        row = await self.db.fetchone(
            "SELECT principal_id FROM principal_aliases WHERE legacy_id = ?",
            (identifier,),
        )
        return str(row["principal_id"]) if row is not None else identifier

    async def record(self, legacy_id: str, principal_id: str) -> None:
        await self.db.execute_write(
            """
            INSERT INTO principal_aliases (legacy_id, principal_id, created_at_ms)
            VALUES (?, ?, ?)
            ON CONFLICT(legacy_id) DO UPDATE SET
                principal_id = excluded.principal_id,
                created_at_ms = excluded.created_at_ms
            """,
            (legacy_id, principal_id, now_ms()),
        )


class Repositories:
    """Aggregated handle to all Schema v2 SQLite repositories scoped to `provider_scope`."""

    def __init__(
        self,
        db: Database,
        default_settings: dict[str, Any] | None = None,
        *,
        provider_scope: str = "mock",
    ) -> None:
        self.db = db
        self.provider_scope = provider_scope
        self.sessions = SessionsRepository(db, default_scope=provider_scope)
        self.cu_snapshots = CuSnapshotsRepository(db, default_scope=provider_scope)
        self.batch_jobs = BatchJobsRepository(db, default_scope=provider_scope)
        self.datasets = DatasetsRepository(db)
        self.dataset_snapshots = DatasetSnapshotsRepository(db)
        self.settings = SettingsRepository(
            db, defaults=default_settings, provider_scope=provider_scope
        )
        self.events = EventLogsRepository(db, default_scope=provider_scope)
        self.user_quotas = UserQuotasRepository(db, default_scope=provider_scope)
        self.operations = OperationsRepository(db, default_scope=provider_scope)
        self.outbox = CoreOutboxRepository(db)
        self.principal_aliases = PrincipalAliasesRepository(db)
