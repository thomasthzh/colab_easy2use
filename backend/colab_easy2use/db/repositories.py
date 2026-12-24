"""Typed SQLite repositories for all 6 canonical colab_easy2use tables with full scope & owner isolation."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Sequence
from typing import Any

import aiosqlite

from ..config import GPU_BY_ID
from .database import Database


def now_ms() -> int:
    return int(time.time() * 1000)


def _round_cu(value: float | None) -> float:
    return round(float(value or 0.0), 4)


def _round_cu_internal(value: float | None) -> float:
    """High-precision internal CU accumulator to avoid cumulative per-probe rounding drift."""
    return round(float(value or 0.0), 6)


class RevisionConflictError(Exception):
    """Raised when an optimistic concurrency revision check fails."""

    def __init__(self, expected: int, actual: int) -> None:
        super().__init__(f"Settings revision conflict: expected {expected}, actual {actual}")
        self.expected = expected
        self.actual = actual


class DatasetConflictError(Exception):
    """Raised when an optimistic concurrency check fails during dataset update."""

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
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any] | None:
        scope = self._scope(provider_scope)
        sql = "SELECT * FROM sessions_ledger WHERE request_key = ? AND provider_scope = ?"
        if conn is not None:
            async with conn.execute(sql, (request_key, scope)) as cur:
                row = await cur.fetchone()
                return self.decode(dict(row) if row is not None else None)
        return self.decode(await self.db.fetchone(sql, (request_key, scope)))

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
        provider_scope: str | None = None,
        include_external: bool = False,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any] | None:
        scope = self._scope(provider_scope)
        placeholders = ",".join("?" for _ in self.ACTIVE_STATUSES)
        ext_clause = "" if include_external else " AND COALESCE(external_unmanaged, 0) = 0"
        sql = (
            f"SELECT * FROM sessions_ledger "
            f"WHERE name = ? AND provider_scope = ? AND status IN ({placeholders}){ext_clause} "
            f"ORDER BY created_at DESC LIMIT 1"
        )
        params: tuple[Any, ...] = (name, scope, *self.ACTIVE_STATUSES)
        if conn is not None:
            async with conn.execute(sql, params) as cur:
                row = await cur.fetchone()
                return self.decode(dict(row) if row is not None else None)
        return self.decode(await self.db.fetchone(sql, params))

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
        values = (
            session_id,
            data.get("provider_id"),
            str(data.get("provider_scope") or self.default_scope),
            str(data.get("owner") or "local"),
            str(data.get("name") or "main"),
            str(data["accelerator"]),
            1 if data.get("high_mem") else 0,
            int(data.get("min_vram_gb") or 0),
            1 if data.get("require_bf16") else 0,
            str(data.get("status") or "STARTING"),
            ts,
            data.get("started_at"),
            data.get("stopped_at"),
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
            _round_cu(data.get("rate_per_hour", 0.0)),
            data.get("stop_reason"),
            data.get("request_key"),
            data.get("request_fingerprint"),
            int(data.get("revision") or 1),
            data.get("error"),
            active_recipes_json,
        )
        sql = """
            INSERT INTO sessions_ledger (
                id, provider_id, provider_scope, owner, name, accelerator, high_mem,
                min_vram_gb, require_bf16, status, created_at, started_at, stopped_at,
                last_activity_at, last_gpu_busy_at, last_probe_at, last_accounted_at,
                idle_reset_at, probe_generation, external_unmanaged, shared_worker,
                allow_scheduler, drain_owned, gpu_util, vram_used_mb, vram_total_mb, temp_c, power_w,
                idle_since, cu_used, cu_cap, rate_per_hour, stop_reason, request_key,
                request_fingerprint, revision, error, active_recipes_json
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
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
            "name": values[4],
            "accelerator": values[5],
            "high_mem": values[6],
            "min_vram_gb": values[7],
            "require_bf16": values[8],
            "status": values[9],
            "created_at": values[10],
            "started_at": values[11],
            "stopped_at": values[12],
            "last_activity_at": values[13],
            "last_gpu_busy_at": values[14],
            "last_probe_at": values[15],
            "last_accounted_at": values[16],
            "idle_reset_at": values[17],
            "probe_generation": values[18],
            "external_unmanaged": values[19],
            "shared_worker": values[20],
            "allow_scheduler": values[21],
            "drain_owned": values[22],
            "gpu_util": values[23],
            "vram_used_mb": values[24],
            "vram_total_mb": values[25],
            "temp_c": values[26],
            "power_w": values[27],
            "idle_since": values[28],
            "cu_used": values[29],
            "cu_cap": values[30],
            "rate_per_hour": values[31],
            "stop_reason": values[32],
            "request_key": values[33],
            "request_fingerprint": values[34],
            "revision": values[35],
            "error": values[36],
            "active_recipes_json": values[37],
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
            "name",
            "accelerator",
            "high_mem",
            "min_vram_gb",
            "require_bf16",
            "status",
            "created_at",
            "started_at",
            "stopped_at",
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
            "rate_per_hour",
            "stop_reason",
            "request_fingerprint",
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
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> float:
        """Sum all accrual/session_stop CU consumption strictly after `after_ts` (prorating straddling intervals)."""
        scope = self._scope(provider_scope)
        sql = """
            SELECT delta, sampled_at, sample_key
            FROM cu_snapshots
            WHERE provider_scope = ?
              AND sampled_at > ?
              AND source IN ('accrual', 'session_stop')
              AND delta < 0
        """
        if conn is not None:
            async with conn.execute(sql, (scope, int(after_ts))) as cur:
                rows = [dict(r) for r in await cur.fetchall()]
        else:
            rows = await self.db.fetchall(sql, (scope, int(after_ts)))
        return _round_cu_internal(self._sum_prorated_deltas(rows, int(after_ts)))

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
        """Carry forward authoritative balance anchored by `sampled_at <= as_of_ts`, prorating straddling intervals."""
        scope = self._scope(provider_scope)
        ts = int(as_of_ts or now_ms())
        anchor_sql = """
            SELECT sampled_at, balance FROM cu_snapshots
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
                SELECT sampled_at, balance FROM cu_snapshots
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

        anchor_ts = int(anchor["sampled_at"])
        anchor_bal = float(anchor["balance"] or 0.0)

        since_sql = """
            SELECT delta, sampled_at, sample_key
            FROM cu_snapshots
            WHERE provider_scope = ?
              AND sampled_at > ?
              AND sampled_at <= ?
              AND source IN ('accrual', 'session_stop')
              AND delta < 0
        """
        if conn is not None:
            async with conn.execute(since_sql, (scope, anchor_ts, ts)) as cur:
                rows = [dict(r) for r in await cur.fetchall()]
        else:
            rows = await self.db.fetchall(since_sql, (scope, anchor_ts, ts))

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
        provider_scope: str | None = None,
        conn: aiosqlite.Connection | None = None,
    ) -> dict[str, Any] | None:
        scope = self._scope(provider_scope)
        sql = "SELECT * FROM batch_jobs WHERE request_key = ? AND provider_scope = ?"
        if conn is not None:
            async with conn.execute(sql, (request_key, scope)) as cur:
                row = await cur.fetchone()
                return self.decode(dict(row) if row is not None else None)
        return self.decode(await self.db.fetchone(sql, (request_key, scope)))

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
                id, owner, provider_scope, session_id, dataset_id, name, job_type, payload_json,
                accelerator_pref, estimated_cu, cu_used, status, priority,
                retries, max_retries, progress_pct, created_at, started_at,
                finished_at, exit_code, log_text, artifact_checksum, error,
                request_key, request_fingerprint, attempt_id, worker_id
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
        """
        params = (
            job_id,
            str(data.get("owner") or "local"),
            str(data.get("provider_scope") or self.default_scope),
            data.get("session_id"),
            data.get("dataset_id"),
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
            ts,
            data.get("started_at"),
            data.get("finished_at"),
            data.get("exit_code"),
            str(data.get("log_text") or ""),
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

    async def create_idempotent(
        self, data: dict[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        """Atomically fetch-or-create a job inside BEGIN IMMEDIATE (scoped to provider_scope)."""
        request_key = data.get("request_key")
        if not request_key:
            return await self.create(data), False

        scope = str(data.get("provider_scope") or self.default_scope)
        scoped_key = f"{scope}:{request_key}"
        async with self.db.transaction(immediate=True) as conn:
            existing = await self.get_by_request_key(scoped_key, provider_scope=scope, conn=conn)
            if existing is None:
                existing = await self.get_by_request_key(str(request_key), provider_scope=scope, conn=conn)
            if existing is not None:
                return existing, True
            payload = dict(data)
            payload["request_key"] = scoped_key
            created = await self.create(payload, conn=conn)
            return created, False

    async def update(
        self,
        job_id: str,
        fields: dict[str, Any],
        *,
        expected_status: str | Sequence[str] | None = None,
        expected_attempt_id: str | None = None,
    ) -> dict[str, Any] | None:
        if not fields:
            return await self.get(job_id, all_scopes=True)
        allowed = {
            "session_id",
            "dataset_id",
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

        assignments: list[str] = []
        params: list[Any] = []
        for k, v in payload.items():
            if k in allowed:
                assignments.append(f"{k} = ?")
                params.append(v)
        if not assignments:
            return await self.get(job_id, all_scopes=True)

        where = ["id = ?", "provider_scope = ?"]
        params.append(job_id)
        params.append(self.default_scope)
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

        async with self.db.transaction(immediate=True) as conn:
            cur = await conn.execute(
                f"UPDATE batch_jobs SET {', '.join(assignments)} WHERE {' AND '.join(where)}",
                params,
            )
            if cur.rowcount == 0:
                return None
            return await self.get(job_id, provider_scope=self.default_scope, conn=conn)

    async def append_log(
        self, job_id: str, text: str, *, expected_attempt_id: str | None = None
    ) -> None:
        if expected_attempt_id is not None:
            await self.db.execute_write(
                "UPDATE batch_jobs SET log_text = log_text || ? WHERE id = ? AND provider_scope = ? AND attempt_id = ?",
                (text, job_id, self.default_scope, expected_attempt_id),
            )
        else:
            await self.db.execute_write(
                "UPDATE batch_jobs SET log_text = log_text || ? WHERE id = ? AND provider_scope = ?",
                (text, job_id, self.default_scope),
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
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = (
            dataset_id,
            str(data.get("owner") or "local"),
            str(data["name"]),
            str(data["format"]),
            int(data.get("row_count", 0)),
            int(data.get("valid_rows", 0)),
            int(data.get("invalid_rows", 0)),
            int(data.get("size_bytes", 0)),
            str(data["sha256"]),
            str(data.get("content_text", "")),
            errors_json,
            ts,
            int(data.get("updated_at") or ts),
        )
        async with self.db.transaction(immediate=True) as conn:
            await conn.execute(sql, params)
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
        expected_updated_at: int | None = None,
        expected_sha256: str | None = None,
    ) -> dict[str, Any] | None:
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

            existing_updated_at = int(existing["updated_at"])
            existing_sha256 = str(existing["sha256"])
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

            where_clauses = ["id = ?"]
            params.append(dataset_id)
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

            async with conn.execute(
                "SELECT * FROM datasets WHERE id = ?",
                (dataset_id,),
            ) as updated_cur:
                updated_row = await updated_cur.fetchone()
            return self.decode(dict(updated_row) if updated_row is not None else None)

    async def delete(self, dataset_id: str) -> bool:
        existing = await self.get(dataset_id)
        if existing is None:
            return False
        await self.db.execute_write("DELETE FROM datasets WHERE id = ?", (dataset_id,))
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
            out["theme"] = str(self.defaults.get("theme", "dark"))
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
    ) -> dict[str, Any]:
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
                raise RevisionConflictError(expected_revision, current_rev)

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


class Repositories:
    """Aggregated handle to all 6 SQLite repositories scoped to `provider_scope`."""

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
        self.settings = SettingsRepository(
            db, defaults=default_settings, provider_scope=provider_scope
        )
        self.events = EventLogsRepository(db, default_scope=provider_scope)
