"""File-backed SQLite WAL multi-connection concurrency, windowed quota, OCC & projection tests (G1).

Strictly exercises real file-backed WAL databases (NEVER `:memory:`-only) across concurrent
connections/threads to prove zero over-allocation, zero lost updates, and replay-proof revocation.
"""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from colab_easy2use.auth.base import (
    MICRO_CU_SCALE,
    QuotaProfile,
    build_frozen_quota_profile,
    evaluate_policy_projection_transition,
)

SCHEMA_PATH = (
    Path(__file__).resolve().parents[1]
    / "backend"
    / "colab_easy2use"
    / "db"
    / "schema.sql"
)


def _open_wal_conn(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def _init_schema_v2(db_path: Path) -> None:
    conn = _open_wal_conn(db_path)
    try:
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        conn.execute("PRAGMA user_version = 2;")
    finally:
        conn.close()


def _compute_window_reserved_uc(conn: sqlite3.Connection, owner: str) -> int:
    """Exact Blueprint Section 4.2 reservation formula R_w = sum max(0, Q_i + G_i - U_i).

    - Bounded session: Q_i = round(cu_cap * 1e6)
    - Unlimited session (cu_cap IS NULL): rolling 1-hour reservation Q_i = U_i + ceil(rate * 1e6)
    - Persisted stop_buffer_uc G_i counted ONCE.
    """
    rows = conn.execute(
        """
        SELECT cu_cap, cu_used, rate_per_hour, stop_buffer_uc
        FROM sessions_ledger
        WHERE provider_scope = 'mock'
          AND owner = ?
          AND status IN ('STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING')
          AND allocation_phase != 'VERIFIED_ABSENT'
        """,
        (owner,),
    ).fetchall()
    total_r = 0
    for row in rows:
        u_i = int(round(float(row["cu_used"]) * MICRO_CU_SCALE))
        g_i = int(row["stop_buffer_uc"])
        if row["cu_cap"] is None:
            q_i = u_i + math.ceil(float(row["rate_per_hour"]) * MICRO_CU_SCALE)
        else:
            q_i = int(round(float(row["cu_cap"]) * MICRO_CU_SCALE))
        total_r += max(0, q_i + g_i - u_i)
    return total_r


def test_file_backed_wal_50_way_race_for_2cu_window_with_stop_buffer(tmp_path: Path) -> None:
    """50 concurrent file-backed WAL connections compete for a 2.0 CU window.

    Each L4 15-minute reservation requires Q_i = 0.40 CU (400,000 uc) + G_i = 0.04 CU (40,000 uc)
    = 440,000 uc. Exactly floor(2,000,000 / 440,000) == 4 reservations MUST succeed and 46 reject!
    """
    db_path = tmp_path / "wal_race_50.db"
    _init_schema_v2(db_path)

    owner = "usr_member_race"
    now_ms = int(time.time() * 1000)
    pool_cap_uc = 2 * MICRO_CU_SCALE  # 2.000000 CU
    q_req_uc = 400_000  # 0.40 CU
    g_req_uc = 40_000  # 90s L4 stop buffer = 0.04 CU

    init_conn = _open_wal_conn(db_path)
    init_conn.execute(
        """
        INSERT INTO user_quotas (
            owner, compute_enabled, plan_name, daily_cu_cap_uc, period_cu_cap_uc,
            session_cu_cap_uc, max_concurrent_sessions, updated_at_ms
        ) VALUES (?, 1, 'starter', ?, ?, ?, 10, ?)
        """,
        (owner, pool_cap_uc, pool_cap_uc, 1 * MICRO_CU_SCALE, now_ms),
    )
    init_conn.close()

    barrier = threading.Barrier(50)

    def _worker(idx: int) -> str:
        conn = _open_wal_conn(db_path)
        try:
            barrier.wait()
            for attempt in range(25):
                try:
                    conn.execute("BEGIN IMMEDIATE;")
                    used_row = conn.execute(
                        """
                        SELECT COALESCE(SUM(consumed_uc), 0) AS used_uc
                        FROM member_usage_ledger
                        WHERE owner = ? AND provider_scope = 'mock' AND external_unmanaged = 0
                        """,
                        (owner,),
                    ).fetchone()
                    u_w = int(used_row["used_uc"])
                    r_w = _compute_window_reserved_uc(conn, owner)
                    headroom = pool_cap_uc - u_w - r_w
                    if q_req_uc + g_req_uc > headroom:
                        conn.execute("ROLLBACK;")
                        return "rejected_quota"

                    conn.execute(
                        """
                        INSERT INTO sessions_ledger (
                            id, provider_scope, owner, name, accelerator, status,
                            allocation_phase, created_at, cu_used, cu_cap,
                            stop_buffer_uc, rate_per_hour, request_key
                        ) VALUES (?, 'mock', ?, ?, 'L4', 'STARTING', 'RESERVED', ?, 0.0, 0.40, ?, 1.60, ?)
                        """,
                        (f"sess-{idx}", owner, f"run-{idx}", now_ms + idx, g_req_uc, f"req-{idx}"),
                    )
                    conn.execute("COMMIT;")
                    return "admitted"
                except sqlite3.OperationalError as exc:
                    try:
                        conn.execute("ROLLBACK;")
                    except sqlite3.Error:
                        pass
                    if "locked" in str(exc).lower() and attempt < 24:
                        time.sleep(0.005)
                        continue
                    raise
            return "timeout"
        finally:
            conn.close()

    with ThreadPoolExecutor(max_workers=50) as pool:
        outcomes = list(pool.map(_worker, range(50)))

    assert outcomes.count("admitted") == 4
    assert outcomes.count("rejected_quota") == 46

    verify_conn = _open_wal_conn(db_path)
    try:
        assert _compute_window_reserved_uc(verify_conn, owner) == 4 * (q_req_uc + g_req_uc) == 1_760_000
        assert verify_conn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
    finally:
        verify_conn.close()


def test_unlimited_cu_cap_null_rolling_1h_reservation_and_stop_buffer_single_count(
    tmp_path: Path,
) -> None:
    """cu_cap=NULL reserves rolling 1h + persisted stop_buffer_uc counted strictly once."""
    db_path = tmp_path / "rolling_null_cap.db"
    _init_schema_v2(db_path)
    conn = _open_wal_conn(db_path)
    try:
        now_ms = int(time.time() * 1000)
        # Admin/local unlimited session on A100 (7.50 CU/h), already consumed 2.50 CU, 90s buffer = 0.1875 CU
        g_a100_uc = math.ceil(7.50 * MICRO_CU_SCALE * 90 / 3600)  # 187,500 uc
        conn.execute(
            """
            INSERT INTO sessions_ledger (
                id, provider_scope, owner, name, accelerator, status,
                allocation_phase, created_at, cu_used, cu_cap,
                stop_buffer_uc, rate_per_hour
            ) VALUES ('sess-unlim', 'mock', 'local', 'main', 'A100', 'RUNNING', 'IDENTIFIED', ?, 2.50, NULL, ?, 7.50)
            """,
            (now_ms, g_a100_uc),
        )
        # Expected R_w = max(0, (U_i + 7.50e6) + G_i - U_i) = 7,500,000 + 187,500 = 7,687,500 uc
        assert _compute_window_reserved_uc(conn, "local") == 7_500_000 + g_a100_uc
    finally:
        conn.close()


def test_five_partial_unique_indexes_and_per_owner_idempotency(tmp_path: Path) -> None:
    """Verify per-owner request_key isolation & concurrency partial unique indexes on WAL DB."""
    db_path = tmp_path / "partial_indexes.db"
    _init_schema_v2(db_path)
    conn = _open_wal_conn(db_path)
    try:
        now_ms = int(time.time() * 1000)
        # Two different owners CAN use the exact same request_key and session name "main"
        conn.execute(
            """
            INSERT INTO sessions_ledger (
                id, provider_scope, owner, name, accelerator, status,
                allocation_phase, created_at, provider_id, request_key
            ) VALUES ('s1', 'mock', 'usr_a', 'main', 'L4', 'RUNNING', 'IDENTIFIED', ?, 'pid-1', 'shared-idem-key')
            """,
            (now_ms,),
        )
        conn.execute(
            """
            INSERT INTO sessions_ledger (
                id, provider_scope, owner, name, accelerator, status,
                allocation_phase, created_at, provider_id, request_key
            ) VALUES ('s2', 'mock', 'usr_b', 'main', 'L4', 'RUNNING', 'IDENTIFIED', ?, 'pid-2', 'shared-idem-key')
            """,
            (now_ms,),
        )

        # Same owner + same request_key MUST fail uq_sessions_owner_req
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO sessions_ledger (
                    id, provider_scope, owner, name, accelerator, status,
                    allocation_phase, created_at, request_key
                ) VALUES ('s3', 'mock', 'usr_a', 'other', 'T4', 'STARTING', 'RESERVED', ?, 'shared-idem-key')
                """,
                (now_ms,),
            )

        # Duplicate active provider_id MUST fail uq_active_provider_identity
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO sessions_ledger (
                    id, provider_scope, owner, name, accelerator, status,
                    allocation_phase, created_at, provider_id
                ) VALUES ('s4', 'mock', 'usr_c', 'other', 'L4', 'STARTING', 'IDENTIFIED', ?, 'pid-1')
                """,
                (now_ms,),
            )

        # Duplicate RUNNING batch_job on same session MUST fail uq_single_running_job_per_session
        conn.execute(
            """
            INSERT INTO batch_jobs (
                id, owner, provider_scope, session_id, name, job_type, status, created_at
            ) VALUES ('j1', 'usr_a', 'mock', 's1', 'job1', 'lora_finetune', 'RUNNING', ?)
            """,
            (now_ms,),
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO batch_jobs (
                    id, owner, provider_scope, session_id, name, job_type, status, created_at
                ) VALUES ('j2', 'usr_a', 'mock', 's1', 'job2', 'lora_finetune', 'RUNNING', ?)
                """,
                (now_ms,),
            )
    finally:
        conn.close()


def test_replay_proof_policy_projection_monotonic_triplet_and_freeze_outbox(
    tmp_path: Path,
) -> None:
    """Closed-loop P0-03 test: stale grant outbox replay NEVER overwrites a frozen policy."""
    grant_v1 = QuotaProfile(
        compute_enabled=True,
        plan_name="starter",
        daily_cu_cap_uc=10 * MICRO_CU_SCALE,
        period_cu_cap_uc=40 * MICRO_CU_SCALE,
        session_cu_cap_uc=5 * MICRO_CU_SCALE,
        allowed_accelerators=("L4", "T4"),
        access_epoch=1,
        source_revision=1,
    ).with_computed_hash()

    # Initial grant accepted
    d0 = evaluate_policy_projection_transition(None, grant_v1)
    assert d0.accepted is True and d0.outcome == "apply"

    # Exact same version + same hash -> idempotent noop (200)
    d_idem = evaluate_policy_projection_transition(grant_v1, grant_v1)
    assert d_idem.accepted is True and d_idem.outcome == "idempotent_noop"

    # Same source_revision with tampered payload -> rejected (409)
    tampered = QuotaProfile(
        compute_enabled=True,
        plan_name="starter",
        daily_cu_cap_uc=99 * MICRO_CU_SCALE,
        allowed_accelerators=("H100",),
        access_epoch=1,
        source_revision=1,
    ).with_computed_hash()
    d_tamper = evaluate_policy_projection_transition(grant_v1, tampered)
    assert d_tamper.accepted is False and d_tamper.http_status == 409

    # Freeze bumps BOTH access_epoch (1->2) AND source_revision (1->2)
    frozen = build_frozen_quota_profile(grant_v1)
    assert frozen.compute_enabled is False
    assert frozen.access_epoch == 2
    assert frozen.source_revision == 2

    # Out-of-order replay of old grant_v1 MUST be rejected (409 reject_stale)
    d_replay = evaluate_policy_projection_transition(frozen, grant_v1)
    assert d_replay.accepted is False
    assert d_replay.http_status == 409
    assert d_replay.outcome == "reject_stale"

    # Ordinary grant with higher source_revision=3 but unfreeze=False MUST NOT implicitly unfreeze
    ordinary_v3 = QuotaProfile(
        compute_enabled=True,
        plan_name="starter",
        daily_cu_cap_uc=10 * MICRO_CU_SCALE,
        allowed_accelerators=("T4",),
        access_epoch=2,
        source_revision=3,
    ).with_computed_hash()
    d_implicit = evaluate_policy_projection_transition(frozen, ordinary_v3, unfreeze=False)
    assert d_implicit.accepted is False
    assert d_implicit.outcome == "reject_implicit_unfreeze"

    # Explicit unfreeze=True with bumped source_revision=3 AND access_epoch=3 MUST succeed
    unfrozen_v3 = QuotaProfile(
        compute_enabled=True,
        plan_name="starter",
        daily_cu_cap_uc=10 * MICRO_CU_SCALE,
        allowed_accelerators=("T4",),
        access_epoch=3,
        source_revision=3,
    ).with_computed_hash()
    d_unfreeze = evaluate_policy_projection_transition(frozen, unfrozen_v3, unfreeze=True)
    assert d_unfreeze.accepted is True and d_unfreeze.outcome == "apply"

    # Verify core_outbox persistence on WAL DB
    db_path = tmp_path / "freeze_outbox.db"
    _init_schema_v2(db_path)
    conn = _open_wal_conn(db_path)
    try:
        now_ms = int(time.time() * 1000)
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute(
            """
            INSERT INTO core_outbox (
                topic, owner, dedupe_key, payload_json, status, next_attempt_at_ms, created_at_ms, updated_at_ms
            ) VALUES ('REVOKE_OWNER_TERMINATE', 'usr_a', 'revoke:usr_a:2', '{}', 'PENDING', ?, ?, ?)
            """,
            (now_ms, now_ms, now_ms),
        )
        conn.execute("COMMIT;")
        # Dedupe key enforces idempotency
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO core_outbox (
                    topic, owner, dedupe_key, payload_json, status, next_attempt_at_ms, created_at_ms, updated_at_ms
                ) VALUES ('REVOKE_OWNER_TERMINATE', 'usr_a', 'revoke:usr_a:2', '{}', 'PENDING', ?, ?, ?)
                """,
                (now_ms, now_ms, now_ms),
            )
    finally:
        conn.close()


def test_32_concurrent_occ_writers_zero_lost_updates(tmp_path: Path) -> None:
    """32 concurrent file-backed WAL writers race on revision=1: exactly 1 succeeds (200), 31 get 409."""
    db_path = tmp_path / "occ_32_race.db"
    _init_schema_v2(db_path)
    now_ms = int(time.time() * 1000)

    conn = _open_wal_conn(db_path)
    conn.execute(
        "INSERT INTO settings (key, value_json, revision, updated_at) VALUES ('app', '{}', 1, ?)",
        (now_ms,),
    )
    conn.close()

    barrier = threading.Barrier(32)

    def _cas_writer(worker_id: int) -> int:
        c = _open_wal_conn(db_path)
        try:
            barrier.wait()
            for attempt in range(25):
                try:
                    c.execute("BEGIN IMMEDIATE;")
                    cur = c.execute(
                        "UPDATE settings SET value_json = ?, revision = revision + 1, updated_at = ? "
                        "WHERE key = 'app' AND revision = 1",
                        (f'{{"winner": {worker_id}}}', now_ms + worker_id),
                    )
                    if cur.rowcount == 1:
                        c.execute("COMMIT;")
                        return 200
                    c.execute("ROLLBACK;")
                    return 409
                except sqlite3.OperationalError as exc:
                    try:
                        c.execute("ROLLBACK;")
                    except sqlite3.Error:
                        pass
                    if "locked" in str(exc).lower() and attempt < 24:
                        time.sleep(0.005)
                        continue
                    raise
            return 500
        finally:
            c.close()

    with ThreadPoolExecutor(max_workers=32) as pool:
        codes = list(pool.map(_cas_writer, range(32)))

    assert codes.count(200) == 1
    assert codes.count(409) == 31
    assert 500 not in codes

    check = _open_wal_conn(db_path)
    try:
        row = check.execute("SELECT revision FROM settings WHERE key = 'app'").fetchone()
        assert int(row["revision"]) == 2
    finally:
        check.close()


async def test_api_max_concurrent_sessions_1_enforces_single_lease_202_and_409(
    app_context_factory,
    mock_auth_plugin_factory,
) -> None:
    """With COLAB_MAX_CONCURRENT_SESSIONS=1, second owner start MUST return HTTP 409 (max_concurrent_sessions)."""
    plugin, plugin_spec = mock_auth_plugin_factory()
    owner_tok, _ = plugin.issue_token("usr_admin_0001")
    member_tok, _ = plugin.issue_token("usr_member_0003")

    async with app_context_factory(
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
            "COLAB_MAX_CONCURRENT_SESSIONS": "1",
        }
    ) as ctx:
        r1 = await ctx.client.post(
            "/api/v1/gpu/start",
            headers={"Cookie": f"mock_session={owner_tok}", "Origin": "http://127.0.0.1:18990"},
            json={"accelerator": "T4", "session_name": "owner-lease", "confirmed": True},
        )
        r2 = await ctx.client.post(
            "/api/v1/gpu/start",
            headers={"Cookie": f"mock_session={member_tok}", "Origin": "http://127.0.0.1:18990"},
            json={"accelerator": "T4", "session_name": "member-lease", "confirmed": True},
        )
        assert [r1.status_code, r2.status_code] == [202, 409], (
            f"Expected [202, 409] under COLAB_MAX_CONCURRENT_SESSIONS=1, got {[r1.status_code, r2.status_code]}: {r2.text}"
        )
        err_body = r2.json().get("error") or {}
        details = err_body.get("details") or {}
        assert details.get("reason") == "max_concurrent_sessions", (
            f"Expected reason=='max_concurrent_sessions', got {r2.json()}"
        )
