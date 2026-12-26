"""L1 online backup, L2 anchored cross-DB snapshot (`BEGIN DEFERRED; SELECT 1;`) & restore tests (G1 / P0-06).

Directly exercises production `LocalBackupCoordinator`, `SQLiteBackupParticipant`, and `cli.main(["ops", ...])`.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path

import pytest

from colab_easy2use import cli
from colab_easy2use.ops.backup import (
    BackupManifest,
    LocalBackupCoordinator,
    SQLiteBackupParticipant,
)

SCHEMA_V2_PATH = (
    Path(__file__).resolve().parents[1]
    / "backend"
    / "colab_easy2use"
    / "db"
    / "schema.sql"
)


def _create_wal_core_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.executescript(SCHEMA_V2_PATH.read_text(encoding="utf-8"))
        conn.execute("PRAGMA user_version = 2;")
        now_ms = int(time.time() * 1000)
        conn.execute(
            """
            INSERT INTO sessions_ledger (
                id, provider_id, provider_scope, owner, name, accelerator, status,
                allocation_phase, created_at, cu_used, rate_per_hour
            ) VALUES ('s-base', 'pid-base', 'mock', 'usr_a', 'main', 'L4', 'STOPPED', 'VERIFIED_ABSENT', ?, 1.50, 1.60)
            """,
            (now_ms,),
        )
        conn.execute(
            """
            INSERT INTO cu_snapshots (session_id, provider_scope, sampled_at, balance, rate_per_hour, delta, source, sample_key)
            VALUES ('s-base', 'mock', ?, 998.50, 1.60, -1.50, 'session_stop', 'snap-base')
            """,
            (now_ms,),
        )
    finally:
        conn.close()


def _create_wal_members_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute(
            """
            CREATE TABLE members (
                principal_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                source_revision INTEGER NOT NULL DEFAULT 1,
                recovery_epoch TEXT NOT NULL DEFAULT 'ep-0'
            )
            """
        )
        conn.execute(
            "INSERT INTO members (principal_id, status, source_revision, recovery_epoch) VALUES ('usr_a', 'active', 1, 'ep-0')"
        )
        conn.execute("PRAGMA user_version = 1;")
    finally:
        conn.close()


async def test_l1_online_backup_verify_and_tamper_detection(tmp_path: Path) -> None:
    """Production LocalBackupCoordinator L1 backup verifies SHA-256 + integrity_check and catches tampering."""
    core_db = tmp_path / "workbench.db"
    _create_wal_core_db(core_db)

    participant = SQLiteBackupParticipant(db_path=core_db, participant_name="workbench")
    coordinator = LocalBackupCoordinator(participants=(participant,), enforce_disk_space=False)

    backup_dir = tmp_path / "backups"
    manifest = await coordinator.run_l1_backup(backup_dir, epoch="ep-l1-001", sleep_sec=0.0)
    assert manifest.complete is True
    assert manifest.level == "L1"
    assert len(manifest.artifacts) == 1

    art = manifest.artifacts[0]
    assert art.participant_name == "workbench"
    assert art.integrity_ok is True
    assert art.foreign_keys_ok is True
    assert art.schema_version == 2
    assert art.size_bytes > 0

    manifest_path = backup_dir / "L1_ep-l1-001" / "manifest.json"
    assert manifest_path.is_file()
    roundtrip = BackupManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
    assert roundtrip == manifest
    assert await coordinator.verify_manifest(manifest_path) is True

    # Corrupting a byte MUST fail production coordinator.verify_manifest()
    raw = bytearray(art.artifact_path.read_bytes())
    raw[-1] ^= 0xFF
    art.artifact_path.write_bytes(bytes(raw))
    assert await coordinator.verify_manifest(manifest_path) is False


async def test_l2_anchored_cross_db_snapshot_via_production_coordinator(tmp_path: Path) -> None:
    """Production LocalBackupCoordinator L2 coordinates two SQLiteBackupParticipants ('workbench' + 'members')."""
    core_db = tmp_path / "workbench.db"
    members_db = tmp_path / "members.db"
    _create_wal_core_db(core_db)
    _create_wal_members_db(members_db)

    p_core = SQLiteBackupParticipant(db_path=core_db, participant_name="workbench")
    p_members = SQLiteBackupParticipant(db_path=members_db, participant_name="members")

    # 1) Verify anchored read snapshots from production SQLiteBackupParticipant exclude post-barrier writes
    snap_core = await p_core.open_anchored_read_snapshot("ep-anchor")
    snap_members = await p_members.open_anchored_read_snapshot("ep-anchor")
    try:
        w_core = sqlite3.connect(str(core_db), isolation_level=None)
        w_members = sqlite3.connect(str(members_db), isolation_level=None)
        try:
            now_ms = int(time.time() * 1000)
            w_core.execute(
                """
                INSERT INTO sessions_ledger (
                    id, provider_id, provider_scope, owner, name, accelerator, status,
                    allocation_phase, created_at, cu_used, rate_per_hour
                ) VALUES ('s-after', 'pid-after', 'mock', 'usr_a', 'post', 'T4', 'RUNNING', 'IDENTIFIED', ?, 0.25, 1.10)
                """,
                (now_ms,),
            )
            w_members.execute(
                "UPDATE members SET status = 'suspended', source_revision = 2 WHERE principal_id = 'usr_a'"
            )
        finally:
            w_core.close()
            w_members.close()

        core_ids_in_anchor = {
            r[0] for r in snap_core.execute("SELECT id FROM sessions_ledger").fetchall()
        }
        member_row_in_anchor = snap_members.execute(
            "SELECT status, source_revision FROM members WHERE principal_id = 'usr_a'"
        ).fetchone()
        assert core_ids_in_anchor == {"s-base"}
        assert member_row_in_anchor == ("active", 1)
    finally:
        snap_core.execute("ROLLBACK;")
        snap_members.execute("ROLLBACK;")
        snap_core.close()
        snap_members.close()

    # 2) Run full production L2 coordinated backup and verify manifest
    coordinator = LocalBackupCoordinator(participants=(p_core, p_members), enforce_disk_space=False)
    backup_dir = tmp_path / "l2_backups"
    manifest = await coordinator.run_l2_coordinated_backup(backup_dir, epoch="ep-l2-2026", sleep_sec=0.0)
    assert manifest.complete is True
    assert manifest.level == "L2"
    assert {a.participant_name for a in manifest.artifacts} == {"workbench", "members"}
    manifest_path = backup_dir / "L2_ep-l2-2026" / "manifest.json"
    assert await coordinator.verify_manifest(manifest_path) is True


async def test_cli_ops_backup_verify_restore_and_recovery_epoch(
    tmp_path: Path,
    app_context_factory,
    mock_auth_plugin_factory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Production `cli.main(['ops', ...])` backup -> verify-backup -> restore preserves ledger & rotates epoch."""
    src_db = tmp_path / "orig_workbench.db"
    _create_wal_core_db(src_db)
    out_dir = tmp_path / "cli_backups"

    # 1) CLI ops backup (L1) — run in worker thread since cli.main() calls asyncio.run()
    rc_backup = await asyncio.to_thread(
        cli.main,
        ["ops", "backup", "--level", "L1", "--db", str(src_db), "--out-dir", str(out_dir), "--no-disk-check"],
    )
    assert rc_backup == 0
    backup_out = json.loads(capsys.readouterr().out)
    assert backup_out["ok"] is True
    manifest_path = Path(backup_out["manifest_path"])
    assert manifest_path.is_file()
    assert backup_out["artifacts"][0]["participant_name"] == "workbench"

    # 2) CLI ops verify-backup
    rc_verify = await asyncio.to_thread(cli.main, ["ops", "verify-backup", str(manifest_path)])
    assert rc_verify == 0
    verify_out = json.loads(capsys.readouterr().out)
    assert verify_out["ok"] is True

    # 3) CLI ops restore into a fresh target DB path
    restored_db = tmp_path / "restored" / "workbench.db"
    restored_db.parent.mkdir(parents=True, exist_ok=True)
    rc_restore = await asyncio.to_thread(
        cli.main, ["ops", "restore", str(manifest_path), "--db", str(restored_db)]
    )
    assert rc_restore == 0
    restore_out = json.loads(capsys.readouterr().out)
    assert restore_out["ok"] is True
    assert restore_out["rotated_epoch"] is True

    # 4) Verify restored DB ledger matches pre-backup exactly (1,500,000 uc)
    rconn = sqlite3.connect(str(restored_db))
    try:
        assert rconn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
        total_uc = int(
            rconn.execute(
                "SELECT COALESCE(SUM(consumed_uc), 0) FROM member_usage_ledger WHERE owner = 'usr_a'"
            ).fetchone()[0]
        )
        assert total_uc == 1_500_000
    finally:
        rconn.close()

    # 5) Start app on restored DB with Mock AuthPlugin; rotate session version -> old cookie gets 401
    plugin, plugin_spec = mock_auth_plugin_factory()
    old_token, _ = plugin.issue_token("usr_member_0003")
    plugin.bump_session_version("usr_member_0003")

    async with app_context_factory(
        db_path=restored_db,
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
        },
        headers={"Cookie": f"mock_session={old_token}"},
    ) as ctx:
        resp = await ctx.client.get("/api/v1/state")
        assert resp.status_code == 401


@pytest.mark.asyncio
async def test_r3_acquire_write_barrier_four_mode_cancellation_stress_and_zero_shutdown_truncate(
    tmp_path: Path,
) -> None:
    """BP-OPS-BLK-01 & BP-OPS-BLK-03: 4-mode barrier cancel stress, strict holder_epoch, late to_thread reclaim & zero shutdown TRUNCATE."""
    from colab_easy2use.db.database import Database
    from colab_easy2use.ops.backup import BackupBarrierTimeoutError

    db_path = tmp_path / "barrier_stress.db"
    db = Database(db_path)
    await db.connect()

    try:
        # Mode 1: Mid-wait cancellation while another holder owns barrier -> 0 leaked locks, wrong epoch cannot release
        await db.acquire_write_barrier("ep-holder-1", timeout_s=0.25)
        assert db.is_write_locked is True
        assert db._barrier_holder_epoch == "ep-holder-1"

        # Wrong epoch release MUST be a strict no-op
        await db.release_write_barrier("ep-wrong")
        assert db.is_write_locked is True
        assert db._barrier_holder_epoch == "ep-holder-1"

        waiter = asyncio.create_task(db.acquire_write_barrier("ep-waiter", timeout_s=5.0))
        await asyncio.sleep(0.02)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert db.is_write_locked is True
        assert db._barrier_holder_epoch == "ep-holder-1"

        # Unified 250ms timeout while lock held -> raises TimeoutError cleanly without altering holder_epoch
        with pytest.raises(TimeoutError):
            await db.acquire_write_barrier("ep-timeout", timeout_s=0.05)
        assert db._barrier_holder_epoch == "ep-holder-1"
        await db.release_write_barrier("ep-holder-1")
        assert db.is_write_locked is False
        assert db._barrier_holder_epoch is None

        # Mode 2: Same-tick acquire + cancel -> zero leaked lock / holder_epoch
        await db.acquire_write_barrier("ep-tick-hold", timeout_s=0.25)
        contender = asyncio.create_task(db.acquire_write_barrier("ep-tick-2", timeout_s=1.0))
        await asyncio.sleep(0.01)
        await db.release_write_barrier("ep-tick-hold")
        contender.cancel()
        try:
            await contender
            # If contender finished before cancel took effect, release cleanly
            await db.release_write_barrier("ep-tick-2")
        except asyncio.CancelledError:
            pass
        assert db.is_write_locked is False
        assert db._barrier_holder_epoch is None

        # Mode 3: SQLiteBackupParticipant pre/post to_thread cancel -> deterministic connection reclamation
        p_ext = SQLiteBackupParticipant(db_path=db_path, participant_name="ext_stress")
        for idx in range(5):
            t_acq = asyncio.create_task(
                p_ext.acquire_write_barrier(f"ep-ext-{idx}", timeout_ms=250)
            )
            await asyncio.sleep(0.002 * (idx % 3))
            t_acq.cancel()
            try:
                await t_acq
                await p_ext.release_write_barrier(f"ep-ext-{idx}")
            except (asyncio.CancelledError, BackupBarrierTimeoutError):
                pass
        if p_ext._pending_reclaim_tasks:
            await asyncio.gather(*list(p_ext._pending_reclaim_tasks), return_exceptions=True)
        assert p_ext._local_barrier_lock.locked() is False
        assert p_ext._ext_barrier_conn is None
        assert p_ext._barrier_epoch is None

        # Mode 4: Repeated rapid cancel/acquire cycles + verify subsequent L2 backup succeeds cleanly
        for i in range(10):
            await db.acquire_write_barrier(f"ep-rapid-{i}", timeout_s=0.25)
            await db.release_write_barrier(f"ep-rapid-{i}")
        assert db.is_write_locked is False
        assert db._barrier_holder_epoch is None

        p_wb = SQLiteBackupParticipant(db_path=db_path, participant_name="workbench", database=db)
        coord = LocalBackupCoordinator(participants=(p_wb,), enforce_disk_space=False)
        manifest = await coord.run_l2_coordinated_backup(tmp_path / "l2_after_stress", epoch="ep-clean-ok", sleep_sec=0.0)
        assert manifest.complete is True
        assert db.is_write_locked is False

        # Verify background PASSIVE checkpoint returns 3-tuple cleanly
        busy, log_p, ckpt_p = await db.run_wal_checkpoint_passive()
        assert isinstance(busy, int) and isinstance(log_p, int) and isinstance(ckpt_p, int)

        # BP-OPS-BLK-01: Verify runtime Database.close() NEVER executes PRAGMA wal_checkpoint(TRUNCATE)
        traced_sql: list[str] = []
        await db.connection.set_trace_callback(traced_sql.append)
    finally:
        await db.close()

    assert not any("TRUNCATE" in sql.upper() for sql in traced_sql), (
        f"Runtime Database.close() MUST NOT run WAL TRUNCATE; traced: {traced_sql}"
    )

