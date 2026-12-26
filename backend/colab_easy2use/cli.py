from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any

import uvicorn

from .config import load_settings
from .ops.backup import (
    BackupError,
    LocalBackupCoordinator,
    SQLiteBackupParticipant,
    _sqlite_ro_uri,
    discover_offline_backup_participants,
)
from .state import ControllerLock, ControllerLockError

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _allow_insecure_bind() -> bool:
    return os.environ.get("COLAB_ALLOW_INSECURE_BIND", "").strip().lower() in {"1", "true", "yes"}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="colab-easy2use",
        description="Self-hosted visual control plane, 0-CU AI learning studio, and integer-μCU Compute Unit planner for Google Colab.",
    )
    sub = parser.add_subparsers(dest="command")

    serve_cmd = sub.add_parser("serve", help="Start the colab_easy2use HTTP/WS server")
    serve_cmd.add_argument("--host", default=None, help="Bind host (defaults to COLAB_HOST or 127.0.0.1 in auth=none)")
    serve_cmd.add_argument("--port", type=int, default=None, help="Bind port (defaults to COLAB_PORT or 8000)")
    serve_cmd.add_argument("--mock", action="store_true", help="Enable COLAB_MOCK_MODE=1 (zero real Colab CU)")
    serve_cmd.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload for local development")
    serve_cmd.add_argument("--log-level", default="info", help="Uvicorn log level")

    ops_cmd = sub.add_parser("ops", help="Operational maintenance commands (backup, verify, restore, doctor)")
    ops_sub = ops_cmd.add_subparsers(dest="ops_command")

    backup_cmd = ops_sub.add_parser("backup", help="Run an L1 or L2 online SQLite backup")
    backup_cmd.add_argument("--level", choices=["L1", "L2"], default="L1", help="Backup consistency level")
    backup_cmd.add_argument("--out-dir", default=None, help="Target directory for backup snapshots")
    backup_cmd.add_argument("--db", default=None, help="Override SQLite DB path")
    backup_cmd.add_argument(
        "--no-disk-check",
        action="store_true",
        help="Skip minimum free disk space pre-check (useful in constrained test/dev volumes)",
    )

    verify_cmd = ops_sub.add_parser("verify-backup", help="Verify SHA-256, integrity_check & FK check of a backup manifest")
    verify_cmd.add_argument("manifest", help="Path to backup manifest.json")

    restore_cmd = ops_sub.add_parser("restore", help="Verify and atomically restore a backup manifest")
    restore_cmd.add_argument("manifest", help="Path to backup manifest.json")
    restore_cmd.add_argument("--db", default=None, help="Override target SQLite DB path")
    restore_cmd.add_argument(
        "--no-rotate-epoch",
        action="store_true",
        help="Do not rotate recovery epoch during restore",
    )

    doctor_cmd = ops_sub.add_parser("doctor", help="Run 0-CU read-only environment & database health diagnostics")
    doctor_cmd.add_argument("--db", default=None, help="Override SQLite DB path")
    doctor_cmd.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    return parser


async def _run_ops_backup(args: argparse.Namespace) -> int:
    settings = load_settings()
    db_path = Path(args.db).expanduser().resolve() if args.db else settings.db_path
    out_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir
        else (settings.data_dir / "backups")
    )
    if not db_path.is_file():
        print(f"[ops backup] ERROR: Database file not found: {db_path}", file=sys.stderr)
        return 1

    try:
        participants = discover_offline_backup_participants(
            settings,
            db_path_override=db_path,
            require_plugin_members=(args.level == "L2" and settings.auth_mode == "plugin"),
        )
    except BackupError as exc:
        print(f"[ops backup] ERROR: {exc}", file=sys.stderr)
        return 1

    coordinator = LocalBackupCoordinator(
        participants=participants,
        enforce_disk_space=not bool(getattr(args, "no_disk_check", False)),
    )
    try:
        if args.level == "L2":
            manifest = await coordinator.run_l2_coordinated_backup(out_dir)
        else:
            manifest = await coordinator.run_l1_backup(out_dir)
    except BackupError as exc:
        print(f"[ops backup] ERROR: {exc}", file=sys.stderr)
        return 1

    snap_dir = out_dir / f"{manifest.level}_{manifest.snapshot_epoch}"
    payload = {
        "ok": True,
        "level": manifest.level,
        "snapshot_epoch": manifest.snapshot_epoch,
        "manifest_path": str(snap_dir / "manifest.json"),
        "artifacts": [a.to_dict() for a in manifest.artifacts],
    }
    print(json.dumps(payload, indent=2))
    return 0


async def _run_ops_verify(args: argparse.Namespace) -> int:
    settings = load_settings()
    manifest_path = Path(args.manifest).expanduser().resolve()
    require_members = settings.auth_mode == "plugin"
    try:
        participants = discover_offline_backup_participants(
            settings,
            require_plugin_members=require_members,
        )
    except BackupError as exc:
        print(json.dumps({"ok": False, "manifest": str(manifest_path), "error": str(exc)}, indent=2))
        return 1
    coordinator = LocalBackupCoordinator(participants=participants)
    try:
        ok = await coordinator.verify_manifest(
            manifest_path,
            required_participants=("workbench", "members") if require_members else (),
        )
    except Exception as exc:
        print(json.dumps({"ok": False, "manifest": str(manifest_path), "error": str(exc)}, indent=2))
        return 1
    print(json.dumps({"ok": bool(ok), "manifest": str(manifest_path)}, indent=2))
    return 0 if ok else 1


async def _run_ops_restore(args: argparse.Namespace) -> int:
    settings = load_settings()
    manifest_path = Path(args.manifest).expanduser().resolve()
    db_path = Path(args.db).expanduser().resolve() if args.db else settings.db_path
    lock_paths: list[Path] = []
    if args.db:
        lock_paths.append(db_path.parent / "controller.lock")
        cfg_lock = settings.resolved_controller_lock_path.resolve()
        if cfg_lock != lock_paths[0].resolve() and (
            cfg_lock.exists()
            or os.environ.get("COLAB_DATA_DIR")
            or os.environ.get("COLAB_CONTROLLER_LOCK_PATH")
        ):
            lock_paths.append(cfg_lock)
    else:
        lock_paths.append(settings.resolved_controller_lock_path)

    acquired_locks: list[ControllerLock] = []
    try:
        for lp in lock_paths:
            lk = ControllerLock(lp, instance_id=f"cli-restore-{os.getpid()}")
            lk.acquire()
            acquired_locks.append(lk)
    except ControllerLockError as exc:
        for lk in reversed(acquired_locks):
            lk.release()
        print(
            f"[ops restore] ERROR: Refusing to restore while live controller holds lock: {exc}",
            file=sys.stderr,
        )
        return 1

    try:
        participants = discover_offline_backup_participants(
            settings,
            db_path_override=db_path,
            require_plugin_members=(settings.auth_mode == "plugin"),
        )
    except BackupError as exc:
        for lk in reversed(acquired_locks):
            lk.release()
        print(f"[ops restore] ERROR: {exc}", file=sys.stderr)
        return 1

    coordinator = LocalBackupCoordinator(participants=participants)
    try:
        await coordinator.restore_manifest(
            manifest_path,
            rotate_recovery_epoch=not bool(args.no_rotate_epoch),
            required_participants=("workbench", "members") if settings.auth_mode == "plugin" else (),
            tx_log_dir=settings.data_dir,
        )
    except Exception as exc:
        print(f"[ops restore] ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        for lk in reversed(acquired_locks):
            lk.release()
    print(
        json.dumps(
            {
                "ok": True,
                "restored_db": str(db_path),
                "manifest": str(manifest_path),
                "rotated_epoch": not bool(args.no_rotate_epoch),
            },
            indent=2,
        )
    )
    return 0


def _run_ops_doctor(args: argparse.Namespace) -> int:
    """Strictly 0-CU read-only diagnostics for configuration, DB integrity, and tooling."""
    checks: list[dict[str, Any]] = []
    overall_ok = True

    try:
        settings = load_settings()
        checks.append(
            {
                "name": "config",
                "ok": True,
                "auth_mode": settings.auth_mode,
                "deployment_role": getattr(settings, "deployment_role", "active"),
                "mock_mode": bool(settings.mock_mode),
            }
        )
    except Exception as exc:
        overall_ok = False
        checks.append({"name": "config", "ok": False, "error": str(exc)})
        settings = None

    db_path = (
        Path(args.db).expanduser().resolve()
        if args.db
        else (settings.db_path if settings is not None else None)
    )
    if db_path is not None:
        if db_path.is_file():
            try:
                conn = sqlite3.connect(_sqlite_ro_uri(db_path), uri=True, timeout=3.0)
                try:
                    integrity = conn.execute("PRAGMA integrity_check;").fetchone()[0]
                    fk_rows = conn.execute("PRAGMA foreign_key_check;").fetchall()
                    user_ver = conn.execute("PRAGMA user_version;").fetchone()[0]
                    journal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                finally:
                    conn.close()
                db_ok = integrity == "ok" and len(fk_rows) == 0 and int(user_ver) <= 3
                if not db_ok:
                    overall_ok = False
                checks.append(
                    {
                        "name": "sqlite",
                        "ok": db_ok,
                        "path": str(db_path),
                        "user_version": int(user_ver),
                        "journal_mode": str(journal),
                        "integrity_check": str(integrity),
                        "fk_violations": len(fk_rows),
                    }
                )
            except Exception as exc:
                overall_ok = False
                checks.append({"name": "sqlite", "ok": False, "path": str(db_path), "error": str(exc)})
        else:
            checks.append({"name": "sqlite", "ok": True, "path": str(db_path), "note": "not_initialized_yet"})

    if settings is not None:
        cli_found = shutil.which(settings.colab_cli_bin)
        cli_ok = bool(cli_found) or bool(settings.mock_mode)
        if not cli_ok:
            overall_ok = False
        checks.append(
            {
                "name": "colab_cli",
                "ok": cli_ok,
                "binary": settings.colab_cli_bin,
                "found": bool(cli_found),
                "mock_mode": bool(settings.mock_mode),
            }
        )
        static_index = settings.static_dir / "index.html"
        static_ok = static_index.is_file()
        if not static_ok:
            overall_ok = False
        checks.append(
            {
                "name": "static_dist",
                "ok": static_ok,
                "index_exists": static_ok,
            }
        )

    report = {"ok": overall_ok, "checks": checks}
    if getattr(args, "as_json", False):
        print(json.dumps(report, indent=2))
    else:
        status_label = "OK" if overall_ok else "ISSUES DETECTED"
        print(f"[colab-easy2use ops doctor] {status_label}")
        for c in checks:
            mark = "PASS" if c["ok"] else "FAIL"
            detail = {k: v for k, v in c.items() if k not in {"name", "ok"}}
            print(f"  - [{mark}] {c['name']}: {json.dumps(detail)}")
    return 0 if overall_ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "ops":
        if args.ops_command == "backup":
            return asyncio.run(_run_ops_backup(args))
        if args.ops_command == "verify-backup":
            return asyncio.run(_run_ops_verify(args))
        if args.ops_command == "restore":
            return asyncio.run(_run_ops_restore(args))
        if args.ops_command == "doctor":
            return _run_ops_doctor(args)
        parser.parse_args(["ops", "--help"])
        return 2

    if args.command in (None, "serve"):
        if getattr(args, "mock", False):
            os.environ["COLAB_MOCK_MODE"] = "1"
            # BE-03 (P0-04): Isolate mock DB path from production DB!
            base_data_dir = Path(
                os.environ.get("COLAB_DATA_DIR") or (Path.home() / ".colab_easy2use")
            ).expanduser()
            prod_default_db = (base_data_dir / "colab_easy2use.db").resolve()
            explicit_db = (os.environ.get("COLAB_DB_PATH") or "").strip()
            if not explicit_db:
                os.environ["COLAB_DB_PATH"] = str(base_data_dir / "colab_easy2use_mock.db")
            elif explicit_db != ":memory:" and Path(explicit_db).expanduser().resolve() == prod_default_db:
                print(
                    f"[colab-easy2use] ERROR: Refusing to run 'serve --mock' against production DB path {prod_default_db}. "
                    "Unset COLAB_DB_PATH or point it to an isolated mock database file.",
                    file=sys.stderr,
                    flush=True,
                )
                return 2
        settings = load_settings()
        host = getattr(args, "host", None) or settings.host
        port = getattr(args, "port", None) or settings.port
        reload_flag = bool(getattr(args, "reload", False))
        log_level = getattr(args, "log_level", "info")

        if settings.auth_mode == "none" and host not in _LOOPBACK_HOSTS:
            if not _allow_insecure_bind():
                print(
                    f"[colab-easy2use] ERROR: Refusing to bind {host}:{port} with COLAB_AUTH_MODE=none. "
                    "Configure COLAB_AUTH_MODE=token|forward_auth|plugin, bind to 127.0.0.1, or set "
                    "COLAB_ALLOW_INSECURE_BIND=1 for an isolated container/dev network.",
                    file=sys.stderr,
                    flush=True,
                )
                return 2
            print(
                f"[colab-easy2use] WARNING: Binding to {host}:{port} with COLAB_AUTH_MODE=none "
                "(COLAB_ALLOW_INSECURE_BIND=1). Do not expose directly to untrusted networks.",
                file=sys.stderr,
                flush=True,
            )

        def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
            raw = (os.environ.get(name) or "").strip()
            if not raw:
                return default
            try:
                return max(minimum, int(raw))
            except ValueError:
                return default

        uvicorn.run(
            "colab_easy2use.main:create_app",
            factory=True,
            host=host,
            port=port,
            reload=reload_flag,
            log_level=log_level,
            proxy_headers=False,
            timeout_keep_alive=_env_int("COLAB_UVICORN_KEEP_ALIVE_S", 75, minimum=5),
            ws_ping_interval=_env_int("COLAB_UVICORN_WS_PING_INTERVAL_S", 20, minimum=5),
            ws_ping_timeout=_env_int("COLAB_UVICORN_WS_PING_TIMEOUT_S", 20, minimum=5),
            timeout_graceful_shutdown=_env_int("COLAB_UVICORN_GRACEFUL_SHUTDOWN_S", 2, minimum=1),
        )
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
