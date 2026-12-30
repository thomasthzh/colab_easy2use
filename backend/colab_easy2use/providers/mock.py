"""Deterministic in-process Colab provider simulator with injectable fault modes & real elapsed billing."""

from __future__ import annotations

import asyncio
import hashlib
import math
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path, PurePosixPath
from typing import Any

from ..config import GPU_BY_ID
from .base import (
    AuthError,
    CapacityError,
    ConfigError,
    ExecResult,
    NotFoundError,
    ProviderTimeoutError,
    RateLimitError,
    RuntimeAssignment,
    TelemetrySample,
    TerminationError,
    UsageInfo,
    now_ms,
)


class MockColabProvider:
    """Realistic 0-CU Colab simulator for dev, pytest CU safety tests, and Playwright E2E."""

    name: str = "mock"
    is_mock: bool = True

    def __init__(
        self,
        *,
        initial_balance: float = 1000.00,
        fault_mode: str | None = None,
        unavailable_accelerators: set[str] | None = None,
        allocate_delay_s: float = 0.0,
        recipe_step_delay_s: float = 0.04,
        job_step_delay_s: float = 0.04,
        clock_ms: Callable[[], int] = now_ms,
    ) -> None:
        self.balance: float = round(float(initial_balance), 4)
        self.fault_mode: str | None = fault_mode
        self.unavailable_accelerators: set[str] = {
            a.upper() for a in (unavailable_accelerators or set())
        }
        self.allocate_delay_s: float = allocate_delay_s
        self.recipe_step_delay_s: float = recipe_step_delay_s
        self.job_step_delay_s: float = job_step_delay_s
        self.clock_ms: Callable[[], int] = clock_ms

        # Injectable test hooks
        self.forced_gpu_util: float | None = None
        self.forced_vram_used_mb: float | None = None
        self.fail_next_allocates: list[Exception] = []
        self.fail_next_terminates: list[Exception] = []
        self.simulate_busy: bool = False

        # Observable counters for deterministic assertions
        self.allocate_call_count: int = 0
        self.allocate_calls: list[dict[str, Any]] = []
        self.terminate_call_count: int = 0
        self.successful_terminations: int = 0
        self.terminate_calls: list[str] = []
        self.probe_call_count: int = 0
        self.exec_call_count: int = 0

        # Active simulated runtimes keyed by provider_id + per-runtime billing clocks
        self._runtimes: dict[str, RuntimeAssignment] = {}
        self._last_billed_ms: dict[str, int] = {}
        self._deployed_recipes: dict[str, set[str]] = {}
        self._filesystems: dict[str, dict[str, tuple[bytes, int]]] = {}
        self._dirs: dict[str, set[str]] = {}
        self._tick: int = 0
        self._primary_failed_once: bool = False

    def _seed_virtual_fs(self, provider_id: str, ts: int | None = None) -> None:
        now = ts if ts is not None else self.clock_ms()
        self._filesystems.setdefault(provider_id, {})
        dirs = self._dirs.setdefault(provider_id, {"/content", "/content/colab_easy2use"})
        dirs.add("/content")
        dirs.add("/content/colab_easy2use")
        readme_path = "/content/colab_easy2use/README.txt"
        self._filesystems[provider_id].setdefault(
            readme_path,
            (
                b"colab_easy2use mock runtime workspace\nVirtual /content filesystem (0 CU).\n",
                now,
            ),
        )

    @staticmethod
    def _validate_content_path(remote_path: str, *, allow_root: bool = True) -> str:
        raw = str(remote_path or "")
        if not raw or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw) or "\\" in raw:
            raise ConfigError(f"Invalid remote path: {remote_path!r}")
        if not raw.startswith("/"):
            raise ConfigError(f"Remote path must start with '/content': {remote_path!r}")
        if ".." in raw.split("/"):
            raise ConfigError(f"Path traversal ('..') is forbidden: {remote_path!r}")
        normalized = str(PurePosixPath(raw))
        if normalized != "/content" and not normalized.startswith("/content/"):
            raise ConfigError(f"Remote path must reside under '/content': {remote_path!r}")
        if not allow_root and normalized == "/content":
            raise ConfigError("Refusing to delete '/content' root directory")
        return normalized

    def _ensure_parent_dirs(self, provider_id: str, path: str) -> None:
        dirs = self._dirs.setdefault(provider_id, {"/content"})
        parent = PurePosixPath(path).parent
        while str(parent).startswith("/content"):
            dirs.add(str(parent))
            if str(parent) == "/content":
                break
            parent = parent.parent

    @property
    def active_runtimes(self) -> dict[str, RuntimeAssignment]:
        return dict(self._runtimes)

    @property
    def active_runtime_count(self) -> int:
        return len(self._runtimes)

    def _accrue_runtime(self, provider_id: str, now: int | None = None) -> float:
        rt = self._runtimes.get(provider_id)
        if rt is None:
            return 0.0
        ts = now if now is not None else self.clock_ms()
        prev = self._last_billed_ms.get(provider_id, rt.created_at)
        elapsed_ms = max(0, ts - prev)
        if elapsed_ms <= 0:
            return 0.0
        delta_cu = round((elapsed_ms / 3_600_000.0) * rt.rate_per_hour, 4)
        if delta_cu > 0:
            self._last_billed_ms[provider_id] = ts
            self.balance = round(max(0.0, self.balance - delta_cu), 4)
        return delta_cu

    def _accrue_all(self, now: int | None = None) -> None:
        ts = now if now is not None else self.clock_ms()
        for pid in list(self._runtimes.keys()):
            self._accrue_runtime(pid, now=ts)

    def reset_faults(self) -> None:
        self.fault_mode = None
        self.unavailable_accelerators.clear()
        self.fail_next_allocates.clear()
        self.fail_next_terminates.clear()
        self.forced_gpu_util = None
        self.forced_vram_used_mb = None
        self._primary_failed_once = False

    def seed_orphan_runtime(
        self,
        *,
        provider_id: str | None = None,
        name: str = "orphan",
        accelerator: str = "L4",
        high_mem: bool = False,
    ) -> RuntimeAssignment:
        """Seed a pre-existing provider runtime to test startup reconciliation & orphan recovery."""
        acc = accelerator.upper()
        spec = GPU_BY_ID[acc]
        pid = provider_id or f"mock-rt-{uuid.uuid4().hex[:8]}"
        ts = self.clock_ms()
        rt = RuntimeAssignment(
            provider_id=pid,
            name=name,
            accelerator=acc,
            high_mem=high_mem,
            status="RUNNING",
            endpoint=f"mock://colab/{pid}",
            ssh_host="127.0.0.1",
            ssh_port=2222,
            created_at=ts,
            rate_per_hour=spec.rate_per_hour,
            vram_total_mb=float(spec.vram_gb * 1024),
        )
        self._runtimes[pid] = rt
        self._last_billed_ms[pid] = ts
        self._seed_virtual_fs(pid, ts=ts)
        return rt

    async def validate_config(self) -> None:
        if self.fault_mode == "config_error":
            raise ConfigError("Simulated invalid configuration / missing credentials")
        if self.fault_mode == "auth_401":
            raise AuthError("Simulated 401 unauthorized credentials", status_code=401)
        if self.fault_mode == "auth_403":
            raise AuthError("Simulated 403 forbidden credentials", status_code=403)

    async def get_usage(self) -> UsageInfo:
        if self.fault_mode == "auth_401":
            raise AuthError("Simulated 401 unauthorized while reading usage", status_code=401)
        if self.fault_mode == "auth_403":
            raise AuthError("Simulated 403 forbidden while reading usage", status_code=403)

        ts = self.clock_ms()
        self._accrue_all(now=ts)
        active_rate = round(sum(rt.rate_per_hour for rt in self._runtimes.values()), 4)
        return UsageInfo(
            balance=round(self.balance, 4),
            rate_per_hour=active_rate,
            active_assignments=len(self._runtimes),
            updated_at=ts,
            error=None,
        )

    async def list_runtimes(self) -> list[RuntimeAssignment]:
        return list(self._runtimes.values())

    async def allocate(
        self,
        *,
        name: str,
        accelerator: str,
        high_mem: bool = False,
        request_key: str | None = None,
    ) -> RuntimeAssignment:
        acc = accelerator.upper()
        if acc not in GPU_BY_ID:
            raise ConfigError(f"Unknown accelerator: {accelerator}")

        ts = self.clock_ms()
        self.allocate_call_count += 1
        self.allocate_calls.append(
            {
                "name": name,
                "accelerator": acc,
                "high_mem": high_mem,
                "request_key": request_key,
                "ts": ts,
            }
        )

        if self.allocate_delay_s > 0:
            await asyncio.sleep(self.allocate_delay_s)

        if self.fail_next_allocates:
            exc = self.fail_next_allocates.pop(0)
            raise exc

        if self.fault_mode == "config_error":
            raise ConfigError("Simulated invalid provider config")
        if self.fault_mode == "auth_401":
            raise AuthError("Simulated HTTP 401 Unauthorized from Colab", status_code=401)
        if self.fault_mode == "auth_403":
            raise AuthError("Simulated HTTP 403 Forbidden from Colab", status_code=403)
        if self.fault_mode == "rate_limit_429":
            raise RateLimitError("Simulated HTTP 429 Rate Limit", retry_after_s=0.01)
        if self.fault_mode == "capacity_503":
            raise CapacityError(f"Simulated HTTP 503 capacity exhausted for {acc}")
        if self.fault_mode == "capacity_503_primary" and not self._primary_failed_once:
            self._primary_failed_once = True
            raise CapacityError(f"Simulated HTTP 503 capacity exhausted for primary {acc}")
        if acc in self.unavailable_accelerators:
            raise CapacityError(f"Simulated HTTP 503 capacity exhausted for {acc}")

        spec = GPU_BY_ID[acc]
        provider_id = f"mock-rt-{uuid.uuid4().hex[:10]}"
        created_ts = self.clock_ms()
        rt = RuntimeAssignment(
            provider_id=provider_id,
            name=name,
            accelerator=acc,
            high_mem=high_mem,
            status="RUNNING",
            endpoint=f"mock://colab/{provider_id}",
            ssh_host="127.0.0.1",
            ssh_port=2222,
            created_at=created_ts,
            rate_per_hour=spec.rate_per_hour,
            vram_total_mb=float(spec.vram_gb * 1024),
        )

        if self.fault_mode == "timeout_ambiguous":
            self._runtimes[provider_id] = rt
            self._last_billed_ms[provider_id] = created_ts
            raise ProviderTimeoutError(
                "Simulated ambiguous allocation timeout after remote assignment",
                details={"name": name, "accelerator": acc},
            )
        if self.fault_mode == "timeout_clean":
            raise ProviderTimeoutError(
                "Simulated allocation timeout before remote assignment",
                details={"name": name, "accelerator": acc},
            )

        self._runtimes[provider_id] = rt
        self._last_billed_ms[provider_id] = created_ts
        self._deployed_recipes[provider_id] = set()
        self._seed_virtual_fs(provider_id, ts=created_ts)
        return rt

    async def terminate(self, provider_id: str, *, name: str | None = None) -> None:
        self.terminate_call_count += 1
        self.terminate_calls.append(provider_id)

        if self.fail_next_terminates:
            exc = self.fail_next_terminates.pop(0)
            raise exc

        if self.fault_mode == "terminate_fail":
            raise TerminationError(
                f"Simulated termination failure for {provider_id}",
                details={"provider_id": provider_id},
            )

        target_id = provider_id
        if target_id not in self._runtimes and name:
            for pid, rt in list(self._runtimes.items()):
                if rt.name == name:
                    target_id = pid
                    break

        if target_id not in self._runtimes:
            raise NotFoundError(f"Mock runtime {provider_id} is not active")

        self._accrue_runtime(target_id)
        self._runtimes.pop(target_id, None)
        self._last_billed_ms.pop(target_id, None)
        self._deployed_recipes.pop(target_id, None)
        self._filesystems.pop(target_id, None)
        self._dirs.pop(target_id, None)
        self.successful_terminations += 1

    async def probe_telemetry(
        self, provider_id: str, *, name: str | None = None
    ) -> TelemetrySample | None:
        self.probe_call_count += 1
        rt = self._runtimes.get(provider_id)
        if rt is None:
            return None

        ts = self.clock_ms()
        # Real elapsed billing continues even when telemetry is missing/stale!
        self._accrue_runtime(provider_id, now=ts)

        if self.fault_mode == "telemetry_missing":
            return None
        if self.fault_mode == "telemetry_stale":
            return TelemetrySample(
                ts=ts - 120_000,
                gpu_util=1.0,
                vram_used_mb=512.0,
                vram_total_mb=rt.vram_total_mb,
                temp_c=40.0,
                power_w=32.0,
                stale=True,
                source="mock-stale",
            )

        self._tick += 1
        has_recipes = bool(self._deployed_recipes.get(provider_id))
        if self.forced_gpu_util is not None:
            util = max(0.0, min(100.0, float(self.forced_gpu_util)))
        elif self.simulate_busy:
            util = round(72.0 + 14.0 * math.sin(self._tick * 0.7), 1)
        elif has_recipes:
            util = round(18.0 + 9.0 * math.sin(self._tick * 0.5), 1)
        else:
            util = round(2.2 + 1.1 * math.sin(self._tick * 0.6), 1)

        if self.forced_vram_used_mb is not None:
            vram_used = float(self.forced_vram_used_mb)
        else:
            base_frac = 0.42 if self.simulate_busy else (0.24 if has_recipes else 0.06)
            vram_used = round(rt.vram_total_mb * (base_frac + 0.02 * math.cos(self._tick * 0.4)), 1)

        temp_c = round(41.0 + util * 0.34, 1)
        max_tdp = {"T4": 70.0, "L4": 72.0, "A100": 400.0, "G4": 300.0, "H100": 700.0}.get(
            rt.accelerator, 150.0
        )
        power_w = round(max_tdp * (0.18 + 0.68 * (util / 100.0)), 1)

        return TelemetrySample(
            ts=ts,
            gpu_util=util,
            vram_used_mb=vram_used,
            vram_total_mb=rt.vram_total_mb,
            temp_c=temp_c,
            power_w=power_w,
            stale=False,
            source="mock-nvidia-smi",
        )

    async def exec_command(
        self,
        provider_id: str,
        command: str,
        *,
        name: str | None = None,
        timeout_s: float = 60.0,
    ) -> ExecResult:
        self.exec_call_count += 1
        rt = self._runtimes.get(provider_id)
        if rt is None:
            raise NotFoundError(f"Runtime {provider_id} is not active")

        started = time.monotonic()
        spec = GPU_BY_ID.get(rt.accelerator)
        gpu_name = spec.name if spec else rt.accelerator
        vram_mb = int(rt.vram_total_mb or 24576)

        if "nvidia-smi" in command:
            out = (
                f"+-----------------------------------------------------------------------------+\n"
                f"| NVIDIA-SMI 550.90.07    Driver Version: 550.90.07    CUDA Version: 12.4     |\n"
                f"| 0  {gpu_name:<28}  On  | 00000000:00:04.0 Off |              0 |\n"
                f"| N/A   48C    P0    54W / 120W |   1420MiB / {vram_mb}MiB |     12% Default |\n"
                f"+-----------------------------------------------------------------------------+\n"
            )
        elif "df -h" in command or "disk" in command:
            out = (
                "Filesystem      Size  Used Avail Use% Mounted on\n"
                "overlay         236G   41G  195G  18% /\n"
                "tmpfs            64M     0   64M   0% /dev\n"
            )
        elif "llama" in command:
            out = "[llama-factory] Gradio server listening on http://127.0.0.1:7860 (root_path=/llama)\n"
        elif "comfy" in command:
            out = "[comfyui] Starting server on 127.0.0.1:8188 --highvram (total VRAM ready)\n"
        elif "webui" in command:
            out = "[open-webui] Ready on http://127.0.0.1:3000 (model backend healthy)\n"
        else:
            out = f"[mock-exec:{rt.name}] executed: {command}\n"

        elapsed_ms = max(1, int((time.monotonic() - started) * 1000))
        return ExecResult(exit_code=0, stdout=out, stderr="", duration_ms=elapsed_ms)

    async def deploy_recipe(
        self,
        provider_id: str,
        recipe_id: str,
        *,
        name: str | None = None,
        on_stage: Callable[[str, str, int], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        if provider_id not in self._runtimes:
            raise NotFoundError(f"Runtime {provider_id} is not active")

        stages = [
            ("preflight", f"Checking VRAM & CUDA toolchain for {recipe_id}", 15),
            ("installing", f"Installing {recipe_id} packages (preserving Colab PyTorch)", 45),
            ("starting", f"Starting {recipe_id} service and binding loopback tunnel", 78),
            ("verifying", f"Probing health endpoint for {recipe_id}", 94),
            ("ready", f"{recipe_id} ready and reachable via reverse proxy", 100),
        ]
        for stage, msg, pct in stages:
            if provider_id not in self._runtimes:
                raise NotFoundError(f"Runtime {provider_id} stopped during {recipe_id} deployment")
            if on_stage:
                await on_stage(stage, msg, pct)
            if self.recipe_step_delay_s > 0:
                await asyncio.sleep(self.recipe_step_delay_s)

        if provider_id not in self._runtimes:
            raise NotFoundError(f"Runtime {provider_id} stopped before {recipe_id} finished")
        self._deployed_recipes.setdefault(provider_id, set()).add(recipe_id)
        return {"recipe_id": recipe_id, "status": "running"}

    async def run_job(
        self,
        provider_id: str,
        job: dict[str, Any],
        *,
        name: str | None = None,
        on_progress: Callable[[float, str], Awaitable[None]] | None = None,
    ) -> ExecResult:
        rt = self._runtimes.get(provider_id)
        if rt is None:
            raise NotFoundError(f"Runtime {provider_id} is not active")

        if self.fault_mode == "job_exception":
            raise RuntimeError("Simulated unhandled execution exception on remote runtime")

        started = time.monotonic()
        self.simulate_busy = True
        logs: list[str] = []
        job_name = str(job.get("name", "batch-job"))
        job_type = str(job.get("job_type", "lora_finetune"))
        try:
            steps = [
                (15.0, f"[init] Mounted runtime {rt.name} ({rt.accelerator}) for {job_name}"),
                (42.0, f"[run] Executing {job_type} step 1/3 — loss=1.4820, vram_ok=true"),
                (76.0, f"[run] Executing {job_type} step 2/3 — loss=0.9142, lr=2.0e-4"),
                (95.0, f"[save] Exporting artifact bundle for {job_name}"),
            ]
            for pct, line in steps:
                # Re-verify runtime still exists on every step (never report success after stop!)
                if provider_id not in self._runtimes:
                    raise NotFoundError(
                        f"Runtime {provider_id} terminated mid-execution of job '{job_name}'"
                    )
                logs.append(line)
                if on_progress:
                    await on_progress(pct, line)
                if self.job_step_delay_s > 0:
                    await asyncio.sleep(self.job_step_delay_s)

            if provider_id not in self._runtimes:
                raise NotFoundError(
                    f"Runtime {provider_id} terminated before job '{job_name}' could finish"
                )

            if self.fault_mode == "job_fail":
                err_line = "[error] Simulated execution failure (exit code 1)"
                logs.append(err_line)
                if on_progress:
                    await on_progress(100.0, err_line)
                return ExecResult(
                    exit_code=1,
                    stdout="\n".join(logs) + "\n",
                    stderr=err_line,
                    duration_ms=max(1, int((time.monotonic() - started) * 1000)),
                )

            done_line = f"[done] Job {job_name} completed cleanly"
            logs.append(done_line)
            if on_progress:
                await on_progress(100.0, done_line)

            # Accrue actual elapsed runtime cost cleanly (no fabricated unrelated balance jumps)
            self._accrue_runtime(provider_id)
            artifact = hashlib.sha256(
                f"{job.get('id')}:{job_name}:{job_type}:{rt.accelerator}".encode("utf-8")
            ).digest()

            return ExecResult(
                exit_code=0,
                stdout="\n".join(logs) + "\n",
                stderr="",
                duration_ms=max(1, int((time.monotonic() - started) * 1000)),
                artifact_bytes=artifact,
            )
        finally:
            self.simulate_busy = False

    async def list_files(
        self,
        provider_id: str,
        path: str = "/content",
        *,
        name: str | None = None,
    ) -> list[dict[str, Any]]:
        if provider_id not in self._runtimes:
            raise NotFoundError(f"Runtime {provider_id} is not active")
        clean_path = self._validate_content_path(path, allow_root=True)
        self._seed_virtual_fs(provider_id)
        dirs = self._dirs.get(provider_id, set())
        files = self._filesystems.get(provider_id, {})
        if clean_path not in dirs:
            raise NotFoundError(f"Remote directory not found: {clean_path}")

        prefix = clean_path.rstrip("/") + "/"
        entries: dict[str, dict[str, Any]] = {}
        now = self.clock_ms()

        for d in dirs:
            if d == clean_path or not d.startswith(prefix):
                continue
            rel = d[len(prefix) :]
            if "/" in rel:
                continue
            entries[rel] = {
                "name": rel,
                "path": d,
                "is_dir": True,
                "size": 0,
                "mtime_ms": now,
            }

        for fpath, (blob, mtime_ms) in files.items():
            if not fpath.startswith(prefix):
                continue
            rel = fpath[len(prefix) :]
            if "/" in rel:
                continue
            entries[rel] = {
                "name": rel,
                "path": fpath,
                "is_dir": False,
                "size": len(blob),
                "mtime_ms": int(mtime_ms),
            }

        result = list(entries.values())
        result.sort(key=lambda x: (0 if x["is_dir"] else 1, x["name"].lower()))
        return result

    async def upload_file(
        self,
        provider_id: str,
        local_path: Path | str,
        remote_path: str,
        *,
        name: str | None = None,
    ) -> None:
        if provider_id not in self._runtimes:
            raise NotFoundError(f"Runtime {provider_id} is not active")
        clean_remote = self._validate_content_path(remote_path, allow_root=False)
        src = Path(local_path)
        if not src.is_file():
            raise ConfigError(f"Local file does not exist: {src}")
        self._seed_virtual_fs(provider_id)
        self._ensure_parent_dirs(provider_id, clean_remote)
        ts = self.clock_ms()
        self._filesystems[provider_id][clean_remote] = (src.read_bytes(), ts)

    async def download_file(
        self,
        provider_id: str,
        remote_path: str,
        local_path: Path | str,
        *,
        name: str | None = None,
    ) -> bytes | None:
        if provider_id not in self._runtimes:
            raise NotFoundError(f"Runtime {provider_id} is not active")
        clean_remote = self._validate_content_path(remote_path, allow_root=False)
        self._seed_virtual_fs(provider_id)
        item = self._filesystems.get(provider_id, {}).get(clean_remote)
        if item is None:
            return None
        blob, _mtime = item
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(blob)
        return blob

    async def delete_file(
        self,
        provider_id: str,
        remote_path: str,
        *,
        name: str | None = None,
    ) -> None:
        if provider_id not in self._runtimes:
            raise NotFoundError(f"Runtime {provider_id} is not active")
        clean_remote = self._validate_content_path(remote_path, allow_root=False)
        self._seed_virtual_fs(provider_id)
        files = self._filesystems.get(provider_id, {})
        dirs = self._dirs.get(provider_id, set())
        if clean_remote in files:
            files.pop(clean_remote, None)
            return
        if clean_remote in dirs:
            prefix = clean_remote.rstrip("/") + "/"
            for fp in [k for k in files if k.startswith(prefix)]:
                files.pop(fp, None)
            for dp in [k for k in dirs if k == clean_remote or k.startswith(prefix)]:
                dirs.discard(dp)
            return
        raise NotFoundError(f"Remote path not found: {clean_remote}")

    def build_ssh_tunnel_command(
        self,
        provider_id: str,
        port_forwards: dict[int, int],
        *,
        name: str | None = None,
    ) -> list[str] | None:
        return None
