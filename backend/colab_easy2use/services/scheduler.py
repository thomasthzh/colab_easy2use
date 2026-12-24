"""Persistent SQLite overnight batch queue scheduler with atomic owner-verified claims & single-source billing."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import math
import uuid
from typing import Any

from ..config import GPU_BY_ID, Settings
from ..db.repositories import Repositories, now_ms
from ..providers.base import ColabProvider, ConfigError, NotFoundError, ProviderError
from .budget import utc_midnight_ms
from .events import EventBus
from .sessions import SessionService

logger = logging.getLogger(__name__)

VALID_JOB_TYPES: frozenset[str] = frozenset(
    {"lora_finetune", "comfy_batch", "hf_download", "custom_python"}
)

DEFAULT_JOB_HOURS: dict[str, float] = {
    "lora_finetune": 1.5,
    "comfy_batch": 0.6,
    "hf_download": 0.25,
    "custom_python": 0.5,
}

MAX_JOB_PAYLOAD_BYTES = 65_536
MAX_JOB_TIMEOUT_SECONDS = 86_400.0


def _validate_and_normalize_payload(
    job_type: str,
    payload: dict[str, Any] | None,
    *,
    dataset_id: str | None = None,
) -> dict[str, Any]:
    """Validate finite JSON bounds, finite positive timeout_s, and discriminated per-job_type fields."""
    if payload is None:
        data: dict[str, Any] = {}
    elif isinstance(payload, dict):
        data = dict(payload)
    else:
        raise ConfigError("Job payload must be a JSON object.")

    try:
        encoded = json.dumps(data, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Job payload must contain only finite JSON values: {exc}") from exc

    if len(encoded) > MAX_JOB_PAYLOAD_BYTES:
        raise ConfigError(
            f"Job payload exceeds maximum allowed size ({MAX_JOB_PAYLOAD_BYTES} bytes)."
        )

    if "timeout_s" in data and data["timeout_s"] is not None:
        raw_t = data["timeout_s"]
        if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)):
            raise ConfigError("payload.timeout_s must be a finite number in seconds.")
        t_val = float(raw_t)
        if not math.isfinite(t_val) or t_val < 1.0 or t_val > MAX_JOB_TIMEOUT_SECONDS:
            raise ConfigError(
                f"payload.timeout_s must be between 1 and {int(MAX_JOB_TIMEOUT_SECONDS)} seconds."
            )
        data["timeout_s"] = t_val

    if job_type == "custom_python":
        script = str(data.get("script") or data.get("command_or_target") or "").strip()
        if not script:
            raise ConfigError(
                "custom_python job requires a non-empty 'script' or 'command_or_target' in payload."
            )
    elif job_type == "hf_download":
        repo_id = str(data.get("repo_id") or data.get("command_or_target") or "").strip()
        if not repo_id:
            raise ConfigError(
                "hf_download job requires a non-empty 'repo_id' in payload."
            )
    elif job_type == "comfy_batch":
        wf = data.get("workflow")
        if wf is None:
            wf = data.get("workflow_json")
        wf_path = str(data.get("workflow_path") or "").strip()
        parsed_wf: dict[str, Any] | None = None
        if isinstance(wf, str) and wf.strip():
            try:
                parsed = json.loads(wf)
            except Exception as exc:
                raise ConfigError(
                    "comfy_batch 'workflow' must be a valid JSON object graph (not a bare filename)."
                ) from exc
            if not isinstance(parsed, dict) or not parsed:
                raise ConfigError("comfy_batch 'workflow' must decode to a non-empty JSON object.")
            parsed_wf = parsed
            data["workflow"] = parsed
        elif isinstance(wf, dict):
            if not wf:
                raise ConfigError("comfy_batch 'workflow' graph cannot be empty.")
            parsed_wf = wf
        elif not wf_path:
            raise ConfigError(
                "comfy_batch job requires a non-empty 'workflow' JSON graph or 'workflow_path'."
            )
        if parsed_wf is not None:
            # Every ComfyUI prompt node MUST be an object containing a non-empty string 'class_type'
            # AND at least one durable Save node (P1-11: PreviewImage alone is NOT a durable Save output!).
            save_classes = {
                "SaveImage",
                "SaveLatent",
                "SaveAnimatedWEBP",
                "SaveAnimatedPNG",
                "SaveVideo",
                "VHS_VideoCombine",
                "SaveAudio",
            }
            has_save_node = False
            for node_id, node_val in parsed_wf.items():
                if (
                    not isinstance(node_val, dict)
                    or not isinstance(node_val.get("class_type"), str)
                    or not node_val["class_type"].strip()
                ):
                    raise ConfigError(
                        f"comfy_batch workflow node '{node_id}' must be an object with a non-empty 'class_type'."
                    )
                ctype = node_val["class_type"].strip()
                if ctype in save_classes or ctype.startswith("Save"):
                    has_save_node = True
            if not has_save_node:
                raise ConfigError(
                    "comfy_batch workflow must include at least one durable Save node (e.g. SaveImage); PreviewImage alone is not permitted."
                )
    elif job_type == "lora_finetune":
        if "epochs" in data and data["epochs"] is not None:
            raw_ep = data["epochs"]
            if isinstance(raw_ep, bool) or not isinstance(raw_ep, (int, float)) or float(raw_ep) <= 0:
                raise ConfigError("lora_finetune 'epochs' must be a positive number.")
        if "lora_rank" in data and data["lora_rank"] is not None:
            raw_r = data["lora_rank"]
            if isinstance(raw_r, bool) or not isinstance(raw_r, int) or raw_r < 1 or raw_r > 512:
                raise ConfigError("lora_finetune 'lora_rank' must be an integer between 1 and 512.")
        model = str(data.get("model") or data.get("command_or_target") or "").strip()
        config_path = str(data.get("config_path") or "").strip()
        if not model and not config_path:
            raise ConfigError(
                "lora_finetune job requires a non-empty 'model' or 'config_path' in payload."
            )

    return data


def _make_job_fingerprint(
    *,
    owner: str,
    name: str,
    job_type: str,
    accelerator_pref: str,
    dataset_id: str | None,
    priority: int,
    max_retries: int,
    estimated_cu: float,
    payload: dict[str, Any],
) -> str:
    raw = json.dumps(
        {
            "owner": owner,
            "name": name,
            "job_type": job_type,
            "accelerator_pref": accelerator_pref,
            "dataset_id": dataset_id,
            "priority": int(priority),
            "max_retries": int(max_retries),
            "estimated_cu": round(float(estimated_cu), 4),
            "payload": payload,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


class BatchSchedulerService:
    """Executes queued batch jobs atomically on owner-matched Colab GPUs and drains safely."""

    def __init__(
        self,
        settings: Settings,
        repos: Repositories,
        provider: ColabProvider,
        sessions: SessionService,
        events: EventBus,
    ) -> None:
        self.settings = settings
        self.repos = repos
        self.provider = provider
        self.sessions = sessions
        self.events = events

        self._worker_id = f"sched_{uuid.uuid4().hex[:8]}"
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._run_lock = asyncio.Lock()
        self._job_locks: dict[str, asyncio.Lock] = {}
        self._active_job_task: asyncio.Task[Any] | None = None
        self._active_job_id: str | None = None
        self._active_attempt_id: str | None = None
        self._shutting_down: bool = False

    def _get_job_lock(self, job_id: str) -> asyncio.Lock:
        lock = self._job_locks.get(job_id)
        if lock is None:
            lock = asyncio.Lock()
            self._job_locks[job_id] = lock
        return lock

    @property
    def provider_scope(self) -> str:
        return self.settings.provider_scope

    async def recover_on_startup(self) -> int:
        """Re-queue or fail jobs left in RUNNING state from a previous process crash."""
        running_jobs = await self.repos.batch_jobs.list_by_status(
            ("RUNNING",), provider_scope=self.provider_scope
        )
        recovered = 0
        for job in running_jobs:
            if int(job["retries"]) < int(job["max_retries"]):
                await self.repos.batch_jobs.update(
                    job["id"],
                    {
                        "status": "QUEUED",
                        "retries": int(job["retries"]) + 1,
                        "attempt_id": None,
                        "worker_id": None,
                        "error": "Recovered after backend restart",
                    },
                )
            else:
                await self.repos.batch_jobs.update(
                    job["id"],
                    {
                        "status": "FAILED",
                        "finished_at": now_ms(),
                        "exit_code": -1,
                        "attempt_id": None,
                        "worker_id": None,
                        "error": "Interrupted by backend restart (max retries reached)",
                    },
                )
            recovered += 1
        return recovered

    async def get_queue_summary(self, *, owner: str | None = None) -> dict[str, Any]:
        counts = await self.repos.batch_jobs.counts(
            provider_scope=self.provider_scope, owner=owner
        )
        runtime_settings = await self.repos.settings.get_all()
        return {
            "pending": counts["pending"],
            "running": counts["running"],
            "paused": bool(runtime_settings.get("queue_paused", False)),
            "auto_stop_on_drain": bool(runtime_settings.get("auto_stop_on_drain", True)),
        }

    async def list_jobs(self, *, owner: str | None = None) -> dict[str, Any]:
        items = await self.repos.batch_jobs.list_all(
            provider_scope=self.provider_scope, owner=owner
        )
        runtime_settings = await self.repos.settings.get_all()
        est_total = await self.repos.batch_jobs.sum_pending_estimated_cu(
            provider_scope=self.provider_scope, owner=owner
        )
        return {
            "items": items,
            "paused": bool(runtime_settings.get("queue_paused", False)),
            "auto_stop_on_drain": bool(runtime_settings.get("auto_stop_on_drain", True)),
            "estimated_total_cu": est_total,
        }

    async def create_job(
        self,
        *,
        name: str,
        job_type: str,
        accelerator_pref: str = "L4",
        dataset_id: str | None = None,
        priority: int = 50,
        max_retries: int = 1,
        estimated_cu: float | None = None,
        payload: dict[str, Any] | None = None,
        owner: str = "local",
        request_key: str | None = None,
    ) -> dict[str, Any]:
        clean_name = (name or "").strip()
        if not clean_name:
            raise ConfigError("Job name cannot be empty.")
        if job_type not in VALID_JOB_TYPES:
            raise ConfigError(
                f"Invalid job_type '{job_type}'. Must be one of {sorted(VALID_JOB_TYPES)}."
            )
        acc = (accelerator_pref or "L4").strip().upper()
        if acc not in GPU_BY_ID:
            raise ConfigError(f"Unsupported accelerator_pref '{accelerator_pref}'.")

        if dataset_id is not None:
            ds = await self.repos.datasets.get(dataset_id)
            if ds is None:
                raise NotFoundError(f"Dataset '{dataset_id}' not found.")

        payload_dict = _validate_and_normalize_payload(
            job_type, payload, dataset_id=dataset_id
        )

        if estimated_cu is None:
            rate = GPU_BY_ID[acc].rate_per_hour
            hours = DEFAULT_JOB_HOURS.get(job_type, 0.5)
            estimated_cu = round(rate * hours, 4)

        norm_priority = int(priority)
        norm_retries = max(0, int(max_retries))
        fingerprint = _make_job_fingerprint(
            owner=owner,
            name=clean_name,
            job_type=job_type,
            accelerator_pref=acc,
            dataset_id=dataset_id,
            priority=norm_priority,
            max_retries=norm_retries,
            estimated_cu=float(estimated_cu),
            payload=payload_dict,
        )

        job, is_existing = await self.repos.batch_jobs.create_idempotent(
            {
                "owner": owner,
                "provider_scope": self.provider_scope,
                "dataset_id": dataset_id,
                "name": clean_name,
                "job_type": job_type,
                "payload": payload_dict,
                "accelerator_pref": acc,
                "estimated_cu": estimated_cu,
                "priority": norm_priority,
                "max_retries": norm_retries,
                "status": "QUEUED",
                "request_key": request_key,
                "request_fingerprint": fingerprint,
            }
        )
        if is_existing:
            stored_fp = job.get("request_fingerprint")
            if job.get("owner") != owner or (stored_fp and stored_fp != fingerprint):
                raise ProviderError(
                    f"Job Idempotency-Key '{request_key}' already exists with different parameters.",
                    code="idempotency_conflict",
                    status_code=409,
                )
            return job

        await self.events.publish(
            level="info",
            event_type="job.queued",
            entity_id=job["id"],
            owner=owner,
            message=f"Queued batch job '{clean_name}' ({job_type}, {acc}, est. {estimated_cu:.2f} CU)",
            payload={"job_id": job["id"], "priority": job["priority"], "accelerator_pref": acc},
        )
        return job

    async def patch_job(
        self,
        job_id: str,
        *,
        priority: int | None = None,
        name: str | None = None,
        accelerator_pref: str | None = None,
    ) -> dict[str, Any]:
        job = await self.repos.batch_jobs.get(job_id)
        if job is None:
            raise NotFoundError(f"Job '{job_id}' not found.")
        updates: dict[str, Any] = {}
        if priority is not None:
            updates["priority"] = int(priority)
        if name is not None:
            clean = name.strip()
            if not clean:
                raise ConfigError("Job name cannot be empty.")
            updates["name"] = clean
        if accelerator_pref is not None:
            acc = accelerator_pref.strip().upper()
            if acc not in GPU_BY_ID:
                raise ConfigError(f"Unsupported accelerator_pref '{accelerator_pref}'.")
            updates["accelerator_pref"] = acc

        updated = await self.repos.batch_jobs.update(job_id, updates)
        assert updated is not None
        # Round 7 P1-18: Re-evaluate drain-owned workers whenever job accelerator_pref/priority changes!
        if accelerator_pref is not None:
            await self._maybe_drain_stop()
        return updated

    async def cancel_job(self, job_id: str) -> dict[str, Any]:
        task_to_join: asyncio.Task[Any] | None = None
        did_cancel = False
        async with self._get_job_lock(job_id):
            job = await self.repos.batch_jobs.get(job_id)
            if job is None:
                raise NotFoundError(f"Job '{job_id}' not found.")
            if job["status"] == "SUCCEEDED":
                return job
            if job["status"] == "CANCELLED":
                if self._active_job_id == job_id and self._active_job_task is not None:
                    task_to_join = self._active_job_task
                updated = job
            else:
                updated = await self.repos.batch_jobs.update(
                    job_id,
                    {
                        "status": "CANCELLED",
                        "finished_at": now_ms(),
                        "attempt_id": None,
                        "worker_id": None,
                        "error": "Cancelled by user",
                    },
                    expected_status=("QUEUED", "WAITING_GPU", "RUNNING", "PAUSED", "FAILED"),
                )
                if updated is None:
                    latest = await self.repos.batch_jobs.get(job_id)
                    assert latest is not None
                    return latest
                did_cancel = True
                if self._active_job_id == job_id and self._active_job_task is not None:
                    task_to_join = self._active_job_task
                    task_to_join.cancel()

        # Round 9 P1-NEW-01: ALWAYS cancel & join active provider execution to completion
        # BEFORE returning CANCELLED so remote/provider execution never outlives public cancel!
        if task_to_join is not None:
            await self._cancel_and_join_task(task_to_join)

        if did_cancel:
            await self.events.publish(
                level="warn",
                event_type="job.cancelled",
                entity_id=job_id,
                owner=str(updated.get("owner") or "local"),
                message=f"Cancelled batch job '{updated['name']}'",
            )
            await self._maybe_drain_stop()
        return updated

    async def retry_job(self, job_id: str) -> dict[str, Any]:
        async with self._get_job_lock(job_id):
            job = await self.repos.batch_jobs.get(job_id)
            if job is None:
                raise NotFoundError(f"Job '{job_id}' not found.")
            # Atomic conditional transition (never clobbers a concurrently claimed RUNNING job!)
            updated = await self.repos.batch_jobs.update(
                job_id,
                {
                    "status": "QUEUED",
                    "session_id": None,
                    "retries": 0,
                    "progress_pct": 0.0,
                    "cu_used": 0.0,
                    "exit_code": None,
                    "artifact_checksum": None,
                    "attempt_id": None,
                    "worker_id": None,
                    "error": None,
                    "started_at": None,
                    "finished_at": None,
                },
                expected_status=("FAILED", "CANCELLED", "SUCCEEDED", "PAUSED", "WAITING_GPU", "QUEUED"),
            )
            if updated is None:
                raise ProviderError(
                    f"Job '{job_id}' is currently RUNNING and cannot be retried until it finishes or is cancelled.",
                    code="job_running",
                    status_code=409,
                )
        await self.events.publish(
            level="info",
            event_type="job.retried",
            entity_id=job_id,
            owner=str(updated.get("owner") or "local"),
            message=f"Re-queued batch job '{updated['name']}'",
        )
        return updated

    async def delete_job(self, job_id: str) -> bool:
        job = await self.repos.batch_jobs.get(job_id)
        if job is None:
            return False
        if job["status"] == "RUNNING":
            await self.cancel_job(job_id)
        async with self._get_job_lock(job_id):
            deleted = await self.repos.batch_jobs.delete(
                job_id, exclude_statuses=("RUNNING",)
            )
        if deleted:
            await self._maybe_drain_stop()
        return deleted

    async def control(
        self, *, action: str, auto_stop_on_drain: bool | None = None
    ) -> dict[str, Any]:
        if action == "pause":
            await self.repos.settings.patch({"queue_paused": True})
            await self.events.publish(
                level="info",
                event_type="queue.paused",
                message="Batch queue paused by user",
            )
        elif action == "resume":
            await self.repos.settings.patch({"queue_paused": False})
            await self.events.publish(
                level="info",
                event_type="queue.resumed",
                message="Batch queue resumed by user",
            )
        elif action == "toggle_auto_stop":
            current = bool(await self.repos.settings.get_value("auto_stop_on_drain", True))
            new_val = (not current) if auto_stop_on_drain is None else bool(auto_stop_on_drain)
            await self.repos.settings.patch({"auto_stop_on_drain": new_val})
            await self.events.publish(
                level="info",
                event_type="queue.auto_stop_toggled",
                message=f"Auto-stop GPU on queue drain {'enabled' if new_val else 'disabled'}",
                payload={"auto_stop_on_drain": new_val},
            )
            if new_val:
                await self._maybe_drain_stop()
        elif action == "drain_now":
            await self.repos.settings.patch({"queue_paused": False})
            asyncio.create_task(self.process_once(auto_start_gpu=False))
        else:
            raise ConfigError(f"Unsupported queue control action: {action}")

        return await self.get_queue_summary()

    @staticmethod
    def _compatible_prefs_for_gpu(session_accelerator: str) -> list[str]:
        """Return all accelerator_pref values whose VRAM requirement fits on `session_accelerator`."""
        spec = GPU_BY_ID.get(session_accelerator.upper())
        if spec is None:
            return [session_accelerator.upper()]
        return [
            gpu_id for gpu_id, gpu_spec in GPU_BY_ID.items() if gpu_spec.vram_gb <= spec.vram_gb
        ]

    async def process_once(
        self,
        *,
        auto_start_gpu: bool = False,
        job_timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Atomically claim and run at most one owner-compatible job on a managed GPU, then drain safely."""
        async with self._run_lock:
            runtime_settings = await self.repos.settings.get_all()
            if bool(runtime_settings.get("queue_paused", False)):
                return {"ran": False, "reason": "paused", "drained_stopped": False}

            peek_job = await self.repos.batch_jobs.next_runnable(
                provider_scope=self.provider_scope
            )
            if peek_job is None:
                drained = await self._maybe_drain_stop()
                return {"ran": False, "reason": "empty", "drained_stopped": drained}

            # HARD INVARIANT (P0-09 & Security P0-01): NEVER schedule on quarantined external sessions,
            # and `claim_next_runnable` atomically enforces session RUNNING + owner match (or shared_worker=1)!
            running_sessions = await self.repos.sessions.list_running(
                provider_scope=self.provider_scope,
                include_external=False,
            )
            selected_session: dict[str, Any] | None = None
            claimed_job: dict[str, Any] | None = None
            attempt_id = f"att_{uuid.uuid4().hex[:12]}"

            for sess in running_sessions:
                if sess.get("external_unmanaged"):
                    continue
                if not (sess.get("allow_scheduler") or sess.get("shared_worker")):
                    continue
                compat = self._compatible_prefs_for_gpu(str(sess["accelerator"]))
                async with self.sessions.get_lock(sess["id"]):
                    claimed = await self.repos.batch_jobs.claim_next_runnable(
                        worker_id=self._worker_id,
                        attempt_id=attempt_id,
                        session_id=sess["id"],
                        provider_scope=self.provider_scope,
                        compatible_accelerators=compat,
                    )
                if claimed is not None:
                    selected_session = sess
                    claimed_job = claimed
                    break

            if claimed_job is None or selected_session is None:
                if not running_sessions and auto_start_gpu:
                    start_res = await self.sessions.start_session(
                        accelerator=peek_job["accelerator_pref"],
                        session_name="batch-worker",
                        confirmed=True,
                        owner=peek_job["owner"],
                        allow_scheduler=True,
                    )
                    sess = start_res["session"]
                    compat = self._compatible_prefs_for_gpu(str(sess["accelerator"]))
                    async with self.sessions.get_lock(sess["id"]):
                        claimed_job = await self.repos.batch_jobs.claim_next_runnable(
                            worker_id=self._worker_id,
                            attempt_id=attempt_id,
                            session_id=sess["id"],
                            provider_scope=self.provider_scope,
                            compatible_accelerators=compat,
                        )
                    selected_session = sess

                if claimed_job is None or selected_session is None:
                    if peek_job["status"] != "WAITING_GPU":
                        await self.repos.batch_jobs.update(
                            peek_job["id"],
                            {"status": "WAITING_GPU"},
                            expected_status="QUEUED",
                        )
                    # Round 7 P1-18: Drain any running drain-owned workers whose compatible work is now empty!
                    drained = await self._maybe_drain_stop()
                    return {"ran": False, "reason": "waiting_gpu", "drained_stopped": drained}

            session = selected_session
            session_id = session["id"]
            provider_id = str(session["provider_id"])
            job = claimed_job
            job_id = job["id"]
            job_owner = str(job.get("owner") or "local")

            self._active_job_id = job_id
            self._active_attempt_id = attempt_id
            success_reported = False
            fatal_execution_error = False
            effective_timeout = float(self.settings.default_max_runtime_minutes * 60)

            # HARD INVARIANT (P1-05): ALL post-claim preparation & execution sits inside try/except/finally
            # so malformed runtime state can NEVER strand a claimed job in RUNNING!
            try:
                payload = dict(job.get("payload") or {})
                if job_timeout_s is not None:
                    t_val = float(job_timeout_s)
                    if not math.isfinite(t_val) or t_val <= 0:
                        raise ConfigError(f"Invalid job_timeout_s: {job_timeout_s!r}")
                    effective_timeout = t_val
                elif payload.get("timeout_s") is not None:
                    raw_t = payload["timeout_s"]
                    if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)):
                        raise ConfigError(f"Invalid payload.timeout_s: {raw_t!r}")
                    t_val = float(raw_t)
                    if not math.isfinite(t_val) or t_val < 1.0 or t_val > MAX_JOB_TIMEOUT_SECONDS:
                        raise ConfigError(f"Out-of-range payload.timeout_s: {raw_t!r}")
                    effective_timeout = t_val

                # Attach dataset content + format for real LoRA fine-tuning jobs (Product P0-02!)
                exec_job = dict(job)
                if job.get("dataset_id"):
                    ds = await self.repos.datasets.get(str(job["dataset_id"]))
                    if ds is not None:
                        exec_job["_dataset_content"] = ds.get("content_text", "")
                        exec_job["_dataset_name"] = ds.get("name", "dataset")
                        exec_job["_dataset_format"] = ds.get("format", "alpaca")

                # Establish clean accounting boundary BEFORE capturing cu_before (P2-03!)
                with contextlib.suppress(Exception):
                    await self.sessions.telemetry.probe_session(session_id)

                # Atomically revalidate attempt & register active task under per-job lock (P1-04 & Security P2-17!)
                async with self._get_job_lock(job_id):
                    latest_job = await self.repos.batch_jobs.get(job_id)
                    latest_sess = await self.repos.sessions.get(session_id)
                    if (
                        latest_job is None
                        or latest_job["status"] != "RUNNING"
                        or latest_job.get("attempt_id") != attempt_id
                    ):
                        return {
                            "ran": False,
                            "job_id": job_id,
                            "success_reported": False,
                            "drained_stopped": await self._maybe_drain_stop(session_id=session_id),
                        }
                    if latest_sess is None or latest_sess["status"] != "RUNNING":
                        # Session transitioned out of RUNNING after claim — requeue cleanly instead of stranding!
                        await self.repos.batch_jobs.update(
                            job_id,
                            {
                                "status": "QUEUED",
                                "session_id": None,
                                "attempt_id": None,
                                "worker_id": None,
                                "error": "Target session stopped before dispatch; re-queued",
                            },
                            expected_status="RUNNING",
                            expected_attempt_id=attempt_id,
                        )
                        return {
                            "ran": False,
                            "job_id": job_id,
                            "success_reported": False,
                            "drained_stopped": await self._maybe_drain_stop(session_id=session_id),
                        }

                    cu_before = float(
                        latest_sess.get("cu_used_exact") or latest_sess.get("cu_used") or 0.0
                    )
                    started_ms = now_ms()

                    async def _on_progress(pct: float, line: str) -> None:
                        await self.repos.batch_jobs.update(
                            job_id,
                            {"progress_pct": min(99.0, pct)},
                            expected_status="RUNNING",
                            expected_attempt_id=attempt_id,
                        )
                        await self.repos.batch_jobs.append_log(
                            job_id, line + "\n", expected_attempt_id=attempt_id
                        )
                        await self.sessions.watchdog.record_activity_async(
                            session_id=session_id, source=f"job:{job_id}"
                        )

                    coro = self.provider.run_job(
                        provider_id, exec_job, name=session["name"], on_progress=_on_progress
                    )
                    self._active_job_task = asyncio.create_task(coro)

                await self.events.publish(
                    level="info",
                    event_type="job.started",
                    entity_id=job_id,
                    owner=job_owner,
                    message=f"Running batch job '{job['name']}' on '{session['name']}' ({session['accelerator']})",
                    payload={"job_id": job_id, "session_id": session_id, "attempt_id": attempt_id},
                )

                res = await asyncio.wait_for(self._active_job_task, timeout=effective_timeout)

                # Round 9 Product P0-02: Real CLI flagship jobs MUST produce verified deliverable archives!
                if (
                    res.exit_code == 0
                    and not self.provider.is_mock
                    and job["job_type"] in {"lora_finetune", "comfy_batch", "hf_download"}
                ):
                    if not res.artifact_bytes:
                        res.exit_code = 1
                        res.stderr = (
                            (res.stderr + "\n" if res.stderr else "")
                            + "Required workload artifact bytes were missing or could not be retrieved."
                        )
                    elif job["job_type"] in {"lora_finetune", "comfy_batch"}:
                        from ..providers.cli import validate_workload_archive

                        valid_arch, arch_err = validate_workload_archive(
                            res.artifact_bytes, job_type=str(job["job_type"])
                        )
                        if not valid_arch:
                            res.exit_code = 1
                            res.artifact_bytes = None
                            res.stderr = (
                                (res.stderr + "\n" if res.stderr else "")
                                + f"Workload artifact verification failed: {arch_err}"
                            )

                if res.exit_code == 0:
                    checksum = (
                        hashlib.sha256(res.artifact_bytes).hexdigest()
                        if res.artifact_bytes is not None
                        else None
                    )
                    saved_artifact_path: str | None = None
                    if res.artifact_bytes:
                        # Round 9 Product P2-13: Reuse existing verified archive persisted by provider
                        # (matching job_id & SHA-256) so large bundles are NEVER written twice!
                        art_dir = self.settings.data_dir / "artifacts"
                        art_dir.mkdir(parents=True, exist_ok=True)
                        existing_match = None
                        for cand in sorted(art_dir.glob(f"{job_id}_*")):
                            if (
                                cand.is_file()
                                and cand.stat().st_size == len(res.artifact_bytes)
                                and hashlib.sha256(cand.read_bytes()).hexdigest() == checksum
                            ):
                                existing_match = cand
                                break
                        if existing_match is not None:
                            art_file = existing_match
                        else:
                            ext = (
                                ".tar.gz"
                                if res.artifact_bytes[:2] == b"\x1f\x8b"
                                else (
                                    ".json"
                                    if res.artifact_bytes.lstrip().startswith((b"{", b"["))
                                    else ".bin"
                                )
                            )
                            art_file = art_dir / f"{job_id}_artifact{ext}"
                            art_file.write_bytes(res.artifact_bytes)
                        saved_artifact_path = str(art_file)
                        await self.repos.batch_jobs.append_log(
                            job_id,
                            f"[artifact] Saved verified output bundle ({len(res.artifact_bytes)} bytes, sha256:{checksum[:16]}) to {art_file.name}\n",
                            expected_attempt_id=attempt_id,
                        )
                    # HARD INVARIANT (Backend P1-01 / Product P1-01):
                    # SINGLE-SOURCE ELAPSED BILLING! Advance session telemetry once to accrue any
                    # remaining elapsed time monotonically, then attribute ONLY the elapsed delta to
                    # `batch_jobs.cu_used` — NEVER add a second charge onto `sessions_ledger.cu_used`!
                    with contextlib.suppress(Exception):
                        await self.sessions.telemetry.probe_session(session_id)
                    sess_after = await self.repos.sessions.get(session_id)
                    cu_after = float(
                        (sess_after or {}).get("cu_used_exact")
                        or (sess_after or {}).get("cu_used")
                        or cu_before
                    )
                    elapsed_attributed_cu = round(max(0.0, cu_after - cu_before), 4)
                    if elapsed_attributed_cu <= 0.0:
                        elapsed_ms = max(1, now_ms() - started_ms)
                        rate = float(session.get("rate_per_hour") or 0.0)
                        elapsed_attributed_cu = round((elapsed_ms / 3_600_000.0) * rate, 4)

                    completed = await self.repos.batch_jobs.update(
                        job_id,
                        {
                            "status": "SUCCEEDED",
                            "progress_pct": 100.0,
                            "finished_at": now_ms(),
                            "exit_code": 0,
                            "cu_used": elapsed_attributed_cu,
                            "artifact_checksum": checksum,
                            "attempt_id": None,
                            "worker_id": None,
                            "error": None,
                        },
                        expected_status="RUNNING",
                        expected_attempt_id=attempt_id,
                    )
                    if completed is not None:
                        success_reported = True
                        await self.events.publish(
                            level="success",
                            event_type="job.succeeded",
                            entity_id=job_id,
                            owner=job_owner,
                            message=(
                                f"Job '{job['name']}' succeeded"
                                + (f" (sha256:{checksum[:12]}…)" if checksum else "")
                            ),
                            payload={
                                "job_id": job_id,
                                "artifact_checksum": checksum,
                                "artifact_path": saved_artifact_path,
                                "cu_used": elapsed_attributed_cu,
                            },
                        )
                else:
                    retries = int(job.get("retries") or 0)
                    max_retries = int(job.get("max_retries") or 0)
                    err_msg = (res.stderr or f"Process exited with code {res.exit_code}").strip()
                    if retries < max_retries:
                        updated = await self.repos.batch_jobs.update(
                            job_id,
                            {
                                "status": "QUEUED",
                                "retries": retries + 1,
                                "exit_code": res.exit_code,
                                "attempt_id": None,
                                "worker_id": None,
                                "error": err_msg,
                            },
                            expected_status="RUNNING",
                            expected_attempt_id=attempt_id,
                        )
                        if updated is not None:
                            await self.events.publish(
                                level="warn",
                                event_type="job.retrying",
                                entity_id=job_id,
                                owner=job_owner,
                                message=f"Job '{job['name']}' failed (code {res.exit_code}); retry {retries + 1}/{max_retries}",
                            )
                    else:
                        updated = await self.repos.batch_jobs.update(
                            job_id,
                            {
                                "status": "FAILED",
                                "finished_at": now_ms(),
                                "exit_code": res.exit_code,
                                "attempt_id": None,
                                "worker_id": None,
                                "error": err_msg,
                            },
                            expected_status="RUNNING",
                            expected_attempt_id=attempt_id,
                        )
                        if updated is not None:
                            await self.events.publish(
                                level="error",
                                event_type="job.failed",
                                entity_id=job_id,
                                owner=job_owner,
                                message=f"Job '{job['name']}' failed permanently: {err_msg}",
                                payload={"job_id": job_id, "exit_code": res.exit_code},
                            )

            except asyncio.CancelledError:
                # Round 8 P1-04: Cancel & join provider task to completion even under repeated CancelledError!
                await self._cancel_and_join_task(self._active_job_task)
                if self._shutting_down:
                    await self.repos.batch_jobs.update(
                        job_id,
                        {
                            "status": "QUEUED",
                            "attempt_id": None,
                            "worker_id": None,
                            "error": "Interrupted by graceful shutdown; re-queued",
                        },
                        expected_status="RUNNING",
                        expected_attempt_id=attempt_id,
                    )
                    raise

                await self.repos.batch_jobs.update(
                    job_id,
                    {
                        "status": "CANCELLED",
                        "finished_at": now_ms(),
                        "attempt_id": None,
                        "worker_id": None,
                        "error": "Job execution cancelled",
                    },
                    expected_status="RUNNING",
                    expected_attempt_id=attempt_id,
                )
                drained = await self._maybe_drain_stop(session_id=session_id)
                return {
                    "ran": True,
                    "job_id": job_id,
                    "success_reported": False,
                    "drained_stopped": drained,
                }

            except (asyncio.TimeoutError, Exception) as exc:
                # Round 8 P1-04: Also cancel & join provider task on timeout OR pre-await errors
                # (e.g., events.publish("job.started") failing AFTER _active_job_task was spawned)!
                await self._cancel_and_join_task(self._active_job_task)
                fatal_execution_error = True
                err_msg = (
                    f"Job timed out after {effective_timeout:.0f}s"
                    if isinstance(exc, asyncio.TimeoutError)
                    else str(exc)
                )
                await self.repos.batch_jobs.update(
                    job_id,
                    {
                        "status": "FAILED",
                        "finished_at": now_ms(),
                        "exit_code": -1,
                        "attempt_id": None,
                        "worker_id": None,
                        "error": err_msg,
                    },
                    expected_status="RUNNING",
                    expected_attempt_id=attempt_id,
                )
                with contextlib.suppress(Exception):
                    await self.events.publish(
                        level="error",
                        event_type="job.execution_error",
                        entity_id=job_id,
                        owner=job_owner,
                        message=f"Execution failure in '{job['name']}': {err_msg}; releasing GPU runtime for CU safety",
                        payload={"job_id": job_id, "error": err_msg},
                    )
            finally:
                if self._active_job_task is not None and not self._active_job_task.done():
                    await self._cancel_and_join_task(self._active_job_task)
                self._active_job_id = None
                self._active_attempt_id = None
                self._active_job_task = None

            drained_stopped = False
            if fatal_execution_error:
                with contextlib.suppress(Exception):
                    stop_res = await self.sessions.stop_session(
                        session_id=session_id, reason="job_execution_error_safety_stop"
                    )
                    drained_stopped = bool(
                        stop_res.get("ok") and not stop_res.get("cleanup_pending")
                    )
            else:
                drained_stopped = await self._maybe_drain_stop(session_id=session_id)

            return {
                "ran": True,
                "job_id": job_id,
                "success_reported": success_reported,
                "drained_stopped": drained_stopped,
            }

    async def _maybe_drain_stop(self, *, session_id: str | None = None) -> bool:
        """Reconcile EVERY per-session `drain_owned` managed worker (retaining marker on failed stop!)."""
        latest_settings = await self.repos.settings.get_all()
        if not bool(latest_settings.get("auto_stop_on_drain", True)):
            return False

        # Collect all candidate drain-owned sessions (both RUNNING and CLEANUP_PENDING so failed drain retries!)
        active = await self.repos.sessions.list_active(
            provider_scope=self.provider_scope, include_external=False
        )
        candidates: list[dict[str, Any]] = [
            s
            for s in active
            if (s.get("drain_owned") or (session_id is not None and s["id"] == session_id))
            and s["status"] in {"RUNNING", "STOPPING", "CLEANUP_PENDING"}
            and not s.get("external_unmanaged")
        ]
        if not candidates:
            return False

        any_stopped = False
        for cand in candidates:
            target_sid = cand["id"]
            lock = self.sessions.get_lock(target_sid)
            async with lock:
                sess = await self.repos.sessions.get(target_sid)
                if (
                    sess is None
                    or sess.get("external_unmanaged")
                    or sess["status"] not in {"RUNNING", "STOPPING", "CLEANUP_PENDING"}
                ):
                    continue

                # For RUNNING sessions, check if any COMPATIBLE pending/running jobs remain for this worker (P1-18!)
                if sess["status"] == "RUNNING":
                    job_owner_filter = (
                        None if sess.get("shared_worker") else str(sess.get("owner") or "local")
                    )
                    compat = self._compatible_prefs_for_gpu(str(sess["accelerator"]))
                    if await self.repos.batch_jobs.has_compatible_work(
                        compat,
                        owner=job_owner_filter,
                        provider_scope=self.provider_scope,
                    ):
                        continue

                stop_res = await self.sessions._stop_locked(
                    sess, reason="queue_drained_auto_stop"
                )
                if (
                    stop_res.get("ok")
                    and not stop_res.get("already_stopped")
                    and not stop_res.get("cleanup_pending")
                ):
                    any_stopped = True
                    final_sess = stop_res.get("session") or sess
                    est_saved = await self._compute_bounded_drain_savings(final_sess)
                    if est_saved > 0:
                        await self.repos.settings.increment_cu_saved(
                            est_saved, credit_key=f"drain:{target_sid}"
                        )
                    await self.events.publish(
                        level="success",
                        event_type="queue.drained_auto_stop",
                        entity_id=target_sid,
                        owner=str(sess.get("owner") or "local"),
                        message=f"Batch queue drained cleanly — auto-stopped GPU runtime '{sess['name']}'",
                        payload={"estimated_cu_saved": est_saved},
                    )
        return any_stopped

    async def _compute_bounded_drain_savings(self, session: dict[str, Any]) -> float:
        rate = float(session.get("rate_per_hour") or 0.0)
        if rate <= 0:
            return 0.0
        ts = now_ms()
        settings = await self.repos.settings.get_all()
        cu_used = float(session.get("cu_used") or 0.0)
        bounds: list[float] = [rate * 1.5]
        if session.get("cu_cap") is not None:
            bounds.append(max(0.0, float(session["cu_cap"]) - cu_used))
        if settings.get("session_cu_cap") is not None:
            bounds.append(max(0.0, float(settings["session_cu_cap"]) - cu_used))
        if settings.get("daily_cu_cap") is not None:
            daily_used = await self.repos.sessions.sum_daily_cu_used(
                utc_midnight_ms(ts), provider_scope=self.provider_scope
            )
            bounds.append(max(0.0, float(settings["daily_cu_cap"]) - daily_used))

        max_rt_min = int(
            settings.get("max_runtime_minutes", self.settings.default_max_runtime_minutes)
        )
        started_at = int(session.get("started_at") or session.get("created_at") or ts)
        rem_rt_ms = max(0, (max_rt_min * 60 * 1000) - max(0, ts - started_at))
        bounds.append((rem_rt_ms / 3_600_000.0) * rate)

        has_bal = await self.repos.cu_snapshots.has_authoritative_snapshot(
            as_of_ts=ts, provider_scope=self.provider_scope
        )
        if has_bal:
            est_bal = await self.repos.cu_snapshots.estimated_current_balance(
                as_of_ts=ts, provider_scope=self.provider_scope
            )
            bounds.append(max(0.0, est_bal))

        return round(max(0.0, min(bounds)), 4)

    async def start_loop(self) -> None:
        self._shutting_down = False
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="colab-scheduler-loop")

    @staticmethod
    async def _cancel_and_join_task(task: asyncio.Task[Any] | None) -> None:
        """Cancel and wait for a provider task to finish even under repeated CancelledError (P1-04)."""
        if task is None:
            return
        if not task.done():
            task.cancel()
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except BaseException:
                break

    async def stop_loop(self) -> None:
        self._shutting_down = True
        self._stop_event.set()
        if self._active_job_task is not None and not self._active_job_task.done():
            await self._cancel_and_join_task(self._active_job_task)
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None

    async def _run_loop(self) -> None:
        interval = max(0.5, float(self.settings.scheduler_interval_s))
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
                break
            except asyncio.TimeoutError:
                pass
            try:
                await self.process_once(auto_start_gpu=False)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Scheduler loop error: %s", exc)
