"""Persistent SQLite overnight batch queue scheduler with atomic owner-verified claims & single-source billing."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import math
import os
import uuid
from typing import Any

from ..config import GPU_BY_ID, Settings
from ..db.repositories import DatasetConflictError, Repositories, RevisionConflictError, now_ms
from ..providers.base import ColabProvider, ConfigError, NotFoundError, ProviderError
from .allocation_policy import KeyedLockRegistry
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
        if wf is None:
            wf = data.get("comfy_workflow")
        wf_path = str(data.get("workflow_path") or "").strip()
        if wf_path:
            if ".." in wf_path or any(ord(ch) < 32 for ch in wf_path):
                raise ConfigError("comfy_batch 'workflow_path' must not contain '..' or control characters.")
            data["workflow_path"] = wf_path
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
        if "lora_alpha" in data and data["lora_alpha"] is not None:
            raw_a = data["lora_alpha"]
            if isinstance(raw_a, bool) or not isinstance(raw_a, (int, float)) or float(raw_a) <= 0:
                raise ConfigError("lora_finetune 'lora_alpha' must be a positive number.")
        if "rs_lora" in data and data["rs_lora"] is not None:
            data["rs_lora"] = bool(data["rs_lora"])
        if "target_modules" in data and data["target_modules"] is not None:
            if not isinstance(data["target_modules"], list) or not all(
                isinstance(m, str) and m.strip() for m in data["target_modules"]
            ):
                raise ConfigError("lora_finetune 'target_modules' must be a list of non-empty strings.")
            data["target_modules"] = [m.strip() for m in data["target_modules"]]
        if "seq_len" in data and data["seq_len"] is not None:
            raw_sl = data["seq_len"]
            if isinstance(raw_sl, bool) or not isinstance(raw_sl, int) or raw_sl < 64 or raw_sl > 131072:
                raise ConfigError("lora_finetune 'seq_len' must be an integer between 64 and 131072.")
        if "batch_size" in data and data["batch_size"] is not None:
            raw_bs = data["batch_size"]
            if isinstance(raw_bs, bool) or not isinstance(raw_bs, int) or raw_bs < 1 or raw_bs > 1024:
                raise ConfigError("lora_finetune 'batch_size' must be an integer between 1 and 1024.")
        model = str(data.get("model") or data.get("model_id") or data.get("command_or_target") or "").strip()
        config_path = str(data.get("config_path") or "").strip()
        if not model and not config_path:
            raise ConfigError(
                "lora_finetune job requires a non-empty 'model' or 'config_path' in payload."
            )
        if model and not data.get("model"):
            data["model"] = model

    return data


def _make_job_fingerprint(
    *,
    owner: str,
    name: str,
    job_type: str,
    accelerator_pref: str,
    dataset_id: str | None,
    expected_dataset_sha256: str | None = None,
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
            "expected_dataset_sha256": expected_dataset_sha256,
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
        self._job_lock_registry = KeyedLockRegistry()
        self._active_job_task: asyncio.Task[Any] | None = None
        self._active_job_id: str | None = None
        self._active_attempt_id: str | None = None
        self._drain_tasks: set[asyncio.Task[Any]] = set()
        self._shutting_down: bool = False

    def _job_lock(self, job_id: str) -> contextlib.AbstractAsyncContextManager[None]:
        return self._job_lock_registry.lock(job_id)

    @property
    def provider_scope(self) -> str:
        return self.settings.provider_scope

    async def recover_on_startup(self) -> int:
        """Recover jobs left in RUNNING/CANCELLING/RECOVERING state after a backend crash."""
        running_jobs = await self.repos.batch_jobs.list_by_status(
            ("RUNNING", "CANCELLING", "RECOVERING"), provider_scope=self.provider_scope
        )
        recovered = 0
        for job in running_jobs:
            if job["status"] == "CANCELLING":
                await self.repos.batch_jobs.update(
                    job["id"],
                    {
                        "status": "CANCELLED",
                        "finished_at": now_ms(),
                        "attempt_id": None,
                        "worker_id": None,
                        "error": job.get("error") or "Cancelled across backend restart",
                    },
                    provider_scope=self.provider_scope,
                )
            elif int(job["retries"]) < int(job["max_retries"]):
                await self.repos.batch_jobs.update(
                    job["id"],
                    {
                        "status": "QUEUED",
                        "retries": int(job["retries"]) + 1,
                        "attempt_id": None,
                        "worker_id": None,
                        "error": "Recovered after backend restart",
                    },
                    provider_scope=self.provider_scope,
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
                    provider_scope=self.provider_scope,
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
        expected_dataset_sha256: str | None = None,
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

        if dataset_id is None and expected_dataset_sha256 is not None:
            raise ConfigError("expected_dataset_sha256 requires dataset_id.")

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
            expected_dataset_sha256=expected_dataset_sha256,
            priority=norm_priority,
            max_retries=norm_retries,
            estimated_cu=float(estimated_cu),
            payload=payload_dict,
        )

        # BE-P1-08: Check idempotency BEFORE validating expected_dataset_sha256 against mutable dataset HEAD
        # so idempotent retries succeed even after subsequent dataset edits/renames!
        dataset_snapshot_sha256: str | None = None
        async with self.repos.db.transaction(immediate=True) as conn:
            if request_key:
                existing = await self.repos.batch_jobs.find_idempotent(
                    request_key,
                    owner=owner,
                    provider_scope=self.provider_scope,
                    conn=conn,
                )
                if existing is not None:
                    stored_fp = existing.get("request_fingerprint")
                    if existing.get("owner") != owner or (stored_fp and stored_fp != fingerprint):
                        raise ProviderError(
                            f"Job Idempotency-Key '{request_key}' already exists with different parameters.",
                            code="idempotency_conflict",
                            status_code=409,
                        )
                    return existing

            if dataset_id is not None:
                async with conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)) as cur:
                    ds_row = await cur.fetchone()
                ds = self.repos.datasets.decode(dict(ds_row) if ds_row is not None else None)
                if ds is None:
                    raise NotFoundError(f"Dataset '{dataset_id}' not found.")
                actual_sha = str(ds.get("sha256") or "")
                if expected_dataset_sha256 is not None and actual_sha != str(expected_dataset_sha256):
                    raise DatasetConflictError(
                        current=ds,
                        message=(
                            f"Dataset '{dataset_id}' changed since preview "
                            f"(expected sha256 {expected_dataset_sha256[:12]}, actual {actual_sha[:12]})."
                        ),
                    )
                snap = await self.repos.dataset_snapshots.put(
                    str(ds.get("content_text") or ""),
                    sha256=actual_sha or None,
                    line_count=int(ds.get("row_count") or 0),
                    conn=conn,
                )
                dataset_snapshot_sha256 = str(snap["sha256"])
                # Snapshot immutable dataset metadata into job payload at enqueue time
                payload_dict = dict(payload_dict)
                payload_dict["dataset_format"] = str(ds.get("format") or "alpaca")
                payload_dict["dataset_name"] = str(ds.get("name") or "dataset")

            job, is_existing = await self.repos.batch_jobs.create_idempotent(
                {
                    "owner": owner,
                    "provider_scope": self.provider_scope,
                    "dataset_id": dataset_id,
                    "dataset_snapshot_sha256": dataset_snapshot_sha256,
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
                },
                conn=conn,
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
        expected_progress_seq: int | None = None,
    ) -> dict[str, Any]:
        job = await self.repos.batch_jobs.get(job_id, provider_scope=self.provider_scope)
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

        updated = await self.repos.batch_jobs.update(
            job_id,
            updates,
            expected_progress_seq=expected_progress_seq,
            provider_scope=self.provider_scope,
        )
        if updated is None:
            current = await self.repos.batch_jobs.get(job_id, provider_scope=self.provider_scope)
            if current is None:
                raise NotFoundError(f"Job '{job_id}' not found.")
            raise RevisionConflictError(
                int(expected_progress_seq or 0),
                int(current.get("progress_seq") or 0),
                current=current,
                resource="job",
            )
        # Round 7 P1-18: Re-evaluate drain-owned workers whenever job accelerator_pref/priority changes!
        if accelerator_pref is not None:
            await self._maybe_drain_stop()
        return updated

    async def cancel_job(self, job_id: str) -> dict[str, Any]:
        task_to_join: asyncio.Task[Any] | None = None
        did_cancel = False
        async with self._job_lock_registry.lock(job_id):
            job = await self.repos.batch_jobs.get(job_id, provider_scope=self.provider_scope)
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
                    expected_status=(
                        "QUEUED",
                        "WAITING_GPU",
                        "RUNNING",
                        "CANCELLING",
                        "PAUSED",
                        "FAILED",
                        "BLOCKED_QUOTA",
                        "RETRYABLE",
                        "RECOVERING",
                        "RECOVERY_PENDING",
                        "VERIFYING_ARTIFACT",
                    ),
                    provider_scope=self.provider_scope,
                )
                if updated is None:
                    latest = await self.repos.batch_jobs.get(job_id, provider_scope=self.provider_scope)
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
        async with self._job_lock_registry.lock(job_id):
            job = await self.repos.batch_jobs.get(job_id, provider_scope=self.provider_scope)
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
                expected_status=(
                    "FAILED",
                    "CANCELLED",
                    "SUCCEEDED",
                    "PAUSED",
                    "WAITING_GPU",
                    "QUEUED",
                    "RETRYABLE",
                    "BLOCKED_QUOTA",
                    "RECOVERY_PENDING",
                ),
                provider_scope=self.provider_scope,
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
        job = await self.repos.batch_jobs.get(job_id, provider_scope=self.provider_scope)
        if job is None:
            return False
        if job["status"] in {"RUNNING", "CANCELLING"}:
            await self.cancel_job(job_id)
        async with self._job_lock_registry.lock(job_id):
            deleted = await self.repos.batch_jobs.delete(
                job_id,
                exclude_statuses=("RUNNING", "CANCELLING"),
                provider_scope=self.provider_scope,
            )
        if deleted:
            await self._maybe_drain_stop()
        return deleted

    async def control(
        self,
        *,
        action: str,
        auto_stop_on_drain: bool | None = None,
        expected_revision: int | None = None,
        require_revision: bool = False,
    ) -> dict[str, Any]:
        if action == "pause":
            updated_settings = await self.repos.settings.patch(
                {"queue_paused": True},
                expected_revision=expected_revision,
                require_revision=require_revision,
            )
            await self.events.publish(
                level="info",
                event_type="queue.paused",
                message="Batch queue paused by user",
            )
        elif action == "resume":
            updated_settings = await self.repos.settings.patch(
                {"queue_paused": False},
                expected_revision=expected_revision,
                require_revision=require_revision,
            )
            await self.events.publish(
                level="info",
                event_type="queue.resumed",
                message="Batch queue resumed by user",
            )
        elif action == "toggle_auto_stop":
            current = bool(await self.repos.settings.get_value("auto_stop_on_drain", True))
            new_val = (not current) if auto_stop_on_drain is None else bool(auto_stop_on_drain)
            updated_settings = await self.repos.settings.patch(
                {"auto_stop_on_drain": new_val},
                expected_revision=expected_revision,
                require_revision=require_revision,
            )
            await self.events.publish(
                level="info",
                event_type="queue.auto_stop_toggled",
                message=f"Auto-stop GPU on queue drain {'enabled' if new_val else 'disabled'}",
                payload={"auto_stop_on_drain": new_val},
            )
            if new_val:
                await self._maybe_drain_stop()
        elif action == "drain_now":
            updated_settings = await self.repos.settings.patch(
                {"queue_paused": False},
                expected_revision=expected_revision,
                require_revision=require_revision,
            )
            drain_task = asyncio.create_task(
                self.process_once(auto_start_gpu=False), name="scheduler-drain-now"
            )
            self._drain_tasks.add(drain_task)
            drain_task.add_done_callback(self._drain_tasks.discard)
        else:
            raise ConfigError(f"Unsupported queue control action: {action}")

        summary = await self.get_queue_summary()
        summary["revision"] = int(updated_settings.get("revision") or 1)
        return summary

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
            lock_fn = getattr(self.sessions, "get_emergency_lock_state", None)
            if callable(lock_fn):
                lock_state = await lock_fn()
                if lock_state.get("emergency_stop_locked"):
                    return {"ran": False, "reason": "emergency_stop_locked", "drained_stopped": False}
            runtime_settings = await self.repos.settings.get_all()
            if bool(runtime_settings.get("queue_paused", False)):
                return {"ran": False, "reason": "paused", "drained_stopped": False}

            auth_mode = str(getattr(self.settings, "auth_mode", "none") or "none").strip().lower()
            raw_fwd_admins = getattr(
                self.settings,
                "forward_auth_admin_users",
                os.environ.get("COLAB_FORWARD_AUTH_ADMIN_USERS", ""),
            )
            if isinstance(raw_fwd_admins, str):
                fwd_admins = {p.strip() for p in raw_fwd_admins.split(",") if p.strip()}
            else:
                fwd_admins = {str(p).strip() for p in (raw_fwd_admins or ()) if str(p).strip()}

            # Gate on owner's core quota projection without cross-owner HoL blocking (BE-P1-08):
            # mark quota-blocked owners' jobs BLOCKED_QUOTA and continue inspecting other owners' eligible jobs in the same tick!
            blocked_owners_seen: set[str] = set()
            peek_job: dict[str, Any] | None = None
            peek_is_admin = False
            while True:
                cand_job = await self.repos.batch_jobs.next_runnable(
                    provider_scope=self.provider_scope
                )
                if cand_job is None:
                    drained = await self._maybe_drain_stop()
                    return {
                        "ran": False,
                        "reason": "blocked_quota" if blocked_owners_seen else "empty",
                        "drained_stopped": drained,
                    }

                cand_owner = str(cand_job.get("owner") or "local")
                cand_is_admin = (
                    auth_mode == "none"
                    or (auth_mode == "token" and cand_owner in {"token-user", "local"})
                    or (auth_mode == "forward_auth" and cand_owner in fwd_admins)
                )
                owner_quota = await self.repos.user_quotas.get_profile(cand_owner)
                if (owner_quota is None and auth_mode != "none" and not cand_is_admin) or (
                    owner_quota is not None
                    and (
                        not owner_quota.compute_enabled
                        or (
                            owner_quota.expires_at_ms is not None
                            and now_ms() >= int(owner_quota.expires_at_ms)
                        )
                    )
                ):
                    if cand_owner in blocked_owners_seen:
                        return {"ran": False, "reason": "blocked_quota", "drained_stopped": False}
                    blocked_owners_seen.add(cand_owner)
                    await self.repos.batch_jobs.block_owner_queued_jobs(
                        cand_owner,
                        reason=(
                            "Owner has no enabled compute quota grant"
                            if owner_quota is None
                            else "Owner compute paused or quota expired"
                        ),
                        provider_scope=self.provider_scope,
                    )
                    continue

                peek_job = cand_job
                peek_is_admin = cand_is_admin
                break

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
                async with self.sessions._session_lock_registry.lock(sess["id"]):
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
                        is_admin=peek_is_admin,
                    )
                    sess = start_res["session"]
                    compat = self._compatible_prefs_for_gpu(str(sess["accelerator"]))
                    async with self.sessions._session_lock_registry.lock(sess["id"]):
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
                            provider_scope=self.provider_scope,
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

                # Attach IMMUTABLE dataset content strictly from `dataset_snapshots` (Section 5.4 / P1-09)!
                # Editing the mutable `datasets` row after enqueue can NEVER mutate a queued job's input!
                exec_job = dict(job)
                exec_job["payload"] = dict(payload)
                snap_sha = job.get("dataset_snapshot_sha256")
                if snap_sha:
                    snap = await self.repos.dataset_snapshots.get(str(snap_sha))
                    if snap is None:
                        raise ConfigError(
                            f"Immutable dataset snapshot '{snap_sha}' is missing for job '{job_id}'."
                        )
                    exec_job["_dataset_content"] = str(snap.get("content_text") or "")
                    exec_job["_dataset_sha256"] = str(snap_sha)
                    snap_ds_name = payload.get("dataset_name")
                    snap_ds_format = payload.get("dataset_format")
                    if job.get("dataset_id") and (not snap_ds_name or not snap_ds_format):
                        ds_meta = await self.repos.datasets.get(str(job["dataset_id"]))
                        if ds_meta is not None:
                            snap_ds_name = snap_ds_name or ds_meta.get("name", "dataset")
                            snap_ds_format = snap_ds_format or ds_meta.get("format", "alpaca")
                    exec_job["_dataset_name"] = str(snap_ds_name or "dataset")
                    exec_job["_dataset_format"] = str(snap_ds_format or "alpaca")
                elif job.get("dataset_id"):
                    ds = await self.repos.datasets.get(str(job["dataset_id"]))
                    if ds is not None:
                        exec_job["_dataset_content"] = ds.get("content_text", "")
                        exec_job["_dataset_name"] = ds.get("name", "dataset")
                        exec_job["_dataset_format"] = ds.get("format", "alpaca")

                # Establish clean accounting boundary BEFORE capturing cu_before (P2-03!)
                with contextlib.suppress(Exception):
                    await self.sessions.telemetry.probe_session(session_id)

                # Atomically revalidate attempt & register active task under per-job lock (P1-04 & Security P2-17!)
                async with self._job_lock_registry.lock(job_id):
                    latest_job = await self.repos.batch_jobs.get(job_id, provider_scope=self.provider_scope)
                    latest_sess = await self.repos.sessions.get(session_id)
                    if (
                        latest_job is None
                        or latest_job["status"] != "RUNNING"
                        or latest_job.get("attempt_id") != attempt_id
                    ):
                        if (
                            latest_job is not None
                            and latest_job["status"] == "CANCELLING"
                            and latest_job.get("attempt_id") == attempt_id
                        ):
                            await self.repos.batch_jobs.update(
                                job_id,
                                {
                                    "status": "CANCELLED",
                                    "finished_at": now_ms(),
                                    "attempt_id": None,
                                    "worker_id": None,
                                    "error": latest_job.get("error") or "Job cancelled before dispatch",
                                },
                                expected_status="CANCELLING",
                                expected_attempt_id=attempt_id,
                                provider_scope=self.provider_scope,
                            )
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
                            provider_scope=self.provider_scope,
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
                        upd = await self.repos.batch_jobs.update(
                            job_id,
                            {"progress_pct": min(99.0, pct)},
                            expected_status="RUNNING",
                            expected_attempt_id=attempt_id,
                            provider_scope=self.provider_scope,
                        )
                        if upd is None:
                            cur_j = await self.repos.batch_jobs.get(
                                job_id, provider_scope=self.provider_scope
                            )
                            if cur_j is not None and cur_j["status"] in {"CANCELLING", "CANCELLED"}:
                                active_t = self._active_job_task
                                if active_t is not None and not active_t.done():
                                    active_t.cancel()
                            return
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

                # Cooperative DB cancellation watcher: cancels active provider task immediately
                # if stop_session() / admin owner-terminate flips status -> CANCELLING (BE-P0-09).
                async def _watch_cancelling() -> None:
                    while self._active_job_task is not None and not self._active_job_task.done():
                        await asyncio.sleep(0.15)
                        cur_j = await self.repos.batch_jobs.get(
                            job_id, provider_scope=self.provider_scope
                        )
                        if cur_j is not None and cur_j["status"] in {"CANCELLING", "CANCELLED"}:
                            if self._active_job_task is not None and not self._active_job_task.done():
                                self._active_job_task.cancel()
                            return

                cancel_watcher = asyncio.create_task(
                    _watch_cancelling(), name=f"job-cancel-watch-{job_id[:8]}"
                )
                try:
                    res = await asyncio.wait_for(self._active_job_task, timeout=effective_timeout)
                finally:
                    cancel_watcher.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await cancel_watcher

                # If external stop_session/admin-terminate marked CANCELLING while provider finished,
                # honor cancellation deterministically instead of stranding in CANCELLING!
                post_job = await self.repos.batch_jobs.get(
                    job_id, provider_scope=self.provider_scope
                )
                if post_job is not None and post_job["status"] == "CANCELLING":
                    await self.repos.batch_jobs.update(
                        job_id,
                        {
                            "status": "CANCELLED",
                            "finished_at": now_ms(),
                            "attempt_id": None,
                            "worker_id": None,
                            "error": post_job.get("error") or "Job cancelled while running",
                        },
                        expected_status=("RUNNING", "CANCELLING"),
                        expected_attempt_id=attempt_id,
                        provider_scope=self.provider_scope,
                    )
                    drained = await self._maybe_drain_stop(session_id=session_id)
                    return {
                        "ran": True,
                        "job_id": job_id,
                        "success_reported": False,
                        "drained_stopped": drained,
                    }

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
                        provider_scope=self.provider_scope,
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
                            provider_scope=self.provider_scope,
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
                            provider_scope=self.provider_scope,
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
                # Round 8 P1-04 & BE-P0-09: Cancel & join provider task, then finalize RUNNING|CANCELLING cleanly!
                await self._cancel_and_join_task(self._active_job_task)
                cur_cancel = await self.repos.batch_jobs.get(
                    job_id, provider_scope=self.provider_scope
                )
                if self._shutting_down and (cur_cancel is None or cur_cancel["status"] != "CANCELLING"):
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
                        provider_scope=self.provider_scope,
                    )
                    raise

                await self.repos.batch_jobs.update(
                    job_id,
                    {
                        "status": "CANCELLED",
                        "finished_at": now_ms(),
                        "attempt_id": None,
                        "worker_id": None,
                        "error": (cur_cancel.get("error") if cur_cancel else None)
                        or "Job execution cancelled",
                    },
                    expected_status=("RUNNING", "CANCELLING"),
                    expected_attempt_id=attempt_id,
                    provider_scope=self.provider_scope,
                )
                if self._shutting_down:
                    raise
                drained = await self._maybe_drain_stop(session_id=session_id)
                return {
                    "ran": True,
                    "job_id": job_id,
                    "success_reported": False,
                    "drained_stopped": drained,
                }

            except (asyncio.TimeoutError, Exception) as exc:
                # Round 8 P1-04 & BE-P0-09: Cancel & join provider task; if already CANCELLING finalize CANCELLED!
                await self._cancel_and_join_task(self._active_job_task)
                cur_err_job = await self.repos.batch_jobs.get(
                    job_id, provider_scope=self.provider_scope
                )
                if cur_err_job is not None and cur_err_job["status"] == "CANCELLING":
                    await self.repos.batch_jobs.update(
                        job_id,
                        {
                            "status": "CANCELLED",
                            "finished_at": now_ms(),
                            "attempt_id": None,
                            "worker_id": None,
                            "error": cur_err_job.get("error") or "Job cancelled while running",
                        },
                        expected_status=("RUNNING", "CANCELLING"),
                        expected_attempt_id=attempt_id,
                        provider_scope=self.provider_scope,
                    )
                else:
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
                        expected_status=("RUNNING", "CANCELLING"),
                        expected_attempt_id=attempt_id,
                        provider_scope=self.provider_scope,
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
                with contextlib.suppress(Exception):
                    final_check = await self.repos.batch_jobs.get(
                        job_id, provider_scope=self.provider_scope
                    )
                    if (
                        final_check is not None
                        and final_check["status"] == "CANCELLING"
                        and final_check.get("attempt_id") == attempt_id
                    ):
                        await self.repos.batch_jobs.update(
                            job_id,
                            {
                                "status": "CANCELLED",
                                "finished_at": now_ms(),
                                "attempt_id": None,
                                "worker_id": None,
                                "error": final_check.get("error") or "Job cancelled while running",
                            },
                            expected_status="CANCELLING",
                            expected_attempt_id=attempt_id,
                            provider_scope=self.provider_scope,
                        )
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
            async with self.sessions._session_lock_registry.lock(target_sid):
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
        for dt in list(self._drain_tasks):
            if not dt.done():
                dt.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await dt
        self._drain_tasks.clear()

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
