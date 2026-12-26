from __future__ import annotations

import inspect
import json
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query, Request, status
from fastapi.responses import FileResponse, Response

from ..auth.base import Principal
from ..auth.middleware import make_error_response
from ..db.repositories import (
    DatasetConflictError,
    PreconditionRequiredError,
    RevisionConflictError,
)
from .schemas import JobControlRequest, JobCreateRequest, JobPatchRequest

router = APIRouter(prefix="/api/v1", tags=["jobs"])


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "") or ""


def _principal(request: Request) -> Principal | None:
    p = getattr(request.state, "principal", None)
    return p if isinstance(p, Principal) else None


def _is_admin(principal: Principal | None, state: Any | None = None) -> bool:
    if principal is None:
        return getattr(getattr(state, "config", None), "auth_mode", None) == "none"
    return principal.is_admin()


def _can_access(principal: Principal | None, owner: str | None, state: Any | None = None) -> bool:
    if _is_admin(principal, state):
        return True
    if principal is None:
        return False
    return (owner or "") == principal.id


def _owner(request: Request) -> str:
    principal = _principal(request)
    return principal.id if principal is not None else "local"


def _parse_if_match_revision(request: Request) -> int | None:
    raw = request.headers.get("if-match") or request.headers.get("If-Match")
    if not raw:
        return None
    cleaned = raw.strip()
    if cleaned.startswith("W/"):
        cleaned = cleaned[2:].strip()
    cleaned = cleaned.strip('"').strip("'")
    if cleaned.startswith("rev-"):
        cleaned = cleaned[4:]
    try:
        val = int(cleaned)
        return val if val >= 0 else None
    except ValueError:
        return None


def _safe_artifact_filename(name: str, fallback: str = "artifact.json") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", (name or "").strip()).strip("._")
    return cleaned or fallback


@router.get("/jobs")
async def list_jobs(
    request: Request,
    limit: int = Query(default=200, ge=1, le=500),
) -> Any:
    """Narrow batch-job projection (strips full `log_text` so response stays <= 128 KiB)."""
    state = request.app.state.app_state
    principal = _principal(request)
    if principal is None and not _is_admin(principal, state):
        return make_error_response(
            status_code=401,
            code="unauthenticated",
            message="Authentication required",
            request_id=_request_id(request),
        )
    owner_filter = None if _is_admin(principal, state) else principal.id  # type: ignore[union-attr]

    list_narrow_fn = getattr(state.repos.batch_jobs, "list_narrow", None)
    if callable(list_narrow_fn):
        items = await list_narrow_fn(
            limit=limit,
            provider_scope=state.config.provider_scope,
            owner=owner_filter,
        )
        summary = await state.scheduler.get_queue_summary(owner=owner_filter)
        settings_map = await state.repos.settings.get_all()
        estimated_total_cu = round(
            sum(
                float(j.get("estimated_cu") or 0.0)
                for j in items
                if j.get("status") in {"QUEUED", "WAITING_GPU", "RUNNING", "PAUSED"}
            ),
            4,
        )
        return {
            "items": items,
            "paused": bool(summary.get("paused", False)),
            "auto_stop_on_drain": bool(summary.get("auto_stop_on_drain", True)),
            "estimated_total_cu": estimated_total_cu,
            "revision": int(settings_map.get("revision") or 1),
        }

    data = await state.scheduler.list_jobs(owner=owner_filter)
    if owner_filter is not None:
        filtered = [j for j in data.get("items", []) if j.get("owner") == owner_filter]
        return {**data, "items": filtered}
    return data


@router.get("/jobs/{job_id}/logs")
async def get_job_logs(
    job_id: str,
    request: Request,
    after: int = Query(default=0, ge=0),
) -> Any:
    """Return redacted 256 KiB incremental log tail for a single batch job."""
    state = request.app.state.app_state
    principal = _principal(request)
    req_id = _request_id(request)

    tail = await state.repos.batch_jobs.get_log_tail(
        job_id,
        after=after,
        provider_scope=state.config.provider_scope,
    )
    if tail is None:
        return make_error_response(
            status_code=404,
            code="job_not_found",
            message=f"Job '{job_id}' not found",
            request_id=req_id,
        )
    if not _can_access(principal, tail.get("owner"), state):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to inspect logs for this job",
            request_id=req_id,
        )
    chunk = str(tail.get("chunk") or "")
    return {
        "job_id": tail["job_id"],
        "status": tail.get("status"),
        "progress_seq": int(tail.get("progress_seq") or 0),
        "cursor": int(tail.get("cursor") or 0),
        "content": chunk,
        "chunk": chunk,
        "log_text": chunk,
        "truncated": bool(after == 0 and len(chunk.encode("utf-8", errors="replace")) >= 262_000),
    }


@router.post("/jobs", status_code=status.HTTP_201_CREATED)
async def create_job(payload: JobCreateRequest, request: Request) -> Any:
    state = request.app.state.app_state
    principal = _principal(request)
    req_id = _request_id(request)

    if payload.dataset_id is not None and not _is_admin(principal, state):
        ds = await state.datasets.get_dataset(payload.dataset_id)
        if ds is not None and not _can_access(principal, ds.get("owner"), state):
            return make_error_response(
                status_code=403,
                code="forbidden",
                message="You do not have permission to attach this dataset",
                request_id=req_id,
            )

    idempotency_key = (
        request.headers.get("idempotency-key")
        or request.headers.get("Idempotency-Key")
        or None
    )
    if idempotency_key is not None:
        idempotency_key = idempotency_key.strip() or None

    merged_payload = dict(payload.payload or {})
    expected_sha = payload.expected_dataset_sha256
    if payload.experiment_spec is not None:
        spec = payload.experiment_spec
        merged_payload.setdefault("model", spec.model_id)
        merged_payload.setdefault("model_id", spec.model_id)
        merged_payload.setdefault("lora_rank", spec.lora_rank)
        merged_payload.setdefault("lora_alpha", spec.lora_alpha)
        merged_payload.setdefault("lora_dropout", spec.lora_dropout)
        merged_payload.setdefault("rs_lora", spec.rs_lora)
        merged_payload.setdefault("target_modules", list(spec.target_modules))
        merged_payload.setdefault("quant", spec.quant)
        merged_payload.setdefault("seq_len", spec.seq_len)
        merged_payload.setdefault("batch_size", spec.batch_size)
        merged_payload.setdefault("gradient_accumulation_steps", spec.gradient_accumulation_steps)
        merged_payload.setdefault("learning_rate", spec.learning_rate)
        merged_payload.setdefault("epochs", spec.num_epochs)
        merged_payload.setdefault("num_epochs", spec.num_epochs)
        if spec.diffusion_steps is not None:
            merged_payload.setdefault("diffusion_steps", spec.diffusion_steps)
        if spec.diffusion_cfg is not None:
            merged_payload.setdefault("diffusion_cfg", spec.diffusion_cfg)
        if expected_sha is None and spec.dataset_sha256:
            expected_sha = spec.dataset_sha256

    create_kwargs: dict[str, Any] = {
        "name": payload.name,
        "job_type": payload.job_type,
        "accelerator_pref": payload.accelerator_pref,
        "dataset_id": payload.dataset_id,
        "priority": payload.priority,
        "max_retries": payload.max_retries,
        "estimated_cu": payload.estimated_cu,
        "payload": merged_payload,
        "owner": _owner(request),
        "request_key": idempotency_key,
    }
    sig = inspect.signature(state.scheduler.create_job)
    if expected_sha is not None and "expected_dataset_sha256" in sig.parameters:
        create_kwargs["expected_dataset_sha256"] = expected_sha

    try:
        item = await state.scheduler.create_job(**create_kwargs)
    except DatasetConflictError as exc:
        return make_error_response(
            status_code=409,
            code="dataset_conflict",
            message=str(exc),
            request_id=req_id,
            details={"current": exc.current},
        )
    return {"item": item}


@router.post("/jobs/control")
async def control_jobs(payload: JobControlRequest, request: Request) -> Any:
    state = request.app.state.app_state
    req_id = _request_id(request)
    if not _is_admin(_principal(request), state):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="Administrator role required for global queue controls",
            request_id=req_id,
        )

    expected_rev = payload.resolved_expected_revision()
    if expected_rev is None:
        expected_rev = _parse_if_match_revision(request)

    eff_action = "toggle_auto_stop" if payload.action == "set_auto_stop" else payload.action
    require_rev = payload.action == "set_auto_stop"
    try:
        summary = await state.scheduler.control(
            action=eff_action,
            auto_stop_on_drain=payload.auto_stop_on_drain,
            expected_revision=expected_rev,
            require_revision=require_rev,
        )
    except PreconditionRequiredError:
        return make_error_response(
            status_code=428,
            code="precondition_required",
            message="set_auto_stop requires expected_revision (body or If-Match header)",
            request_id=req_id,
            details={"resource": "queue_control"},
        )
    except RevisionConflictError as exc:
        current = exc.current if isinstance(exc.current, dict) else {}
        return make_error_response(
            status_code=409,
            code="revision_conflict",
            message=f"Queue settings revision mismatch (expected {exc.expected}, actual {exc.actual})",
            request_id=req_id,
            details={
                "expected": exc.expected,
                "actual": exc.actual,
                "current": {
                    "revision": exc.actual,
                    "auto_stop_on_drain": current.get("auto_stop_on_drain"),
                },
            },
        )
    return {"ok": True, **summary}


@router.patch("/jobs/{job_id}")
async def patch_job(job_id: str, payload: JobPatchRequest, request: Request) -> Any:
    state = request.app.state.app_state
    req_id = _request_id(request)
    existing = await state.repos.batch_jobs.get(job_id)
    if existing is None:
        return make_error_response(
            status_code=404,
            code="job_not_found",
            message=f"Job '{job_id}' not found",
            request_id=req_id,
        )
    if not _can_access(_principal(request), existing.get("owner"), state):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to modify this job",
            request_id=req_id,
        )

    expected_rev = payload.resolved_expected_revision()
    if expected_rev is None:
        expected_rev = _parse_if_match_revision(request)
    if expected_rev is None:
        return make_error_response(
            status_code=428,
            code="precondition_required",
            message="Job modification requires expected_revision (body or If-Match header)",
            request_id=req_id,
            details={"resource": "job", "job_id": job_id},
        )
    actual_seq = int(existing.get("progress_seq") or 0)
    if expected_rev != actual_seq:
        return make_error_response(
            status_code=409,
            code="revision_conflict",
            message=f"Job '{job_id}' revision mismatch (expected {expected_rev}, actual {actual_seq})",
            request_id=req_id,
            details={
                "expected": expected_rev,
                "actual": actual_seq,
                "current": {
                    "id": existing.get("id"),
                    "status": existing.get("status"),
                    "priority": existing.get("priority"),
                    "progress_seq": actual_seq,
                },
            },
        )

    try:
        updated = await state.scheduler.patch_job(
            job_id,
            priority=payload.priority,
            name=payload.name,
            accelerator_pref=payload.accelerator_pref,
            expected_progress_seq=expected_rev,
        )
    except (PreconditionRequiredError, RevisionConflictError) as exc:
        code = "precondition_required" if isinstance(exc, PreconditionRequiredError) else "revision_conflict"
        st = 428 if isinstance(exc, PreconditionRequiredError) else 409
        return make_error_response(
            status_code=st,
            code=code,
            message=str(exc),
            request_id=req_id,
        )
    return {"item": updated}


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, request: Request) -> Any:
    state = request.app.state.app_state
    existing = await state.repos.batch_jobs.get(job_id)
    if existing is None:
        return make_error_response(
            status_code=404,
            code="job_not_found",
            message=f"Job '{job_id}' not found",
            request_id=_request_id(request),
        )
    if not _can_access(_principal(request), existing.get("owner"), state):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to cancel this job",
            request_id=_request_id(request),
        )
    expected_rev = _parse_if_match_revision(request)
    if expected_rev is not None:
        actual_seq = int(existing.get("progress_seq") or 0)
        if expected_rev != actual_seq:
            return make_error_response(
                status_code=409,
                code="revision_conflict",
                message=f"Job '{job_id}' revision mismatch (expected {expected_rev}, actual {actual_seq})",
                request_id=_request_id(request),
                details={"expected": expected_rev, "actual": actual_seq},
            )
    updated = await state.scheduler.cancel_job(job_id)
    return {"ok": True, "item": updated}


@router.post("/jobs/{job_id}/retry")
async def retry_job(job_id: str, request: Request) -> Any:
    state = request.app.state.app_state
    existing = await state.repos.batch_jobs.get(job_id)
    if existing is None:
        return make_error_response(
            status_code=404,
            code="job_not_found",
            message=f"Job '{job_id}' not found",
            request_id=_request_id(request),
        )
    if not _can_access(_principal(request), existing.get("owner"), state):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to retry this job",
            request_id=_request_id(request),
        )
    expected_rev = _parse_if_match_revision(request)
    if expected_rev is not None:
        actual_seq = int(existing.get("progress_seq") or 0)
        if expected_rev != actual_seq:
            return make_error_response(
                status_code=409,
                code="revision_conflict",
                message=f"Job '{job_id}' revision mismatch (expected {expected_rev}, actual {actual_seq})",
                request_id=_request_id(request),
                details={"expected": expected_rev, "actual": actual_seq},
            )
    updated = await state.scheduler.retry_job(job_id)
    return {"ok": True, "item": updated}


@router.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_job(job_id: str, request: Request) -> Response:
    state = request.app.state.app_state
    existing = await state.repos.batch_jobs.get(job_id)
    if existing is None:
        return make_error_response(
            status_code=404,
            code="job_not_found",
            message=f"Job '{job_id}' not found",
            request_id=_request_id(request),
        )
    if not _can_access(_principal(request), existing.get("owner"), state):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to delete this job",
            request_id=_request_id(request),
        )
    await state.scheduler.delete_job(job_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/artifacts/{artifact_id}/download")
async def download_artifact(artifact_id: str, request: Request) -> Response:
    """Offline artifact download (0 CU — works even after GPU session is stopped)."""
    state = request.app.state.app_state
    principal = _principal(request)
    req_id = _request_id(request)

    if not artifact_id or "/" in artifact_id or "\\" in artifact_id or ".." in artifact_id:
        return make_error_response(
            status_code=400,
            code="invalid_artifact_id",
            message="Invalid artifact identifier",
            request_id=req_id,
        )

    job = await state.repos.batch_jobs.get(artifact_id)
    if job is None:
        return make_error_response(
            status_code=404,
            code="artifact_not_found",
            message=f"Artifact '{artifact_id}' not found",
            request_id=req_id,
        )
    if not _can_access(principal, job.get("owner"), state):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to download this artifact",
            request_id=req_id,
        )
    if not job.get("artifact_checksum") and job.get("status") != "SUCCEEDED":
        return make_error_response(
            status_code=404,
            code="artifact_not_ready",
            message=f"Job '{artifact_id}' has no verified artifact available for download",
            request_id=req_id,
        )

    # Check local archived artifact directory under data_dir/artifacts/ (0 CU, offline)
    artifacts_root = (Path(state.config.data_dir) / "artifacts").resolve()
    if artifacts_root.is_dir():
        for ext in (".tar.gz", ".zip", ".safetensors", ".json", ".bin"):
            cand = (artifacts_root / f"{artifact_id}{ext}").resolve()
            if cand.is_relative_to(artifacts_root) and cand.is_file():
                fname = _safe_artifact_filename(f"{job.get('name', artifact_id)}{ext}", f"{artifact_id}{ext}")
                return FileResponse(
                    cand,
                    filename=fname,
                    headers={"X-Content-Type-Options": "nosniff"},
                )

    # Fallback verified artifact receipt manifest for offline mock/metadata download
    manifest = {
        "job_id": job["id"],
        "name": job.get("name"),
        "job_type": job.get("job_type"),
        "status": job.get("status"),
        "artifact_checksum": job.get("artifact_checksum"),
        "dataset_snapshot_sha256": job.get("dataset_snapshot_sha256"),
        "accelerator_pref": job.get("accelerator_pref"),
        "payload": job.get("payload") or {},
        "finished_at": job.get("finished_at"),
    }
    fname = _safe_artifact_filename(f"{job.get('name', artifact_id)}_artifact.json")
    return Response(
        content=json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        media_type="application/json; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{fname}"',
            "X-Content-Type-Options": "nosniff",
        },
    )
