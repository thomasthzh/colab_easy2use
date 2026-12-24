from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request, status
from fastapi.responses import Response

from ..auth.base import Principal
from ..auth.middleware import make_error_response
from .schemas import JobControlRequest, JobCreateRequest, JobPatchRequest

router = APIRouter(prefix="/api/v1/jobs", tags=["jobs"])


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "") or ""


def _principal(request: Request) -> Principal | None:
    p = getattr(request.state, "principal", None)
    return p if isinstance(p, Principal) else None


def _is_admin(principal: Principal | None) -> bool:
    return principal is None or principal.is_admin()


def _can_access(principal: Principal | None, owner: str | None) -> bool:
    if _is_admin(principal):
        return True
    assert principal is not None
    return (owner or "") == principal.id


def _owner(request: Request) -> str:
    principal = _principal(request)
    return principal.id if principal is not None else "local"


@router.get("")
async def list_jobs(request: Request) -> dict[str, Any]:
    state = request.app.state.app_state
    principal = _principal(request)
    owner_filter = None if _is_admin(principal) else principal.id  # type: ignore[union-attr]
    data = await state.scheduler.list_jobs(owner=owner_filter)
    if owner_filter is not None:
        filtered = [j for j in data.get("items", []) if j.get("owner") == owner_filter]
        return {
            **data,
            "items": filtered,
        }
    return data


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_job(payload: JobCreateRequest, request: Request) -> Any:
    state = request.app.state.app_state
    principal = _principal(request)

    if payload.dataset_id is not None and not _is_admin(principal):
        ds = await state.datasets.get_dataset(payload.dataset_id)
        if ds is not None and not _can_access(principal, ds.get("owner")):
            return make_error_response(
                status_code=403,
                code="forbidden",
                message="You do not have permission to attach this dataset",
                request_id=_request_id(request),
            )

    idempotency_key = (
        request.headers.get("idempotency-key")
        or request.headers.get("Idempotency-Key")
        or None
    )
    if idempotency_key is not None:
        idempotency_key = idempotency_key.strip() or None

    item = await state.scheduler.create_job(
        name=payload.name,
        job_type=payload.job_type,
        accelerator_pref=payload.accelerator_pref,
        dataset_id=payload.dataset_id,
        priority=payload.priority,
        max_retries=payload.max_retries,
        estimated_cu=payload.estimated_cu,
        payload=payload.payload,
        owner=_owner(request),
        request_key=idempotency_key,
    )
    return {"item": item}


@router.post("/control")
async def control_jobs(payload: JobControlRequest, request: Request) -> Any:
    state = request.app.state.app_state
    if not _is_admin(_principal(request)):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="Administrator role required for global queue controls",
            request_id=_request_id(request),
        )
    summary = await state.scheduler.control(
        action=payload.action,
        auto_stop_on_drain=payload.auto_stop_on_drain,
    )
    return {"ok": True, **summary}


@router.patch("/{job_id}")
async def patch_job(job_id: str, payload: JobPatchRequest, request: Request) -> Any:
    state = request.app.state.app_state
    existing = await state.repos.batch_jobs.get(job_id)
    if existing is None:
        return make_error_response(
            status_code=404,
            code="job_not_found",
            message=f"Job '{job_id}' not found",
            request_id=_request_id(request),
        )
    if not _can_access(_principal(request), existing.get("owner")):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to modify this job",
            request_id=_request_id(request),
        )
    updated = await state.scheduler.patch_job(
        job_id,
        priority=payload.priority,
        name=payload.name,
        accelerator_pref=payload.accelerator_pref,
    )
    return {"item": updated}


@router.post("/{job_id}/cancel")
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
    if not _can_access(_principal(request), existing.get("owner")):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to cancel this job",
            request_id=_request_id(request),
        )
    updated = await state.scheduler.cancel_job(job_id)
    return {"ok": True, "item": updated}


@router.post("/{job_id}/retry")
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
    if not _can_access(_principal(request), existing.get("owner")):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to retry this job",
            request_id=_request_id(request),
        )
    updated = await state.scheduler.retry_job(job_id)
    return {"ok": True, "item": updated}


@router.delete("/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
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
    if not _can_access(_principal(request), existing.get("owner")):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to delete this job",
            request_id=_request_id(request),
        )
    await state.scheduler.delete_job(job_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
