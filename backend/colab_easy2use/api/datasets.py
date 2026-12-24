from __future__ import annotations

import re
from typing import Any

from fastapi import APIRouter, Request, status
from fastapi.responses import Response

from ..auth.base import Principal
from ..auth.middleware import make_error_response
from ..db.repositories import DatasetConflictError
from .schemas import DatasetCreateRequest, DatasetUpdateRequest, DatasetValidateRequest

router = APIRouter(prefix="/api/v1/datasets", tags=["datasets"])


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


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", (name or "dataset").strip()).strip("._")
    if not cleaned:
        cleaned = "dataset"
    if not cleaned.endswith(".jsonl"):
        cleaned += ".jsonl"
    return cleaned


@router.get("")
async def list_datasets(request: Request) -> dict[str, Any]:
    state = request.app.state.app_state
    principal = _principal(request)
    owner_filter = None if _is_admin(principal) else principal.id  # type: ignore[union-attr]
    items = await state.datasets.list_datasets(owner=owner_filter)
    if owner_filter is not None:
        items = [item for item in items if item.get("owner") == owner_filter]
    return {"items": items}


@router.post("/validate")
async def validate_dataset(payload: DatasetValidateRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.app_state
    return state.datasets.validate(payload.format, payload.content_text)


@router.post("/starter", status_code=status.HTTP_201_CREATED)
async def create_starter_dataset(request: Request) -> dict[str, Any]:
    state = request.app.state.app_state
    principal = _principal(request)
    owner = principal.id if principal is not None else "local"
    item = await state.datasets.create_starter_dataset(owner=owner)
    return {"item": item}


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_dataset(payload: DatasetCreateRequest, request: Request) -> Any:
    state = request.app.state.app_state
    request_id = getattr(request.state, "request_id", "") or ""
    principal = _principal(request)
    owner = principal.id if principal is not None else "local"
    try:
        item = await state.datasets.create_dataset(
            name=payload.name,
            fmt=payload.format,
            content_text=payload.content_text,
            owner=owner,
        )
    except ValueError as exc:
        return make_error_response(
            status_code=400,
            code="invalid_dataset",
            message=str(exc),
            request_id=request_id,
        )
    return {"item": item}


@router.put("/{dataset_id}")
async def update_dataset(
    dataset_id: str,
    payload: DatasetUpdateRequest,
    request: Request,
) -> Any:
    state = request.app.state.app_state
    request_id = getattr(request.state, "request_id", "") or ""
    existing = await state.datasets.get_dataset(dataset_id)
    if existing is None:
        return make_error_response(
            status_code=404,
            code="dataset_not_found",
            message=f"Dataset '{dataset_id}' not found",
            request_id=request_id,
        )
    if not _can_access(_principal(request), existing.get("owner")):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to modify this dataset",
            request_id=request_id,
        )
    try:
        updated = await state.datasets.update_dataset(
            dataset_id,
            name=payload.name,
            fmt=payload.format,
            content_text=payload.content_text,
            expected_updated_at=payload.expected_updated_at,
            expected_sha256=payload.expected_sha256,
        )
    except DatasetConflictError as exc:
        return make_error_response(
            status_code=409,
            code="dataset_conflict",
            message="Dataset was modified concurrently; refresh before saving",
            request_id=request_id,
            details={"current": exc.current},
        )
    except ValueError as exc:
        return make_error_response(
            status_code=400,
            code="invalid_dataset",
            message=str(exc),
            request_id=request_id,
        )
    if updated is None:
        return make_error_response(
            status_code=404,
            code="dataset_not_found",
            message=f"Dataset '{dataset_id}' not found",
            request_id=request_id,
        )
    return {"item": updated}


@router.get("/{dataset_id}/export")
async def export_dataset(dataset_id: str, request: Request) -> Response:
    state = request.app.state.app_state
    request_id = getattr(request.state, "request_id", "") or ""
    item = await state.datasets.get_dataset(dataset_id)
    if item is None:
        return make_error_response(
            status_code=404,
            code="dataset_not_found",
            message=f"Dataset '{dataset_id}' not found",
            request_id=request_id,
        )
    if not _can_access(_principal(request), item.get("owner")):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to export this dataset",
            request_id=request_id,
        )
    filename = _safe_filename(str(item.get("name") or dataset_id))
    return Response(
        content=str(item.get("content_text") or ""),
        media_type="application/x-ndjson; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_dataset(dataset_id: str, request: Request) -> Response:
    state = request.app.state.app_state
    request_id = getattr(request.state, "request_id", "") or ""
    existing = await state.datasets.get_dataset(dataset_id)
    if existing is None:
        return make_error_response(
            status_code=404,
            code="dataset_not_found",
            message=f"Dataset '{dataset_id}' not found",
            request_id=request_id,
        )
    if not _can_access(_principal(request), existing.get("owner")):
        return make_error_response(
            status_code=403,
            code="forbidden",
            message="You do not have permission to delete this dataset",
            request_id=request_id,
        )
    await state.datasets.delete_dataset(dataset_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
