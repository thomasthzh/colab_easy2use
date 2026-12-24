from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from ..services.juicer import compute_cu_juicer, compute_lora_math, estimate_vram
from .schemas import CuJuicerRequest, LoraMathRequest, VramEstimateRequest

router = APIRouter(prefix="/api/v1/learning", tags=["learning"])


@router.post("/vram-estimate")
async def learning_vram_estimate(payload: VramEstimateRequest) -> dict[str, Any]:
    return estimate_vram(
        params_b=payload.params_b,
        quant=payload.quant,
        lora_rank=payload.lora_rank,
        seq_len=payload.seq_len,
        batch_size=payload.batch_size,
        mode=payload.mode,
    )


@router.post("/lora-math")
async def learning_lora_math(payload: LoraMathRequest) -> dict[str, Any]:
    return compute_lora_math(
        hidden_size=payload.hidden_size,
        num_layers=payload.num_layers,
        rank=payload.rank,
        alpha=payload.alpha,  # type: ignore[arg-type]
        target_modules=payload.target_modules,
    )


@router.post("/cu-juicer")
async def learning_cu_juicer(payload: CuJuicerRequest) -> dict[str, Any]:
    return compute_cu_juicer(balance=payload.balance, mode=payload.mode)
