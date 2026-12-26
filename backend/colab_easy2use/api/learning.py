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
        num_layers=payload.num_layers,
        hidden_size=payload.hidden_size,
        kv_dim=payload.kv_dim,
        num_kv_heads=payload.num_kv_heads,
        head_dim=payload.head_dim,
        kv_bytes_per_elem=payload.kv_bytes_per_elem,
        paged_kv_factor=payload.paged_kv_factor,
        use_cache=payload.use_cache,
    )


@router.post("/lora-math")
async def learning_lora_math(payload: LoraMathRequest) -> dict[str, Any]:
    return compute_lora_math(
        hidden_size=payload.hidden_size,
        num_layers=payload.num_layers,
        rank=payload.rank,
        alpha=payload.alpha,
        target_modules=payload.target_modules,
        rs_lora=payload.rs_lora,
        kv_dim=payload.kv_dim,
        intermediate_size=payload.intermediate_size,
        ffn_dim=payload.ffn_dim,
        module_names=payload.module_names,
        target_module_names=payload.target_module_names,
        total_model_params=payload.total_model_params,
        layer_specs=[ls.model_dump() for ls in payload.layer_specs] if payload.layer_specs else None,
    )


@router.post("/cu-juicer")
async def learning_cu_juicer(payload: CuJuicerRequest) -> dict[str, Any]:
    return compute_cu_juicer(balance=payload.balance, mode=payload.mode)
