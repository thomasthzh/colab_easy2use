"""0-CU Compute Unit Juicer, VRAM Fit Estimator, and LoRA Parameter Math."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from ..config import GPU_BY_ID, GPU_CATALOG

QUANT_BYTES_PER_PARAM: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.05,
    "int8": 1.05,
    "nf4": 0.58,
    "fp4": 0.58,
    "int4": 0.58,
    "q4": 0.58,
    "q4_k_m": 0.62,
}

JUICER_MODE_CONFIG: dict[str, dict[str, Any]] = {
    "economy": {
        "recommended_gpu": "T4",
        "cu_per_lora": 9.8,
        "cu_per_video": 7.5,
        "cu_per_image": 0.40,
    },
    "balanced": {
        "recommended_gpu": "L4",
        "cu_per_lora": 13.8,
        "cu_per_video": 10.0,
        "cu_per_image": 0.555,
    },
    "fastest": {
        "recommended_gpu": "H100",
        "cu_per_lora": 22.0,
        "cu_per_video": 16.0,
        "cu_per_image": 0.90,
    },
}


def _round_half_up(value: float, digits: int = 2) -> float:
    """Explicit decimal ROUND_HALF_UP matching TypeScript/JS rounding (e.g. 0.625 -> 0.63)."""
    quant = Decimal("1" if digits <= 0 else "0." + "0" * (digits - 1) + "1")
    return float(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP))


def compute_cu_juicer(balance: float, mode: str = "balanced") -> dict[str, Any]:
    """Translate raw Compute Units into concrete AI outcomes and GPU runtime hours."""
    safe_balance = max(0.0, float(balance))
    normalized_mode = mode.strip().lower() if mode else "balanced"
    if normalized_mode not in JUICER_MODE_CONFIG:
        normalized_mode = "balanced"
    cfg = JUICER_MODE_CONFIG[normalized_mode]

    hours_by_gpu = {
        spec.id: float(
            (Decimal(str(safe_balance)) / Decimal(str(spec.rate_per_hour))).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
        )
        for spec in GPU_CATALOG
    }
    lora_runs = int(math.floor(safe_balance / cfg["cu_per_lora"])) if safe_balance > 0 else 0
    video_clips = int(math.floor(safe_balance / cfg["cu_per_video"])) if safe_balance > 0 else 0
    image_gens = int(math.floor(safe_balance / cfg["cu_per_image"])) if safe_balance > 0 else 0

    return {
        "balance": _round_half_up(safe_balance, 2),
        "mode": normalized_mode,
        "recommended_gpu": cfg["recommended_gpu"],
        "lora_runs": lora_runs,
        "video_clips": video_clips,
        "image_gens": image_gens,
        "hours_by_gpu": hours_by_gpu,
    }


def estimate_vram(
    *,
    params_b: float = 7.0,
    quant: str = "nf4",
    lora_rank: int = 16,
    seq_len: int = 2048,
    batch_size: int = 2,
    mode: str = "lora",
) -> dict[str, Any]:
    """Estimate GPU VRAM breakdown and per-accelerator compatibility (0-CU simulation).

    Enforces precision capability checks (e.g. BF16 requires Ampere/Ada/Hopper; T4 lacks native BF16)
    and returns `recommended_gpu = None` when no catalog GPU can fit the workload.
    """
    safe_params_b = max(0.1, float(params_b))
    safe_rank = max(0, int(lora_rank))
    safe_seq_len = max(128, int(seq_len))
    safe_batch = max(1, int(batch_size))
    q_key = (quant or "nf4").strip().lower()
    bytes_per_param = QUANT_BYTES_PER_PARAM.get(q_key, 0.58)
    m_key = (mode or "lora").strip().lower()
    if m_key not in {"lora", "inference", "full"}:
        m_key = "lora"

    weights_gb = safe_params_b * bytes_per_param

    scale_sqrt = math.sqrt(safe_params_b / 7.0)
    kv_cache_gb = 0.55 * scale_sqrt * (safe_seq_len / 2048.0) * (safe_batch / 2.0)

    if m_key == "inference":
        gradients_gb = 0.0
        optimizer_gb = 0.0
        activations_gb = 0.90 + 0.45 * scale_sqrt * (safe_seq_len / 2048.0) * (safe_batch / 2.0)
    elif m_key == "lora":
        eff_rank = max(1, safe_rank)
        trainable_b = safe_params_b * 0.002 * (eff_rank / 16.0)
        gradients_gb = max(0.05, trainable_b * 4.0 + 0.12 * scale_sqrt)
        optimizer_gb = max(0.10, trainable_b * 12.0 + 0.35 * scale_sqrt)
        quant_act_factor = 1.35 if bytes_per_param >= 2.0 else 1.0
        activations_gb = (
            1.20
            + 1.15
            * quant_act_factor
            * scale_sqrt
            * (safe_seq_len / 2048.0)
            * (safe_batch / 2.0)
        )
    else:
        gradients_gb = safe_params_b * 2.0
        optimizer_gb = safe_params_b * 8.0
        activations_gb = (
            1.60 + 2.40 * scale_sqrt * (safe_seq_len / 2048.0) * (safe_batch / 2.0)
        )

    weights_gb = _round_half_up(weights_gb, 2)
    kv_cache_gb = _round_half_up(kv_cache_gb, 2)
    gradients_gb = _round_half_up(gradients_gb, 2)
    optimizer_gb = _round_half_up(optimizer_gb, 2)
    activations_gb = _round_half_up(activations_gb, 2)
    total_gb = _round_half_up(
        weights_gb + kv_cache_gb + gradients_gb + optimizer_gb + activations_gb, 2
    )

    requires_bf16 = q_key == "bf16"
    gpu_compat: list[dict[str, Any]] = []
    first_fits: str | None = None
    first_tight: str | None = None

    for spec in sorted(GPU_CATALOG, key=lambda s: s.rate_per_hour):
        headroom = _round_half_up(spec.vram_gb - total_gb, 2)
        comfort_margin = max(2.0, spec.vram_gb * 0.15)
        if requires_bf16 and not spec.supports_bf16:
            status = "insufficient"
            capability_note = "Hardware lacks native BF16 support"
        elif headroom >= comfort_margin:
            status = "fits"
            capability_note = None
            if first_fits is None:
                first_fits = spec.id
        elif headroom >= 0.0:
            status = "tight"
            capability_note = None
            if first_tight is None:
                first_tight = spec.id
        else:
            status = "insufficient"
            capability_note = None

        entry: dict[str, Any] = {
            "id": spec.id,
            "name": spec.name,
            "vram_gb": spec.vram_gb,
            "rate_per_hour": spec.rate_per_hour,
            "status": status,
            "headroom_gb": headroom,
        }
        if capability_note:
            entry["note"] = capability_note
        gpu_compat.append(entry)

    order_index = {spec.id: idx for idx, spec in enumerate(GPU_CATALOG)}
    gpu_compat.sort(key=lambda item: order_index.get(item["id"], 999))

    recommended_gpu = first_fits or first_tight

    return {
        "params_b": safe_params_b,
        "quant": q_key,
        "lora_rank": safe_rank,
        "seq_len": safe_seq_len,
        "batch_size": safe_batch,
        "mode": m_key,
        "weights_gb": weights_gb,
        "kv_cache_gb": kv_cache_gb,
        "gradients_gb": gradients_gb,
        "optimizer_gb": optimizer_gb,
        "activations_gb": activations_gb,
        "total_gb": total_gb,
        "gpu_compat": gpu_compat,
        "recommended_gpu": recommended_gpu,
    }


def compute_lora_math(
    *,
    hidden_size: int = 3584,
    num_layers: int = 28,
    rank: int = 16,
    alpha: float = 32.0,
    target_modules: int = 4,
) -> dict[str, Any]:
    """Compute exact LoRA target-projection parameter counts, reduction ratio, and adapter MiB size."""
    h = max(64, int(hidden_size))
    layers = max(1, int(num_layers))
    r = max(1, int(rank))
    a = max(0.01, float(alpha))
    modules = max(1, int(target_modules))

    base_params = layers * modules * h * h
    trainable_params = layers * modules * (2 * h * r)
    reduction_pct = _round_half_up(max(0.0, (1.0 - (trainable_params / base_params)) * 100.0), 4)
    adapter_mb = _round_half_up((trainable_params * 2) / (1024 * 1024), 2)
    scaling_factor = _round_half_up(a / r, 4)

    return {
        "hidden_size": h,
        "num_layers": layers,
        "rank": r,
        "alpha": a,
        "target_modules": modules,
        "base_params": base_params,
        "trainable_params": trainable_params,
        "reduction_pct": reduction_pct,
        "adapter_mb": adapter_mb,
        "scaling_factor": scaling_factor,
    }


def check_vram_fit(
    min_vram_gb: int,
    recommended_vram_gb: int,
    gpu_id: str | None,
) -> tuple[str, str, str]:
    """Evaluate tool recipe VRAM fit against a selected or active GPU."""
    if min_vram_gb <= 0:
        return (
            "fits",
            "本地 0-CU 运行，无需云端 GPU 显存",
            "Runs locally at 0 CU — no cloud GPU VRAM required",
        )
    if not gpu_id or gpu_id.upper() not in GPU_BY_ID:
        return (
            "unknown",
            f"请先选择 GPU（最低需要 {min_vram_gb} GB，推荐 {recommended_vram_gb} GB）",
            f"Select a GPU first (min {min_vram_gb} GB, recommended {recommended_vram_gb} GB)",
        )

    spec = GPU_BY_ID[gpu_id.upper()]
    if spec.vram_gb >= recommended_vram_gb:
        return (
            "fits",
            f"{spec.id} ({spec.vram_gb} GB) 显存充裕，推荐配置 {recommended_vram_gb} GB",
            f"{spec.id} ({spec.vram_gb} GB) fits comfortably (recommended {recommended_vram_gb} GB)",
        )
    if spec.vram_gb >= min_vram_gb:
        return (
            "tight",
            f"{spec.id} ({spec.vram_gb} GB) 可运行但较紧凑（建议 4-bit 量化或 {recommended_vram_gb} GB+）",
            f"{spec.id} ({spec.vram_gb} GB) is tight — enable 4-bit quant or upgrade to {recommended_vram_gb} GB+",
        )
    return (
        "insufficient",
        f"{spec.id} ({spec.vram_gb} GB) 显存不足，最低要求 {min_vram_gb} GB",
        f"{spec.id} ({spec.vram_gb} GB) has insufficient VRAM (requires at least {min_vram_gb} GB)",
    )
