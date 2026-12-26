"""0-CU Compute Unit Juicer, GiB-Calibrated VRAM/GQA Fit Estimator, and Heterogeneous LoRA Math."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
from typing import Any, Sequence

from ..config import GPU_BY_ID, GPU_CATALOG

GIB_BYTES: int = 1024**3
MIB_BYTES: int = 1024**2

# Calibrated bytes/param matching golden_math_v2.json & Blueprint Section 5.2
QUANT_BYTES_PER_PARAM: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.04,
    "int8": 1.04,
    "nf4": 0.54,
    "fp4": 0.54,
    "int4": 0.54,
    "q4": 0.54,
    "q4_k_m": 0.62,
}

QUANT_EVIDENCE: dict[str, str] = {
    "fp32": "exact",
    "fp16": "exact",
    "bf16": "exact",
    "fp8": "heuristic",
    "int8": "heuristic",
    "nf4": "heuristic",
    "fp4": "heuristic",
    "int4": "heuristic",
    "q4": "heuristic",
    "q4_k_m": "heuristic",
}

USABLE_VRAM_GIB: dict[str, float] = {
    "T4": 15.0,
    "L4": 22.5,
    "A100": 39.0,
    "H100": 79.0,
    "G4": 94.5,
}

GPU_FP8_SUPPORT: frozenset[str] = frozenset({"L4", "G4", "H100"})

DIFFUSION_BASE_SEC: dict[str, float] = {
    "T4": 32.0,
    "L4": 16.0,
    "A100": 5.5,
    "G4": 4.0,
    "H100": 2.8,
}

NF4_CODEBOOK: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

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

DEFAULT_MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "Qwen/Qwen2.5-3B-Instruct": {
        "params_b": 3.085938688,
        "total_model_params": 3_085_938_688,
        "num_layers": 36,
        "hidden_size": 2048,
        "kv_dim": 256,
        "num_kv_heads": 2,
        "head_dim": 128,
        "intermediate_size": 11008,
    },
    "Qwen/Qwen2.5-7B-Instruct": {
        "params_b": 7.615616512,
        "total_model_params": 7_615_616_512,
        "num_layers": 28,
        "hidden_size": 3584,
        "kv_dim": 512,
        "num_kv_heads": 4,
        "head_dim": 128,
        "intermediate_size": 18944,
    },
    "meta-llama/Llama-3-8B-Instruct": {
        "params_b": 8.030261248,
        "total_model_params": 8_030_261_248,
        "num_layers": 32,
        "hidden_size": 4096,
        "kv_dim": 1024,
        "num_kv_heads": 8,
        "head_dim": 128,
        "intermediate_size": 14336,
    },
    "meta-llama/Meta-Llama-3-8B-Instruct": {
        "params_b": 8.030261248,
        "total_model_params": 8_030_261_248,
        "num_layers": 32,
        "hidden_size": 4096,
        "kv_dim": 1024,
        "num_kv_heads": 8,
        "head_dim": 128,
        "intermediate_size": 14336,
    },
    "Qwen/Qwen2.5-14B-Instruct": {
        "params_b": 14.770033664,
        "total_model_params": 14_770_033_664,
        "num_layers": 48,
        "hidden_size": 5120,
        "kv_dim": 1024,
        "num_kv_heads": 8,
        "head_dim": 128,
        "intermediate_size": 13824,
    },
    "Qwen/Qwen2.5-32B-Instruct": {
        "params_b": 32.763876352,
        "total_model_params": 32_763_876_352,
        "num_layers": 64,
        "hidden_size": 5120,
        "kv_dim": 1024,
        "num_kv_heads": 8,
        "head_dim": 128,
        "intermediate_size": 27648,
    },
    "meta-llama/Llama-3.3-70B-Instruct": {
        "params_b": 70.553706496,
        "total_model_params": 70_553_706_496,
        "num_layers": 80,
        "hidden_size": 8192,
        "kv_dim": 1024,
        "num_kv_heads": 8,
        "head_dim": 128,
        "intermediate_size": 28672,
    },
    "meta-llama/Meta-Llama-3-70B-Instruct": {
        "params_b": 70.553706496,
        "total_model_params": 70_553_706_496,
        "num_layers": 80,
        "hidden_size": 8192,
        "kv_dim": 1024,
        "num_kv_heads": 8,
        "head_dim": 128,
        "intermediate_size": 28672,
    },
}

_ARCH_THRESH: tuple[tuple[float, int, int], ...] = (
    (4.0, 36, 2),
    (7.5, 28, 4),
    (10.0, 32, 8),
    (20.0, 48, 8),
    (40.0, 64, 8),
)


def round_half_up_int(value: float) -> int:
    """Half-up integer rounding matching JS `Math.round(x)` (`math.floor(x + 0.5)`)."""
    return int(math.floor(float(value) + 0.5))


def cosine_alpha_bar(t: float) -> float:
    """Cosine VP schedule alpha_bar(t) clamped cleanly to [0, 1]."""
    tf = float(t)
    if tf <= 0.0:
        return 1.0
    if tf >= 1.0:
        return 0.0
    val = math.cos(((tf + 0.008) / 1.008) * (math.pi / 2.0))
    return max(0.0, min(1.0, val * val))


def compute_vp_snr_db(alpha_bar: float, clamp: float = 40.0) -> dict[str, Any]:
    """VP log-SNR 10*log10(alpha_bar / (1 - alpha_bar)) with +-inf endpoint handling (zero NaN)."""
    ab = float(alpha_bar)
    c = float(clamp)
    if not math.isfinite(ab) or ab >= 1.0:
        return {
            "alpha_bar": 1.0,
            "raw_snr_db": None,
            "clamped_snr_db": c,
            "display": "+∞ dB",
            "is_nan": False,
        }
    if ab <= 0.0:
        return {
            "alpha_bar": 0.0,
            "raw_snr_db": None,
            "clamped_snr_db": -c,
            "display": "-∞ dB",
            "is_nan": False,
        }
    raw = 10.0 * math.log10(ab / (1.0 - ab))
    clamped = max(-c, min(c, raw))
    if abs(raw) >= c:
        disp = f"{'+' if raw > 0 else '-'}{c:.0f} dB"
    else:
        disp = f"{'+' if raw >= 0 else ''}{raw:.1f} dB"
    return {
        "alpha_bar": ab,
        "raw_snr_db": raw,
        "clamped_snr_db": clamped,
        "display": disp,
        "is_nan": False,
    }


def compute_diffusion_vram_gib(
    family: str,
    width: int = 1024,
    height: int = 1024,
    frames: int = 1,
    cfg: float = 7.0,
) -> float:
    """Unified diffusion VRAM estimator matching frontend `diffusionEngine.ts` byte-for-byte."""
    fam = (family or "sdxl").strip().lower()
    w = max(64, int(width))
    h = max(64, int(height))
    f = max(1, int(frames))
    c = float(cfg)
    px = (w * h) / 1_048_576.0
    if fam == "flux":
        v = 23.6 + 2.4 * px * (1.0 if c > 1.0 else 0.85)
    elif fam in {"video", "wan21"}:
        v = 14.0 + 30.8 * (f / 97.0) * ((w * h) / 589_824.0)
    else:
        v = 9.6 + 2.2 * px * (1.0 if c > 1.0 else 0.65)
    return _round_half_up(v, 1)


def compute_diffusion_spec(
    *,
    family: str = "sdxl",
    width: int = 1024,
    height: int = 1024,
    frames: int = 1,
    steps: int = 20,
    cfg: float = 7.0,
    is_distilled: bool = False,
    temporal_ratio: int | None = None,
) -> dict[str, Any]:
    """SSOT diffusion latent geometry, VP log-SNR trajectory, VRAM gate, and CU quoting.

    Matches `frontend/src/sim/diffusionEngine.ts` and `recipes.py` (generic video/LTX default temporal ratio 8 -> lf=13 at 97f
    matching frozen `diff_06`; Wan2.1 temporal ratio 4 -> lf=25 at 97f; Video pixel-area scaling `px = (W * H) / 1_048_576`,
    FLUX CFG<=1 VRAM 25.6 GiB, unrounded VRAM gate).
    """
    raw_fam = (family or "sdxl").strip().lower()
    is_wan = raw_fam == "wan21"
    fam = "video" if raw_fam in {"video", "wan21"} else ("flux" if raw_fam == "flux" else "sdxl")
    dist = bool(is_distilled)
    eff_steps = 1 if dist else max(4, min(60, int(steps)))
    eff_cfg = 1.0 if dist else max(1.0, min(16.0, float(cfg)))
    w = max(64, int(width))
    h = max(64, int(height))
    eff_frames = max(1, int(frames)) if fam == "video" else 1

    ch = 4 if fam == "sdxl" else 16
    lh = max(1, round_half_up_int(h / 8.0))
    lw = max(1, round_half_up_int(w / 8.0))
    t_ratio = int(temporal_ratio) if temporal_ratio is not None else (4 if is_wan else 8)
    lf = 1 if eff_frames <= 1 else max(1, math.ceil((eff_frames - 1) / max(1, t_ratio)) + 1)
    latent_shape = [1, ch, lf, lh, lw] if (fam == "video" and eff_frames > 1) else [1, ch, lh, lw]

    nfe_per_step = 1 if (dist or eff_cfg <= 1.0) else 2
    total_nfe = eff_steps * nfe_per_step
    req_vram_gib = compute_diffusion_vram_gib(fam, w, h, eff_frames, eff_cfg)
    requires_bf16 = fam == "flux"

    trajectory: list[dict[str, Any]] = []
    for i in range(eff_steps + 1):
        t = 1.0 - (i / float(eff_steps)) if eff_steps > 0 else 0.0
        snr = compute_vp_snr_db(cosine_alpha_bar(t), clamp=40.0)
        trajectory.append(
            {
                "step": i,
                "t": t,
                "alpha_bar": snr["alpha_bar"],
                "raw_snr_db": snr["raw_snr_db"],
                "clamped_snr_db": snr["clamped_snr_db"],
                "snr_display": snr["display"],
            }
        )

    px = (w * h) / 1_048_576.0
    speed_mult = (
        1.0 + (eff_frames - 1) * 0.14
        if fam == "video"
        else (1.45 if fam == "flux" else 1.0)
    )

    gpu_quotes: list[dict[str, Any]] = []
    recommended_gpu: str | None = None
    first_fits: str | None = None
    first_tight: str | None = None

    for spec in sorted(GPU_CATALOG, key=lambda s: s.rate_per_hour):
        usable_gib = float(
            getattr(spec, "usable_vram_gib", None)
            or USABLE_VRAM_GIB.get(spec.id, spec.vram_gb * 0.94)
        )
        headroom = usable_gib - req_vram_gib
        comfort = max(2.0, usable_gib * 0.15)
        no_bf16 = requires_bf16 and not spec.supports_bf16
        ok = (not no_bf16) and (headroom >= 0.0)
        if no_bf16:
            status = "unsupported"
            reason_code: str | None = "bf16_unsupported_sm75"
        elif not ok:
            status = "insufficient"
            reason_code = "vram_gate_blocked"
        elif headroom >= comfort:
            status = "fits"
            reason_code = None
            if first_fits is None:
                first_fits = spec.id
        else:
            status = "tight"
            reason_code = None
            if first_tight is None:
                first_tight = spec.id

        if ok:
            base_sec = DIFFUSION_BASE_SEC.get(spec.id, 16.0)
            if dist:
                secs: float | None = max(0.25, base_sec * px * 0.089)
            else:
                secs = max(0.20, base_sec * px * (total_nfe / 48.0) * speed_mult)
            cu: float | None = (secs / 3600.0) * spec.rate_per_hour
            cu_100: float | None = cu * 100.0
            formatted_item = f"{cu * 1000.0:.2f} mCU" if cu < 0.01 else f"{cu:.4f} CU"
            formatted_100 = f"{cu_100:.3f} CU" if cu_100 < 1.0 else f"{cu_100:.2f} CU"
        else:
            secs = None
            cu = None
            cu_100 = None
            formatted_item = "—"
            formatted_100 = "—"

        gpu_quotes.append(
            {
                "id": spec.id,
                "name": spec.name,
                "usable_gib": usable_gib,
                "rate_per_hour": spec.rate_per_hour,
                "supports_bf16": spec.supports_bf16,
                "status": status,
                "headroom_gib": headroom,
                "quote_allowed": ok,
                "est_seconds": secs,
                "cu_per_image": cu,
                "mcu_per_image": (cu * 1000.0) if cu is not None else None,
                "cu_per_100_images": cu_100,
                "formatted_per_item": formatted_item,
                "formatted_per_100": formatted_100,
                "reason_code": reason_code,
            }
        )

    order_index = {spec.id: idx for idx, spec in enumerate(GPU_CATALOG)}
    gpu_quotes.sort(key=lambda item: order_index.get(item["id"], 999))
    recommended_gpu = first_fits or first_tight

    return {
        "family": fam,
        "raw_family": "wan21" if is_wan else fam,
        "is_distilled_preset": dist,
        "steps": eff_steps,
        "cfg": eff_cfg,
        "width": w,
        "height": h,
        "frames": eff_frames,
        "pixel_area_factor": px,
        "latent_channels": ch,
        "latent_frames": lf,
        "latent_shape": latent_shape,
        "latent_shape_text": f"[{', '.join(str(x) for x in latent_shape)}]",
        "nfe_per_step": nfe_per_step,
        "total_nfe": total_nfe,
        "required_vram_gib": req_vram_gib,
        "requires_bf16": requires_bf16,
        "trajectory": trajectory,
        "gpu_quotes": gpu_quotes,
        "recommended_gpu": recommended_gpu,
    }


def simulate_outlier_quantization(
    method: str = "nf4",
    *,
    inject_outliers: bool = True,
    num_outliers: int = 10,
    outlier_value: float = 64.0,
    block_size: int = 64,
) -> dict[str, Any]:
    """Pure-Python 1,024-weight outlier quantization benchmark with half-up rounding parity (`AL-P2-03`)."""
    import struct

    fmt = (method or "nf4").strip().lower()
    n_total = 1024
    n_out = max(0, min(n_total - 1, int(num_outliers))) if inject_outliers else 0
    n_norm = n_total - n_out
    weights = [
        _round_half_up(-1.0 + (2.0 * i) / max(1, n_norm - 1), 6) for i in range(n_norm)
    ]
    weights.extend([float(outlier_value)] * n_out)

    global_absmax = max(abs(w) for w in weights) or 1.0
    dequantized: list[float] = []
    normal_levels: set[int] = set()

    if fmt == "fp16":
        for w in weights:
            clamped = max(-65504.0, min(65504.0, w))
            dequantized.append(struct.unpack("!e", struct.pack("!e", clamped))[0])
    elif fmt == "nf4":
        blk_sz = max(1, int(block_size))
        for start in range(0, n_total, blk_sz):
            blk = weights[start : start + blk_sz]
            am = max(abs(x) for x in blk) or 1.0
            for x in blk:
                xn = x / am
                nearest = min(NF4_CODEBOOK, key=lambda c: abs(c - xn))
                dequantized.append(nearest * am)
    else:
        qmax = 127 if fmt == "int8" else 7
        scale = global_absmax / float(qmax)
        for idx, w in enumerate(weights):
            q = max(-qmax, min(qmax, round_half_up_int(w / scale)))
            dequantized.append(q * scale)
            if idx < n_norm:
                normal_levels.add(q)

    clean_count = min(960, n_norm)
    clean_mse = (
        sum((weights[i] - dequantized[i]) ** 2 for i in range(clean_count))
        / float(max(1, clean_count))
    )
    return {
        "method": fmt,
        "inject_outliers": bool(inject_outliers),
        "num_outliers": n_out,
        "weights": weights,
        "dequantized": dequantized,
        "clean_960_mse": clean_mse,
        "clean_960_rmse": math.sqrt(clean_mse),
        "normal_unique_levels": sorted(normal_levels),
    }


def _round_half_up(value: float, digits: int = 2) -> float:
    """Explicit decimal ROUND_HALF_UP matching TypeScript/JS rounding (e.g. 0.625 -> 0.63)."""
    quant = Decimal("1" if digits <= 0 else "0." + "0" * (digits - 1) + "1")
    return float(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP))


def _decimal_floor_div(numerator: float | Decimal, denominator: float | Decimal) -> int:
    """Exact Decimal ROUND_FLOOR division fixing IEEE-754 floor drift (e.g. 1.2 / 0.4 == 3)."""
    num = numerator if isinstance(numerator, Decimal) else Decimal(str(numerator))
    den = denominator if isinstance(denominator, Decimal) else Decimal(str(denominator))
    if num <= 0 or den <= 0:
        return 0
    return int((num / den).to_integral_value(rounding=ROUND_FLOOR))


def is_valid_quant_mode(quant: str, mode: str) -> bool:
    """Reject physically invalid quant/mode combinations (Blueprint Section 5.2)."""
    q = (quant or "").strip().lower()
    m = (mode or "").strip().lower()
    if m in {"full", "full_finetune"} and q in {"nf4", "int8", "q4_k_m", "int4", "q4", "fp4"}:
        return False
    if m in {"lora", "lora_finetune", "qlora_finetune"} and q == "q4_k_m":
        return False
    return True


def _module_dims(name: str, hidden_size: int, kv_dim: int, ffn_dim: int) -> tuple[int, int]:
    key = name.strip().lower()
    if key in {"q_proj", "o_proj"}:
        return (hidden_size, hidden_size)
    if key in {"k_proj", "v_proj"}:
        return (hidden_size, kv_dim)
    if key in {"gate_proj", "up_proj"}:
        return (hidden_size, ffn_dim)
    if key == "down_proj":
        return (ffn_dim, hidden_size)
    return (hidden_size, hidden_size)


def compute_cu_juicer(balance: float, mode: str = "balanced") -> dict[str, Any]:
    """Translate Compute Units into concrete AI outcomes and GPU runtime hours using Decimal ROUND_FLOOR."""
    safe_balance = max(0.0, float(balance))
    normalized_mode = mode.strip().lower() if mode else "balanced"
    if normalized_mode not in JUICER_MODE_CONFIG:
        normalized_mode = "balanced"
    cfg = JUICER_MODE_CONFIG[normalized_mode]

    bal_dec = Decimal(str(safe_balance))
    hours_by_gpu = {
        spec.id: float(
            (bal_dec / Decimal(str(spec.rate_per_hour))).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
        )
        for spec in GPU_CATALOG
    }
    lora_runs = _decimal_floor_div(bal_dec, cfg["cu_per_lora"])
    video_clips = _decimal_floor_div(bal_dec, cfg["cu_per_video"])
    image_gens = _decimal_floor_div(bal_dec, cfg["cu_per_image"])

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
    num_layers: int | None = None,
    hidden_size: int | None = None,
    kv_dim: int | None = None,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    kv_bytes_per_elem: float | None = None,
    paged_kv_factor: float | None = None,
    use_cache: bool | None = None,
    total_model_params: int | None = None,
    trainable_params: int | None = None,
    allowed_accelerators: Sequence[str] | None = None,
) -> dict[str, Any]:
    """GiB-calibrated GPU VRAM breakdown & 6-state accelerator gate (0-CU simulation).

    - Weights: `params_b * 1e9 * bytes_per_param / 2^30` GiB.
    - Inference KV Cache (GQA-aware): `2 * L * B * T * (H_kv * D_h) * b_kv * gamma_paged / 2^30`.
    - Training (`mode in {'lora', 'full'}` or `use_cache=False`): persistent KV Cache === 0,
      while attention activations remain strictly positive (`activations_gib > 0`).
    - Hardware gate uses usable VRAM (`T4=15, L4=22.5, A100=39, H100=79, G4=94.5 GiB`) and
      comfort margin `M = max(2 GiB, 0.15 * usable_vram_gib)`, reporting `unsupported` for T4 BF16.
    """
    safe_params_b = max(0.1, float(params_b))
    safe_rank = max(0, int(lora_rank))
    safe_seq_len = max(128, int(seq_len))
    safe_batch = max(1, int(batch_size))
    q_key = (quant or "nf4").strip().lower()
    bytes_per_param = QUANT_BYTES_PER_PARAM.get(q_key, 0.54)
    weights_evidence = QUANT_EVIDENCE.get(q_key, "heuristic")
    m_key = (mode or "lora").strip().lower()
    if m_key not in {"lora", "inference", "full"}:
        m_key = "lora"

    combo_valid = is_valid_quant_mode(q_key, m_key)

    # Exact GiB conversion (base-2 2^30) using canonical integer total_model_params when supplied
    eff_total_params = float(total_model_params) if (total_model_params and total_model_params > 0) else (safe_params_b * 1_000_000_000.0)
    weights_bytes = eff_total_params * bytes_per_param
    weights_gib_raw = weights_bytes / float(GIB_BYTES)

    scale_sqrt = math.sqrt((eff_total_params / 1_000_000_000.0) / 7.0)
    training_mode = m_key in {"lora", "full"}
    eff_use_cache = (not training_mode) if use_cache is None else (bool(use_cache) and not training_mode)

    kv_cache_bytes = 0
    kv_cache_gib_raw = 0.0
    kv_evidence = "exact"
    training_kv_disabled_note: str | None = None

    if training_mode or not eff_use_cache:
        # Blueprint §5.2: Training forces persistent KV Cache === 0, while activations remain > 0.
        kv_cache_bytes = 0
        kv_cache_gib_raw = 0.0
        training_kv_disabled_note = (
            "Training disables persistent KV cache (use_cache=False -> KV=0 GiB), "
            "but forward/backward attention activations remain strictly positive."
        )
    else:
        arch_layers, arch_kv_heads = next(
            ((ly, kh) for max_b, ly, kh in _ARCH_THRESH if safe_params_b <= max_b),
            (80, 8),
        )
        eff_layers = int(num_layers) if num_layers is not None else arch_layers
        eff_head_dim = int(head_dim) if head_dim is not None else 128
        if num_kv_heads is not None:
            eff_kv_dim = int(num_kv_heads) * eff_head_dim
        elif kv_dim is not None:
            eff_kv_dim = int(kv_dim)
        elif hidden_size is not None:
            eff_kv_dim = max(128, int(hidden_size) // 4)
            kv_evidence = "heuristic"
        else:
            eff_kv_dim = arch_kv_heads * eff_head_dim
            kv_evidence = "heuristic"
        b_kv = float(kv_bytes_per_elem) if kv_bytes_per_elem is not None else 2.0
        gamma = float(paged_kv_factor) if paged_kv_factor is not None else 1.0
        kv_cache_bytes = int(
            round(2.0 * eff_layers * safe_batch * safe_seq_len * eff_kv_dim * b_kv * gamma)
        )
        kv_cache_gib_raw = kv_cache_bytes / float(GIB_BYTES)

    sb_factor = scale_sqrt * (safe_seq_len / 2048.0) * (safe_batch / 2.0)
    if m_key == "inference":
        gradients_gib_raw = 0.0
        optimizer_gib_raw = 0.0
        activations_gib_raw = 0.4 + 0.25 * sb_factor
    elif m_key == "lora":
        eff_rank = max(1, safe_rank)
        if trainable_params is not None and trainable_params >= 0:
            trainable_p = float(trainable_params)
            gradients_gib_raw = (trainable_p * 4.0) / float(GIB_BYTES)
            optimizer_gib_raw = (trainable_p * 8.0) / float(GIB_BYTES)
        else:
            trainable_p = eff_total_params * 0.002 * (eff_rank / 16.0)
            gradients_gib_raw = (trainable_p * 4.0) / float(GIB_BYTES) + 0.08 * scale_sqrt
            optimizer_gib_raw = (trainable_p * 8.0) / float(GIB_BYTES) + 0.18 * scale_sqrt
        quant_act_factor = 1.25 if bytes_per_param >= 2.0 else 1.0
        activations_gib_raw = 1.0 + quant_act_factor * sb_factor
    else:
        # Full FT: native FP32 has 4B grads + 8B AdamW moments (no extra master copy);
        # mixed-precision (BF16/FP16) has 2B grads + 12B FP32 master+moments.
        if q_key == "fp32":
            gradients_gib_raw = (eff_total_params * 4.0) / float(GIB_BYTES)
            optimizer_gib_raw = (eff_total_params * 8.0) / float(GIB_BYTES)
        else:
            gradients_gib_raw = (eff_total_params * 2.0) / float(GIB_BYTES)
            optimizer_gib_raw = (eff_total_params * 12.0) / float(GIB_BYTES)
        activations_gib_raw = 1.5 + 2.2 * sb_factor

    weights_gb = _round_half_up(weights_gib_raw, 4)
    kv_cache_gb = 0.0 if kv_cache_bytes == 0 else _round_half_up(kv_cache_gib_raw, 6)
    gradients_gb = _round_half_up(gradients_gib_raw, 4)
    optimizer_gb = _round_half_up(optimizer_gib_raw, 4)
    activations_gb = _round_half_up(activations_gib_raw, 4)
    total_gb_raw = (
        weights_gib_raw
        + kv_cache_gib_raw
        + gradients_gib_raw
        + optimizer_gib_raw
        + activations_gib_raw
    )
    total_gb = _round_half_up(total_gb_raw, 4)

    requires_bf16 = q_key == "bf16"
    requires_fp8 = q_key == "fp8"
    allowed_set = (
        frozenset(str(a).strip().upper() for a in allowed_accelerators if str(a).strip())
        if allowed_accelerators is not None
        else None
    )

    gpu_compat: list[dict[str, Any]] = []
    first_fits: str | None = None
    first_tight: str | None = None

    for spec in sorted(GPU_CATALOG, key=lambda s: s.rate_per_hour):
        usable_gib = float(getattr(spec, "usable_vram_gib", None) or USABLE_VRAM_GIB.get(spec.id, spec.vram_gb * 0.94))
        # Evaluate 6-state fit decision on UNROUNDED headroom (AL-P1-04) so boundary values
        # like -0.004 GiB never misclassify as TIGHT (+0.00).
        headroom_raw = usable_gib - total_gb_raw
        comfort_margin_raw = max(2.0, usable_gib * 0.15)
        headroom = _round_half_up(headroom_raw, 4)
        comfort_margin = _round_half_up(comfort_margin_raw, 4)
        allowed_by_quota = True if allowed_set is None else (spec.id in allowed_set)
        supports_fp8 = spec.id in GPU_FP8_SUPPORT

        if not combo_valid:
            status = "unsupported"
            capability_note: str | None = f"Combination {q_key.upper()} + {m_key} is physically unsupported"
        elif requires_bf16 and not spec.supports_bf16:
            status = "unsupported"
            capability_note = f"{spec.id} (sm_75) lacks native BF16 hardware support"
        elif requires_fp8 and not supports_fp8:
            status = "unsupported"
            capability_note = f"{spec.id} lacks native FP8 hardware support"
        elif headroom_raw >= comfort_margin_raw:
            status = "fits"
            capability_note = None
            if first_fits is None and allowed_by_quota:
                first_fits = spec.id
        elif headroom_raw >= 0.0:
            status = "tight"
            capability_note = None
            if first_tight is None and allowed_by_quota:
                first_tight = spec.id
        elif headroom_raw >= -0.5 and weights_evidence == "heuristic":
            status = "uncertain"
            capability_note = "near_boundary_heuristic"
        else:
            status = "insufficient"
            capability_note = None

        entry: dict[str, Any] = {
            "id": spec.id,
            "name": spec.name,
            "vram_gb": spec.vram_gb,
            "usable_vram_gb": usable_gib,
            "usable_vram_gib": usable_gib,
            "rate_per_hour": spec.rate_per_hour,
            "tflops_fp16": spec.tflops_fp16,
            "supports_bf16": spec.supports_bf16,
            "supports_fp8": supports_fp8,
            "status": status,
            "headroom_gb": headroom,
            "comfort_margin_gb": comfort_margin,
            "allowed_by_quota": allowed_by_quota,
        }
        if capability_note:
            entry["note"] = capability_note
            entry["reason"] = capability_note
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
        "combo_valid": combo_valid,
        "weights_gb": weights_gb,
        "weights_gib": weights_gb,
        "kv_cache_gb": kv_cache_gb,
        "kv_cache_gib": kv_cache_gb,
        "kv_cache_bytes": kv_cache_bytes,
        "gradients_gb": gradients_gb,
        "gradients_gib": gradients_gb,
        "optimizer_gb": optimizer_gb,
        "optimizer_gib": optimizer_gb,
        "activations_gb": activations_gb,
        "activations_gib": activations_gb,
        "total_gb": total_gb,
        "total_gib": total_gb,
        "weights_evidence": weights_evidence,
        "kv_evidence": kv_evidence,
        "evidence_level": "heuristic" if training_mode or weights_evidence == "heuristic" else "exact",
        "training_kv_disabled_note": training_kv_disabled_note,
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
    rs_lora: bool = False,
    kv_dim: int | None = None,
    intermediate_size: int | None = None,
    ffn_dim: int | None = None,
    module_names: Sequence[str] | None = None,
    target_module_names: Sequence[str] | None = None,
    total_model_params: int | None = None,
    layer_specs: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute exact heterogeneous LoRA/rsLoRA parameter counts, dual denominators, and BF16 adapter MiB.

    Supports both legacy uniform projection mode (v1) and exact heterogeneous double sum
    `sum_l sum_m r_{lm} * (d_{in,lm} + d_{out,lm})` (v2, Blueprint Section 5.1).
    """
    h = max(64, int(hidden_size))
    layers = max(1, int(num_layers))
    r = max(1, int(rank))
    a = max(0.01, float(alpha))
    modules_count = max(1, int(target_modules))
    eff_kv_dim = int(kv_dim) if kv_dim is not None else h
    eff_ffn_dim = int(intermediate_size or ffn_dim or (h * 4))
    resolved_names = list(module_names or target_module_names or [])

    if layer_specs:
        trainable_params = 0
        target_base_params = 0
        ref_rank: int | None = None
        for item in layer_specs:
            item_layers = int(item.get("num_layers", 1))
            d_in = int(item["d_in"])
            d_out = int(item["d_out"])
            item_r = int(item["rank"])
            if item_r > 0:
                ref_rank = item_r if ref_rank is None else max(ref_rank, item_r)
            trainable_params += item_layers * item_r * (d_in + d_out)
            target_base_params += item_layers * d_in * d_out
        modules_count = len(layer_specs)
        if ref_rank is not None:
            r = ref_rank
    elif resolved_names:
        trainable_params = 0
        target_base_params = 0
        for mod in resolved_names:
            d_in, d_out = _module_dims(mod, h, eff_kv_dim, eff_ffn_dim)
            trainable_params += layers * r * (d_in + d_out)
            target_base_params += layers * d_in * d_out
        modules_count = len(resolved_names)
    else:
        target_base_params = layers * modules_count * h * h
        trainable_params = layers * modules_count * (2 * h * r)

    scaling_factor = (
        _round_half_up(a / math.sqrt(r), 6) if rs_lora else _round_half_up(a / r, 6)
    )
    adapter_bf16_bytes = trainable_params * 2
    adapter_bf16_mib = _round_half_up(adapter_bf16_bytes / float(MIB_BYTES), 4)
    pct_of_target_layers = (
        _round_half_up((trainable_params / target_base_params) * 100.0, 6)
        if target_base_params > 0
        else 0.0
    )
    pct_of_total_model = (
        _round_half_up((trainable_params / total_model_params) * 100.0, 6)
        if total_model_params and total_model_params > 0
        else None
    )
    reduction_pct = (
        _round_half_up(max(0.0, (1.0 - (trainable_params / target_base_params)) * 100.0), 4)
        if target_base_params > 0
        else 0.0
    )

    return {
        "hidden_size": h,
        "num_layers": layers,
        "rank": r,
        "alpha": a,
        "rs_lora": bool(rs_lora),
        "target_modules": modules_count,
        "module_names": resolved_names or None,
        "base_params": target_base_params,
        "target_layer_params": target_base_params,
        "total_model_params": total_model_params,
        "trainable_params": trainable_params,
        "pct_of_target_layers": pct_of_target_layers,
        "pct_of_total_model": pct_of_total_model,
        "reduction_pct": reduction_pct,
        "adapter_bf16_bytes": adapter_bf16_bytes,
        "adapter_bf16_mib": adapter_bf16_mib,
        "adapter_mb": _round_half_up(adapter_bf16_bytes / float(MIB_BYTES), 2),
        "scaling_factor": scaling_factor,
        "evidence_level": "exact",
    }


def check_vram_fit(
    min_vram_gb: int | float,
    recommended_vram_gb: int | float,
    gpu_id: str | None,
) -> tuple[str, str, str]:
    """Evaluate tool recipe VRAM fit against a selected or active GPU using usable GiB."""
    if min_vram_gb <= 0:
        return (
            "fits",
            "本地 0-CU 运行，无需云端 GPU 显存",
            "Runs locally at 0 CU — no cloud GPU VRAM required",
        )
    if not gpu_id or gpu_id.upper() not in GPU_BY_ID:
        return (
            "unknown",
            f"请先选择 GPU（最低需要 {min_vram_gb} GiB，推荐 {recommended_vram_gb} GiB）",
            f"Select a GPU first (min {min_vram_gb} GiB, recommended {recommended_vram_gb} GiB)",
        )

    spec = GPU_BY_ID[gpu_id.upper()]
    usable_gib = float(spec.usable_vram_gib)
    usable_label = f"{usable_gib:g}"
    if usable_gib >= recommended_vram_gb:
        return (
            "fits",
            f"{spec.id} ({usable_label} GiB 可用) 显存充裕，推荐配置 {recommended_vram_gb} GiB",
            f"{spec.id} ({usable_label} GiB usable) fits comfortably (recommended {recommended_vram_gb} GiB)",
        )
    if usable_gib >= min_vram_gb:
        return (
            "tight",
            f"{spec.id} ({usable_label} GiB 可用) 可运行但较紧凑（建议 4-bit 量化或 {recommended_vram_gb} GiB+）",
            f"{spec.id} ({usable_label} GiB usable) is tight — enable 4-bit quant or upgrade to {recommended_vram_gb} GiB+",
        )
    return (
        "insufficient",
        f"{spec.id} ({usable_label} GiB 可用) 显存不足，最低要求 {min_vram_gb} GiB",
        f"{spec.id} ({usable_label} GiB usable) has insufficient VRAM (requires at least {min_vram_gb} GiB)",
    )
