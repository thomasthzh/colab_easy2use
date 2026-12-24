import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium", app_title="0-CU LoRA & GPU VRAM Lab — colab_easy2use")


@app.cell
def _():
    from decimal import Decimal, ROUND_HALF_UP
    import math
    import marimo as mo
    return Decimal, ROUND_HALF_UP, math, mo


@app.cell
def _(mo):
    mo.md(
        """
        # LoRA & GPU VRAM Interactive Lab (`0 CU · Local Simulation`)

        Explore how **Low-Rank Adaptation (LoRA)** compresses trainable projection parameters and how
        quantization (`NF4`, `INT8`, `BF16`, `FP16`, `FP32`) determines which Google Colab GPU fits
        your fine-tuning run **before spending a single Compute Unit**.

        *Formulas in this notebook match `backend/colab_easy2use/services/juicer.py` exactly.*
        """
    )
    return


@app.cell
def _(mo):
    model_preset = mo.ui.dropdown(
        options={
            "Qwen2.5 / Llama 3B (3.0B, d=2048, L=36)": "3b",
            "Qwen2.5-7B / Llama-3-8B (7.0B, d=3584, L=28)": "7b",
            "Qwen2.5-14B (14.8B, d=5120, L=48)": "14b",
            "Qwen2.5-32B (32.5B, d=5120, L=64)": "32b",
            "Llama-3-70B (70.6B, d=8192, L=80)": "70b",
        },
        value="Qwen2.5-7B / Llama-3-8B (7.0B, d=3584, L=28)",
        label="Base Model Preset",
    )
    quant_mode = mo.ui.dropdown(
        options=["nf4", "q4_k_m", "int8", "bf16", "fp16", "fp32"],
        value="nf4",
        label="Weight Precision",
    )
    train_mode = mo.ui.dropdown(
        options=["lora", "inference", "full"],
        value="lora",
        label="Workload Mode",
    )
    lora_rank = mo.ui.slider(start=4, stop=128, step=4, value=16, label="LoRA Rank (r)")
    lora_alpha = mo.ui.slider(start=8, stop=256, step=8, value=32, label="LoRA Alpha (α)")
    target_modules = mo.ui.slider(start=2, stop=8, step=1, value=4, label="Target Projections / Layer")
    seq_len = mo.ui.slider(start=512, stop=16384, step=512, value=2048, label="Sequence Length")
    batch_size = mo.ui.slider(start=1, stop=16, step=1, value=2, label="Micro Batch Size")

    mo.vstack(
        [
            mo.hstack([model_preset, quant_mode, train_mode], justify="start"),
            mo.hstack([lora_rank, lora_alpha, target_modules], justify="start"),
            mo.hstack([seq_len, batch_size], justify="start"),
        ]
    )
    return (
        batch_size,
        lora_alpha,
        lora_rank,
        model_preset,
        quant_mode,
        seq_len,
        target_modules,
        train_mode,
    )


@app.cell
def _(
    Decimal,
    ROUND_HALF_UP,
    batch_size,
    lora_alpha,
    lora_rank,
    math,
    mo,
    model_preset,
    quant_mode,
    seq_len,
    target_modules,
    train_mode,
):
    def round2(value: float) -> float:
        return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    # Canonical coefficients matching backend/colab_easy2use/services/juicer.py
    presets = {
        "3b": {"params_b": 3.0, "hidden": 2048, "layers": 36},
        "7b": {"params_b": 7.0, "hidden": 3584, "layers": 28},
        "14b": {"params_b": 14.8, "hidden": 5120, "layers": 48},
        "32b": {"params_b": 32.5, "hidden": 5120, "layers": 64},
        "70b": {"params_b": 70.6, "hidden": 8192, "layers": 80},
    }
    quant_bytes = {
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
    # (id, vram_gb, rate_per_hour, supports_bf16)
    gpu_catalog = [
        ("T4", 16.0, 1.10, False),
        ("L4", 24.0, 1.60, True),
        ("A100", 40.0, 7.50, True),
        ("G4", 96.0, 10.00, True),
        ("H100", 80.0, 12.50, True),
    ]

    spec = presets[model_preset.value]
    params_b = spec["params_b"]
    hidden = spec["hidden"]
    layers = spec["layers"]
    r = lora_rank.value
    alpha = float(lora_alpha.value)
    modules = target_modules.value
    seq = seq_len.value
    bs = batch_size.value
    q_key = quant_mode.value
    m_key = train_mode.value

    # LoRA math (exact match to services/juicer.py:compute_lora_math)
    targeted_base_params = layers * modules * hidden * hidden
    trainable_params = layers * modules * (2 * hidden * r)
    reduction_pct = round(max(0.0, (1.0 - (trainable_params / max(targeted_base_params, 1))) * 100.0), 4)
    adapter_mib = round((trainable_params * 2) / (1024 * 1024), 2)
    scaling = round(alpha / max(r, 1), 4)

    # VRAM breakdown (exact match to services/juicer.py:estimate_vram)
    bytes_per_param = quant_bytes.get(q_key, 0.58)
    weights_gb = params_b * bytes_per_param
    scale_sqrt = math.sqrt(params_b / 7.0)
    kv_cache_gb = 0.55 * scale_sqrt * (seq / 2048.0) * (bs / 2.0)

    if m_key == "inference":
        gradients_gb = 0.0
        optimizer_gb = 0.0
        activations_gb = 0.90 + 0.45 * scale_sqrt * (seq / 2048.0) * (bs / 2.0)
    elif m_key == "lora":
        trainable_b = params_b * 0.002 * (r / 16.0)
        gradients_gb = max(0.05, trainable_b * 4.0 + 0.12 * scale_sqrt)
        optimizer_gb = max(0.10, trainable_b * 12.0 + 0.35 * scale_sqrt)
        quant_act_factor = 1.35 if bytes_per_param >= 2.0 else 1.0
        activations_gb = (
            1.20
            + 1.15 * quant_act_factor * scale_sqrt * (seq / 2048.0) * (bs / 2.0)
        )
    else:
        gradients_gb = params_b * 2.0
        optimizer_gb = params_b * 8.0
        activations_gb = 1.60 + 2.40 * scale_sqrt * (seq / 2048.0) * (bs / 2.0)

    weights_gb = round2(weights_gb)
    kv_cache_gb = round2(kv_cache_gb)
    gradients_gb = round2(gradients_gb)
    optimizer_gb = round2(optimizer_gb)
    activations_gb = round2(activations_gb)
    total_gb = round2(weights_gb + kv_cache_gb + gradients_gb + optimizer_gb + activations_gb)

    bars_svg = []
    max_vram = 96.0
    recommended_gpu = None
    first_fits = None
    first_tight = None
    for gid, vram, rate, supports_bf16 in sorted(gpu_catalog, key=lambda x: x[2]):
        if q_key == "bf16" and not supports_bf16:
            continue
        headroom = round2(vram - total_gb)
        comfort_margin = max(2.0, vram * 0.15)
        if headroom >= comfort_margin and first_fits is None:
            first_fits = gid
        elif headroom >= 0.0 and first_tight is None:
            first_tight = gid
    recommended_gpu = first_fits or first_tight

    for idx, (gid, vram, rate, supports_bf16) in enumerate(gpu_catalog):
        y = 18 + idx * 36
        bar_w = int((vram / max_vram) * 330)
        req_w = min(330, int((total_gb / max_vram) * 330))
        headroom = round2(vram - total_gb)
        comfort_margin = max(2.0, vram * 0.15)
        if q_key == "bf16" and not supports_bf16:
            color = "#ef4444"
            tag = "NO BF16 (use FP16/NF4)"
        elif headroom >= comfort_margin:
            color = "#22c55e"
            tag = f"FITS (+{headroom:.2f} GB)"
        elif headroom >= 0.0:
            color = "#f59e0b"
            tag = f"TIGHT (+{headroom:.2f} GB)"
        else:
            color = "#ef4444"
            tag = f"INSUFFICIENT ({headroom:.2f} GB)"
        bars_svg.append(
            f'<text x="0" y="{y + 15}" fill="#cbd5e1" font-size="12" font-family="monospace">{gid} ({int(vram)}GB)</text>'
            f'<rect x="95" y="{y}" width="{bar_w}" height="20" rx="5" fill="#1e293b" stroke="#334155"/>'
            f'<rect x="95" y="{y}" width="{min(req_w, bar_w)}" height="20" rx="5" fill="{color}" opacity="0.88"/>'
            f'<text x="438" y="{y + 15}" fill="{color}" font-size="12" font-family="monospace">{tag} · {rate:.2f} CU/h</text>'
        )

    rec_label = recommended_gpu or "None (exceeds 96 GB G4)"
    svg = f"""
    <div style="background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:16px;color:#e2e8f0">
      <div style="font-size:14px;font-weight:600;margin-bottom:10px">
        Estimated Peak VRAM: <span style="color:#38bdf8">{total_gb:.2f} GB</span>
        &nbsp;|&nbsp; Recommended GPU: <span style="color:#22c55e">{rec_label}</span>
        &nbsp;|&nbsp; LoRA Trainable: <span style="color:#a78bfa">{trainable_params:,}</span>
        (Reduction {reduction_pct:.2f}% vs targeted projections, Adapter {adapter_mib:.2f} MiB, α/r = {scaling:.2f})
      </div>
      <svg width="100%" viewBox="0 0 700 210" xmlns="http://www.w3.org/2000/svg">
        {''.join(bars_svg)}
      </svg>
    </div>
    """

    breakdown_md = mo.md(
        f"""
        | Component | Memory (GB) | Formula Note |
        |---|---:|---|
        | Base Weights (`{q_key.upper()}`) | **{weights_gb:.2f}** | `params_b × {bytes_per_param} B/param` |
        | KV Cache (`seq={seq}`, `bs={bs}`) | **{kv_cache_gb:.2f}** | GQA-adjusted heuristic scaling with `√(params_b/7)` |
        | Gradients (`{m_key}`) | **{gradients_gb:.2f}** | Adapter-only gradients in LoRA mode |
        | Optimizer States (AdamW) | **{optimizer_gb:.2f}** | 8 B/param FP32 moments (full) vs adapter-only (LoRA) |
        | Activations & CUDA Workspace | **{activations_gb:.2f}** | Gradient-checkpointed activation + CUDA context overhead |
        | **Total Estimated VRAM** | **{total_gb:.2f} GB** | **Recommended GPU: `{rec_label}`** |
        """
    )
    mo.vstack([mo.Html(svg), breakdown_md])
    return


@app.cell
def _(lora_alpha, lora_rank, mo):
    r_val = lora_rank.value
    a_val = lora_alpha.value
    mo.md(
        f"""
        ### LoRA Update Intuition

        $$W' = W_0 + \\frac{{\\alpha}}{{r}} \\cdot (B A) = W_0 + \\frac{{{a_val}}}{{{r_val}}} \\cdot (B A)$$

        - **Targeted projection base parameters** $L \\times M \\times d^2$ stay frozen (often quantized in `NF4`).
        - **Low-rank factors** $A \\in \\mathbb{{R}}^{{r \\times d}}$ and $B \\in \\mathbb{{R}}^{{d \\times r}}$ cut trainable adapter state memory dramatically (while frozen weights and activations still occupy VRAM).
        - Effective scaling factor here is **`{a_val / max(r_val, 1):.2f}x`** — raise `alpha` relative to `r` to scale adapter updates without changing adapter size in MiB.
        """
    )
    return


if __name__ == "__main__":
    app.run()
