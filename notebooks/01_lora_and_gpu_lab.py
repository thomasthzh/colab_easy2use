import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="0-CU LoRA & GPU VRAM Lab — colab_easy2use",
    html_head_file="html_head.html",
)


@app.cell
def _():
    import html as html_lib
    import math
    from pathlib import Path
    import sys

    import marimo as mo

    _repo_backend = Path(__file__).resolve().parent.parent / "backend"
    if _repo_backend.is_dir() and str(_repo_backend) not in sys.path:
        sys.path.insert(0, str(_repo_backend))

    from colab_easy2use.services.juicer import (
        DEFAULT_MODEL_PRESETS,
        GPU_FP8_SUPPORT,
        USABLE_VRAM_GIB,
        compute_lora_math,
        estimate_vram,
        is_valid_quant_mode,
    )

    ALL_LORA_MODULES = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    QKVO_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

    MODEL_CATALOG_PRESETS = {
        "3b": {
            "model_id": "Qwen/Qwen2.5-3B-Instruct",
            "label": "Qwen2.5-3B (3.09B, h=2048, L=36, kv=256, ff=11008)",
            **DEFAULT_MODEL_PRESETS["Qwen/Qwen2.5-3B-Instruct"],
        },
        "7b": {
            "model_id": "Qwen/Qwen2.5-7B-Instruct",
            "label": "Qwen2.5-7B (7.62B, h=3584, L=28, kv=512, ff=18944)",
            **DEFAULT_MODEL_PRESETS["Qwen/Qwen2.5-7B-Instruct"],
        },
        "8b": {
            "model_id": "meta-llama/Llama-3-8B-Instruct",
            "label": "Llama-3-8B (8.03B, h=4096, L=32, kv=1024, ff=14336)",
            **DEFAULT_MODEL_PRESETS["meta-llama/Llama-3-8B-Instruct"],
        },
        "14b": {
            "model_id": "Qwen/Qwen2.5-14B-Instruct",
            "label": "Qwen2.5-14B (14.77B, h=5120, L=48, kv=1024, ff=13824)",
            **DEFAULT_MODEL_PRESETS["Qwen/Qwen2.5-14B-Instruct"],
        },
        "32b": {
            "model_id": "Qwen/Qwen2.5-32B-Instruct",
            "label": "Qwen2.5-32B (32.76B, h=5120, L=64, kv=1024, ff=27648)",
            **DEFAULT_MODEL_PRESETS["Qwen/Qwen2.5-32B-Instruct"],
        },
        "70b": {
            "model_id": "meta-llama/Llama-3.3-70B-Instruct",
            "label": "Llama-3.3-70B (70.55B, h=8192, L=80, kv=1024, ff=28672)",
            **DEFAULT_MODEL_PRESETS["meta-llama/Llama-3.3-70B-Instruct"],
        },
    }

    def parse_lora_query_params(qp):
        def _qp_str(key: str, default: str = "") -> str:
            raw = qp.get(key)
            if isinstance(raw, list):
                raw = raw[0] if raw else default
            return str(raw).strip() if raw is not None else default

        def _qp_int(key: str, default: int, lo: int, hi: int, step: int = 1) -> int:
            raw = _qp_str(key)
            if not raw:
                return default
            try:
                val = int(round(float(raw)))
            except ValueError:
                return default
            val = max(lo, min(hi, val))
            if step > 1:
                val = lo + ((val - lo) // step) * step
            return val

        def _qp_float(key: str, default: float, lo: float, hi: float) -> float:
            raw = _qp_str(key)
            if not raw:
                return default
            try:
                val = float(raw)
            except ValueError:
                return default
            if not math.isfinite(val):
                return default
            return max(lo, min(hi, val))

        def _qp_bool(key: str, default: bool = False) -> bool:
            raw = _qp_str(key).lower()
            if raw in {"1", "true", "yes", "on"}:
                return True
            if raw in {"0", "false", "no", "off"}:
                return False
            return default

        raw_model = _qp_str("model").lower()
        preset_code = "7b"
        if raw_model in MODEL_CATALOG_PRESETS:
            preset_code = raw_model
        elif "32b" in raw_model:
            preset_code = "32b"
        elif "70b" in raw_model:
            preset_code = "70b"
        elif "14b" in raw_model:
            preset_code = "14b"
        elif "8b" in raw_model:
            preset_code = "8b"
        elif "3b" in raw_model:
            preset_code = "3b"

        quant_options = ["nf4", "q4_k_m", "int8", "fp8", "bf16", "fp16", "fp32"]
        raw_quant = _qp_str("quant", "nf4").lower()
        quant_code = raw_quant if raw_quant in quant_options else "nf4"

        raw_task = _qp_str("task", _qp_str("mode", "lora")).lower()
        if raw_task in {"full", "full_finetune"}:
            mode_code = "full"
        elif raw_task in {"inference", "comfy_batch", "diffusion_image", "diffusion_video"}:
            mode_code = "inference"
        else:
            mode_code = "lora"

        raw_tm = _qp_str("target_modules")
        raw_mod_alias = _qp_str("modules").lower()
        parsed_modules: list[str] = []
        if raw_tm:
            seen: set[str] = set()
            for tok in raw_tm.split(","):
                name = tok.strip().lower()
                if name in ALL_LORA_MODULES and name not in seen:
                    seen.add(name)
                    parsed_modules.append(name)
        if not parsed_modules:
            if raw_mod_alias == "all7":
                parsed_modules = list(ALL_LORA_MODULES)
            elif raw_mod_alias == "qkvo":
                parsed_modules = list(QKVO_MODULES)
            else:
                parsed_modules = list(QKVO_MODULES)

        raw_theme = _qp_str("ui_theme", "light").lower()
        ui_theme = "dark" if raw_theme == "dark" else "light"
        raw_lang = _qp_str("ui_lang", "en").lower()
        ui_lang = "zh" if raw_lang.startswith("zh") else "en"

        return {
            "preset_code": preset_code,
            "quant": quant_code,
            "mode": mode_code,
            "rs_lora": _qp_bool("rs_lora", False),
            "target_modules": parsed_modules,
            "rank": _qp_int("rank", 16, 1, 512),
            "alpha": _qp_float("alpha", 32.0, 0.01, 4096.0),
            "seq_len": _qp_int("seq_len", 2048, 128, 131072, step=128),
            "batch_size": _qp_int("batch_size", 2, 1, 256),
            "use_cache": _qp_bool("use_cache", True),
            "ui_theme": ui_theme,
            "ui_lang": ui_lang,
        }

    def evaluate_lora_vram_lab(
        *,
        preset_code: str,
        quant: str,
        mode: str,
        target_modules: list[str],
        rank: int,
        alpha: float,
        rs_lora: bool,
        seq_len: int,
        batch_size: int,
        use_cache: bool = True,
    ) -> dict:
        spec = MODEL_CATALOG_PRESETS.get(preset_code, MODEL_CATALOG_PRESETS["7b"])
        eff_modules = [m for m in target_modules if m in ALL_LORA_MODULES] or list(QKVO_MODULES)
        lora_res = compute_lora_math(
            hidden_size=spec["hidden_size"],
            num_layers=spec["num_layers"],
            rank=int(rank),
            alpha=float(alpha),
            rs_lora=bool(rs_lora),
            kv_dim=spec["kv_dim"],
            intermediate_size=spec["intermediate_size"],
            module_names=eff_modules,
            total_model_params=spec["total_model_params"],
        )
        vram_res = estimate_vram(
            params_b=spec["params_b"],
            total_model_params=spec["total_model_params"],
            trainable_params=lora_res["trainable_params"] if mode == "lora" else None,
            quant=quant,
            lora_rank=int(rank),
            seq_len=int(seq_len),
            batch_size=int(batch_size),
            mode=mode,
            num_layers=spec["num_layers"],
            hidden_size=spec["hidden_size"],
            kv_dim=spec["kv_dim"],
            num_kv_heads=spec["num_kv_heads"],
            head_dim=spec["head_dim"],
            use_cache=bool(use_cache) if mode == "inference" else False,
        )
        return {"spec": spec, "modules": eff_modules, "lora": lora_res, "vram": vram_res}

    return (
        ALL_LORA_MODULES,
        DEFAULT_MODEL_PRESETS,
        GPU_FP8_SUPPORT,
        MODEL_CATALOG_PRESETS,
        QKVO_MODULES,
        USABLE_VRAM_GIB,
        compute_lora_math,
        estimate_vram,
        evaluate_lora_vram_lab,
        html_lib,
        is_valid_quant_mode,
        math,
        mo,
        parse_lora_query_params,
    )


@app.cell
def _(
    ALL_LORA_MODULES,
    MODEL_CATALOG_PRESETS,
    html_lib,
    mo,
    parse_lora_query_params,
):
    parsed_qp = parse_lora_query_params(mo.query_params())
    ui_theme = parsed_qp["ui_theme"]
    ui_lang = parsed_qp["ui_lang"]
    is_dark = ui_theme == "dark"
    is_zh = ui_lang == "zh"

    palette = (
        {
            "bg": "#090A0B",
            "surface": "#111214",
            "surface_alt": "#181A1E",
            "ink": "#F4F4F5",
            "muted": "#A1A1AA",
            "border": "#2E3138",
            "accent": "#F97316",
            "ok": "#22C55E",
            "warn": "#F59E0B",
            "uncertain": "#A855F7",
            "danger": "#EF4444",
            "info": "#38BDF8",
        }
        if is_dark
        else {
            "bg": "#F5F5F3",
            "surface": "#FFFFFF",
            "surface_alt": "#F4F4F5",
            "ink": "#18181B",
            "muted": "#52525B",
            "border": "#D4D4D8",
            "accent": "#C2410C",
            "ok": "#137333",
            "warn": "#B53808",
            "uncertain": "#7E22CE",
            "danger": "#B91C1C",
            "info": "#0369A1",
        }
    )

    q_nav = f"?ui_theme={ui_theme}&ui_lang={ui_lang}"
    nav_html = f"""
    <nav aria-label="Workbench navigation" style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;padding:10px 14px;border-radius:10px;border:1px solid {palette['border']};background:{palette['surface']};color:{palette['ink']};margin-bottom:10px;">
      <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
        <a href="/" style="padding:5px 10px;border-radius:7px;border:1px solid {palette['border']};color:{palette['ink']};text-decoration:none;font-size:13px;font-weight:600;">← {'返回工作台' if is_zh else 'Workbench'}</a>
        <a href="/tools" style="padding:5px 10px;border-radius:7px;border:1px solid {palette['border']};color:{palette['ink']};text-decoration:none;font-size:13px;font-weight:600;">{'工具面板' if is_zh else 'Tools'}</a>
        <a href="/marimo/diffusion/{q_nav}" style="padding:5px 10px;border-radius:7px;border:1px solid {palette['border']};color:{palette['accent']};text-decoration:none;font-size:13px;font-weight:600;">{'切换：扩散与量化实验室' if is_zh else 'Switch: Diffusion & Quant Lab'}</a>
      </div>
      <span style="font-size:12px;font-weight:700;color:{palette['ok']};">0 CU · {'本地只读仿真' if is_zh else 'LOCAL READ-ONLY SIM'}</span>
    </nav>
    """

    header_md = mo.md(
        f"""
        # {'LoRA 与 GPU 显存交互实验室' if is_zh else 'LoRA & GPU VRAM Interactive Lab'} (`0 CU · Local Simulation`)

        {'直接复用工作台统一计算引擎：精确整数模型参数、异构 7-模块 LoRA / rsLoRA、FP32 16 B/param 全量微调、FP8 硬件门控与 GiB ($2^{30}$) 未取整 6 态适配评估。' if is_zh else 'Powered directly by the unified workbench math engine: exact integer model parameters, heterogeneous 7-module LoRA / rsLoRA, native FP32 16 B/param full fine-tuning, FP8 hardware gating, and unrounded GiB ($2^{30}$) 6-state fit assessment.'}
        """
    )

    preset_options = {v["label"]: k for k, v in MODEL_CATALOG_PRESETS.items()}
    preset_by_code = {k: v["label"] for k, v in MODEL_CATALOG_PRESETS.items()}
    quant_options = ["nf4", "q4_k_m", "int8", "fp8", "bf16", "fp16", "fp32"]

    model_preset = mo.ui.dropdown(
        options=preset_options,
        value=preset_by_code[parsed_qp["preset_code"]],
        label="Base Model Preset",
    )
    quant_mode = mo.ui.dropdown(
        options=quant_options,
        value=parsed_qp["quant"],
        label="Weight Precision",
    )
    train_mode = mo.ui.dropdown(
        options=["lora", "inference", "full"],
        value=parsed_qp["mode"],
        label="Workload Mode",
    )
    rs_lora = mo.ui.checkbox(value=parsed_qp["rs_lora"], label="rsLoRA (α / √r)")
    target_modules_ui = mo.ui.multiselect(
        options=ALL_LORA_MODULES,
        value=parsed_qp["target_modules"],
        label="Target Modules (7 Linear Projections)",
    )
    lora_rank = mo.ui.slider(
        start=1,
        stop=512,
        step=1,
        value=parsed_qp["rank"],
        label="LoRA Rank (r)",
    )
    lora_alpha = mo.ui.number(
        start=0.5,
        stop=4096.0,
        step=0.5,
        value=parsed_qp["alpha"],
        label="LoRA Alpha (α)",
    )
    seq_len = mo.ui.slider(
        start=128,
        stop=131072,
        step=128,
        value=parsed_qp["seq_len"],
        label="Sequence Length",
    )
    batch_size = mo.ui.slider(
        start=1,
        stop=256,
        step=1,
        value=parsed_qp["batch_size"],
        label="Micro Batch Size",
    )

    mo.vstack(
        [
            mo.Html(nav_html),
            header_md,
            mo.hstack([model_preset, quant_mode, train_mode], justify="start"),
            mo.hstack([target_modules_ui, rs_lora], justify="start"),
            mo.hstack([lora_rank, lora_alpha, seq_len, batch_size], justify="start"),
        ]
    )
    return (
        batch_size,
        is_zh,
        lora_alpha,
        lora_rank,
        model_preset,
        palette,
        quant_mode,
        rs_lora,
        seq_len,
        target_modules_ui,
        train_mode,
    )


@app.cell
def _(
    batch_size,
    evaluate_lora_vram_lab,
    html_lib,
    is_zh,
    lora_alpha,
    lora_rank,
    mo,
    model_preset,
    palette,
    parsed_qp,
    quant_mode,
    rs_lora,
    seq_len,
    target_modules_ui,
    train_mode,
):
    sel_modules = list(target_modules_ui.value) if target_modules_ui.value else [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ]
    res = evaluate_lora_vram_lab(
        preset_code=model_preset.value,
        quant=quant_mode.value,
        mode=train_mode.value,
        target_modules=sel_modules,
        rank=int(lora_rank.value),
        alpha=float(lora_alpha.value),
        rs_lora=bool(rs_lora.value),
        seq_len=int(seq_len.value),
        batch_size=int(batch_size.value),
        use_cache=bool(parsed_qp.get("use_cache", True)),
    )

    spec = res["spec"]
    lora = res["lora"]
    vram = res["vram"]
    q_key = quant_mode.value
    m_key = train_mode.value

    total_gib = vram["total_gib"]
    rec_label = vram["recommended_gpu"] or "None"
    trainable_params = lora["trainable_params"]
    ratio_total_pct = lora["pct_of_total_model"] or 0.0
    ratio_target_pct = lora["pct_of_target_layers"]
    adapter_mib = lora["adapter_bf16_mib"]
    scaling = lora["scaling_factor"]

    status_color_map = {
        "fits": palette["ok"],
        "measured": palette["ok"],
        "tight": palette["warn"],
        "uncertain": palette["uncertain"],
        "insufficient": palette["danger"],
        "unsupported": palette["danger"],
    }

    max_vram = 96.0
    rows_html = []
    for entry in vram["gpu_compat"]:
        gid = entry["id"]
        usable = float(entry["usable_vram_gib"])
        rate = float(entry["rate_per_hour"])
        tflops = entry["tflops_fp16"]
        st = entry["status"]
        headroom = float(entry["headroom_gb"])
        note = entry.get("note") or ""
        color = status_color_map.get(st, palette["danger"])
        tf_str = "—" if tflops is None else f"{tflops:.0f} TF"
        cap_pct = min(100.0, (usable / max_vram) * 100.0)
        fill_pct = min(cap_pct, (total_gib / max_vram) * 100.0)
        if st == "unsupported":
            tag = f"UNSUPPORTED ({note})" if note else "UNSUPPORTED"
        elif st == "fits":
            tag = f"FITS (+{headroom:.2f} GiB)"
        elif st == "tight":
            tag = f"TIGHT (+{headroom:.2f} GiB)"
        elif st == "uncertain":
            tag = f"UNCERTAIN ({headroom:.2f} GiB)"
        else:
            tag = f"INSUFFICIENT ({headroom:.2f} GiB)"
        rows_html.append(
            f"""
            <div style="display:grid;grid-template-columns:minmax(108px,130px) 1fr minmax(180px,260px);gap:10px;align-items:center;padding:6px 0;border-bottom:1px solid {palette['border']};">
              <div style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px;font-weight:700;color:{palette['ink']};">
                {html_lib.escape(gid)} <span style="color:{palette['muted']};font-weight:500;">({usable:.1f} GiB)</span>
              </div>
              <div style="position:relative;height:18px;border-radius:6px;background:{palette['surface_alt']};border:1px solid {palette['border']};overflow:hidden;" role="img" aria-label="{html_lib.escape(gid)} {total_gib:.2f} of {usable:.1f} GiB {html_lib.escape(st)}">
                <div style="position:absolute;left:0;top:0;bottom:0;width:{cap_pct:.1f}%;border-right:2px dashed {palette['muted']};opacity:0.45;"></div>
                <div style="position:absolute;left:0;top:0;bottom:0;width:{fill_pct:.1f}%;background:{color};opacity:0.9;border-radius:5px;"></div>
              </div>
              <div style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;font-weight:600;color:{color};text-align:right;">
                {html_lib.escape(tag)} · {html_lib.escape(tf_str)} · {rate:.2f} CU/h
              </div>
            </div>
            """
        )

    card_html = f"""
    <section aria-label="GPU VRAM Compatibility Summary" style="background:{palette['surface']};border:1px solid {palette['border']};border-radius:12px;padding:16px;color:{palette['ink']};">
      <div style="display:flex;flex-wrap:wrap;gap:14px;align-items:baseline;font-size:14px;font-weight:600;margin-bottom:12px;">
        <span>Peak VRAM: <strong style="color:{palette['info']};font-variant-numeric:tabular-nums;">{total_gib:.4f} GiB</strong></span>
        <span>Recommended: <strong style="color:{palette['ok']};">{html_lib.escape(rec_label)}</strong></span>
        <span>LoRA Trainable: <strong style="color:{palette['accent']};font-variant-numeric:tabular-nums;">{trainable_params:,}</strong>
          <span style="color:{palette['muted']};font-weight:500;">({ratio_total_pct:.4f}% model / {ratio_target_pct:.4f}% targets, {adapter_mib:.2f} MiB, s(r)={scaling:.4f})</span>
        </span>
      </div>
      <div style="font-size:12px;color:{palette['muted']};margin-bottom:8px;">
        Model: <code>{html_lib.escape(spec['model_id'])}</code> ({spec['total_model_params']:,} params) · Modules ({len(res['modules'])}): <code>{html_lib.escape(', '.join(res['modules']))}</code>
      </div>
      <div>{''.join(rows_html)}</div>
    </section>
    """

    kv_note = (
        f"Exact GQA KV ({vram['kv_cache_bytes']:,} B = {vram['kv_cache_gib']:.6f} GiB)"
        if m_key == "inference"
        else (vram["training_kv_disabled_note"] or "use_cache=False -> KV = 0.00 GiB")
    )
    grad_note = (
        "Exact adapter FP32 gradients (`4 B × trainable_params / 2³⁰`)"
        if m_key == "lora"
        else (
            "Native FP32 full gradients (`4 B/param`, 16 B/param total state)"
            if (m_key == "full" and q_key == "fp32")
            else ("Mixed-precision full gradients (`2 B/param`)" if m_key == "full" else "Inference only (`0`)")
        )
    )
    opt_note = (
        "Exact adapter AdamW moments (`8 B × trainable_params / 2³⁰`)"
        if m_key == "lora"
        else (
            "Native FP32 AdamW moments (`8 B/param`, no duplicate master)"
            if (m_key == "full" and q_key == "fp32")
            else ("FP32 master + AdamW moments (`12 B/param`)" if m_key == "full" else "Inference only (`0`)")
        )
    )

    breakdown_md = mo.md(
        f"""
        | {'组件' if is_zh else 'Component'} | {'显存 (GiB)' if is_zh else 'Memory (GiB)'} | {'公式与证据说明' if is_zh else 'Formula & Evidence Note'} |
        |---|---:|---|
        | Base Weights (`{q_key.upper()}`) | **{vram['weights_gib']:.4f}** | `total_model_params ({spec['total_model_params']:,}) × b / 2³⁰` (`{vram['weights_evidence']}`) |
        | KV Cache (`seq={seq_len.value}`, `bs={batch_size.value}`) | **{vram['kv_cache_gib']:.6f}** | {kv_note} |
        | Gradients (`{m_key}`) | **{vram['gradients_gib']:.4f}** | {grad_note} |
        | Optimizer States (AdamW) | **{vram['optimizer_gib']:.4f}** | {opt_note} |
        | Activations & Workspace | **{vram['activations_gib']:.4f}** | Attention activations & CUDA workspace (`> 0` even when KV=0) |
        | **Total Estimated VRAM** | **{total_gib:.4f} GiB** | **Recommended GPU: `{rec_label}`** |
        """
    )
    mo.vstack([mo.Html(card_html), breakdown_md])
    return


@app.cell
def _(lora_alpha, lora_rank, math, mo, rs_lora):
    r_val = int(lora_rank.value)
    a_val = float(lora_alpha.value)
    s_val = a_val / math.sqrt(r_val) if rs_lora.value else a_val / max(r_val, 1)
    formula = f"\\frac{{{a_val:g}}}{{\\sqrt{{{r_val}}}}}" if rs_lora.value else f"\\frac{{{a_val:g}}}{{{r_val}}}"
    mo.md(
        f"""
        ### Heterogeneous LoRA / rsLoRA Update

        $$P_{{\\text{{lora}}}} = \\sum_{{l=1}}^{{L}} \\sum_{{m \\in \\mathcal{{M}}_l}} r_{{lm}} (d_{{\\text{{in}},lm}} + d_{{\\text{{out}},lm}}), \\qquad W' = W_0 + {formula} \\cdot (B A)$$

        - Effective scaling factor $s(r) = \\mathbf{{{s_val:.4f}}}$.
        - Dual denominators always reported: **trainable / total model params** and **trainable / target layer params**.
        """
    )
    return


if __name__ == "__main__":
    app.run()
