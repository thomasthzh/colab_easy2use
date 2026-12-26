import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="0-CU Diffusion & Quantization Lab — colab_easy2use",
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
        compute_diffusion_spec,
        compute_diffusion_vram_gib,
        round_half_up_int,
        simulate_outlier_quantization,
    )

    SUPPORTED_QUANT_FORMATS = ("fp16", "int8", "nf4", "int4")

    FAMILY_DEFAULTS = {
        "sdxl": {"width": 1024, "height": 1024, "frames": 1},
        "flux": {"width": 1024, "height": 1024, "frames": 1},
        "video": {"width": 1024, "height": 576, "frames": 97},
        "wan21": {"width": 1024, "height": 576, "frames": 97},
    }

    def parse_diffusion_query_params(qp):
        def _qp_str(key: str, default: str = "") -> str:
            raw = qp.get(key)
            if isinstance(raw, list):
                raw = raw[0] if raw else default
            return str(raw).strip() if raw is not None else default

        def _qp_int(key: str, default: int, lo: int, hi: int) -> int:
            raw = _qp_str(key)
            if not raw:
                return default
            try:
                val = int(round(float(raw)))
            except ValueError:
                return default
            return max(lo, min(hi, val))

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

        def _qp_bool_opt(key: str):
            raw = _qp_str(key).lower()
            if raw in {"1", "true", "yes", "on"}:
                return True
            if raw in {"0", "false", "no", "off"}:
                return False
            return None

        raw_fam = _qp_str("diffusion_family", _qp_str("family", _qp_str("model"))).lower()
        fam_code = "sdxl"
        if "wan" in raw_fam:
            fam_code = "wan21"
        elif "video" in raw_fam or "ltx" in raw_fam or "hunyuan" in raw_fam:
            fam_code = "video"
        elif "flux" in raw_fam:
            fam_code = "flux"

        defaults = FAMILY_DEFAULTS[fam_code]
        width = _qp_int("width", defaults["width"], 64, 4096)
        height = _qp_int("height", defaults["height"], 64, 4096)
        frames = _qp_int("frames", defaults["frames"], 1, 256)

        raw_steps = _qp_str("steps")
        distilled_opt = _qp_bool_opt("distilled")
        if distilled_opt is None:
            distilled = raw_steps == "1"
        else:
            distilled = distilled_opt

        if distilled:
            steps = 1
            cfg = 1.0
        else:
            # Default non-distilled diffusion steps = 20 (AL-P1-03), preserve float CFG precision (e.g. 3.7).
            steps = _qp_int("steps", 20, 4, 60)
            cfg = _qp_float("cfg", 7.0, 1.0, 16.0)

        raw_quant = _qp_str("quant", "nf4").lower()
        unsupported_quant = None
        if raw_quant in SUPPORTED_QUANT_FORMATS:
            quant_code = raw_quant
        else:
            unsupported_quant = raw_quant if raw_quant else None
            quant_code = "nf4"

        outliers_opt = _qp_bool_opt("outliers")
        inject_outliers = True if outliers_opt is None else outliers_opt

        raw_theme = _qp_str("ui_theme", "light").lower()
        ui_theme = "dark" if raw_theme == "dark" else "light"
        raw_lang = _qp_str("ui_lang", "en").lower()
        ui_lang = "zh" if raw_lang.startswith("zh") else "en"

        return {
            "family": fam_code,
            "width": width,
            "height": height,
            "frames": frames,
            "steps": steps,
            "cfg": cfg,
            "distilled": distilled,
            "quant": quant_code,
            "unsupported_quant": unsupported_quant,
            "outliers": inject_outliers,
            "ui_theme": ui_theme,
            "ui_lang": ui_lang,
        }

    def evaluate_diffusion_and_quant_lab(
        *,
        family: str,
        width: int,
        height: int,
        frames: int,
        steps: int,
        cfg: float,
        distilled: bool,
        quant: str,
        inject_outliers: bool,
    ) -> dict:
        diff_res = compute_diffusion_spec(
            family=family,
            width=int(width),
            height=int(height),
            frames=int(frames),
            steps=int(steps),
            cfg=float(cfg),
            is_distilled=bool(distilled),
        )
        quant_res = simulate_outlier_quantization(
            method=quant,
            inject_outliers=bool(inject_outliers),
        )
        return {"diffusion": diff_res, "quant": quant_res}

    return (
        FAMILY_DEFAULTS,
        SUPPORTED_QUANT_FORMATS,
        compute_diffusion_spec,
        compute_diffusion_vram_gib,
        evaluate_diffusion_and_quant_lab,
        html_lib,
        math,
        mo,
        parse_diffusion_query_params,
        round_half_up_int,
        simulate_outlier_quantization,
    )


@app.cell
def _(html_lib, mo, parse_diffusion_query_params):
    parsed_qp = parse_diffusion_query_params(mo.query_params())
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
            "curve": "#38BDF8",
            "ok": "#22C55E",
            "warn": "#F59E0B",
            "danger": "#EF4444",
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
            "curve": "#0369A1",
            "ok": "#137333",
            "warn": "#B53808",
            "danger": "#B91C1C",
        }
    )

    q_nav = f"?ui_theme={ui_theme}&ui_lang={ui_lang}"
    nav_html = f"""
    <nav aria-label="Workbench navigation" style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;padding:10px 14px;border-radius:10px;border:1px solid {palette['border']};background:{palette['surface']};color:{palette['ink']};margin-bottom:10px;">
      <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
        <a href="/" style="padding:5px 10px;border-radius:7px;border:1px solid {palette['border']};color:{palette['ink']};text-decoration:none;font-size:13px;font-weight:600;">← {'返回工作台' if is_zh else 'Workbench'}</a>
        <a href="/tools" style="padding:5px 10px;border-radius:7px;border:1px solid {palette['border']};color:{palette['ink']};text-decoration:none;font-size:13px;font-weight:600;">{'工具面板' if is_zh else 'Tools'}</a>
        <a href="/marimo/lora/{q_nav}" style="padding:5px 10px;border-radius:7px;border:1px solid {palette['border']};color:{palette['accent']};text-decoration:none;font-size:13px;font-weight:600;">{'切换：LoRA 与显存实验室' if is_zh else 'Switch: LoRA & VRAM Lab'}</a>
      </div>
      <span style="font-size:12px;font-weight:700;color:{palette['ok']};">0 CU · {'本地只读仿真' if is_zh else 'LOCAL READ-ONLY SIM'}</span>
    </nav>
    """

    header_md = mo.md(
        f"""
        # {'扩散去噪与权重量化实验室' if is_zh else 'Diffusion Denoising & Weight Quantization Lab'} (`0 CU · Local Simulation`)

        {'复用工作台统一计算引擎：VP Log-SNR 曲线、像素面积缩放 `px=(W×H)/1,048,576`、Wan2.1 3D VAE 时间压缩（97f → `lf=25`）、FLUX `CFG≤1` 显存折减（`25.6 GiB`）与 1% 离群值半入（`floor(x+0.5)`）量化对比。' if is_zh else 'Powered by the unified workbench math engine: VP log-SNR curves, pixel-area latency scaling `px=(W×H)/1,048,576`, Wan2.1 3D VAE temporal latent (`97f → lf=25`), FLUX `CFG≤1` VRAM (`25.6 GiB`), and 1% outlier half-up (`floor(x+0.5)`) quantization.'}
        """
    )

    family_options = {
        "SDXL 4ch (Image, FP16)": "sdxl",
        "FLUX 16ch (Image, BF16)": "flux",
        "Video 16ch (3D VAE 4× Temporal)": "video",
        "Wan2.1 16ch (Video 3D VAE 4× Temporal)": "wan21",
    }
    family_by_code = {v: k for k, v in family_options.items()}

    quant_options = {
        "FP16 (IEEE 754 binary16)": "fp16",
        "INT8 (8-bit symmetric uniform, 255 levels)": "int8",
        "NF4 (4-bit QLoRA NormalFloat, block-64)": "nf4",
        "INT4 (4-bit symmetric uniform, 15 levels -7..+7)": "int4",
    }
    quant_by_code = {v: k for k, v in quant_options.items()}

    family_select = mo.ui.dropdown(
        options=family_options,
        value=family_by_code[parsed_qp["family"]],
        label="Model Family",
    )
    width_input = mo.ui.number(
        start=64, stop=4096, step=64, value=parsed_qp["width"], label="Width (px)"
    )
    height_input = mo.ui.number(
        start=64, stop=4096, step=64, value=parsed_qp["height"], label="Height (px)"
    )
    frames_input = mo.ui.number(
        start=1, stop=256, step=1, value=parsed_qp["frames"], label="Frames (Video)"
    )
    steps_slider = mo.ui.slider(
        start=4,
        stop=60,
        step=1,
        value=20 if parsed_qp["distilled"] else parsed_qp["steps"],
        label="Regular Steps (4..60)",
    )
    distilled_nfe1 = mo.ui.checkbox(
        value=parsed_qp["distilled"], label="Distilled Preset (NFE=1, Steps=1, CFG=1.0)"
    )
    cfg_input = mo.ui.number(
        start=1.0,
        stop=16.0,
        step=0.1,
        value=parsed_qp["cfg"],
        label="CFG Scale (1.0..16.0)",
    )
    quant_format = mo.ui.dropdown(
        options=quant_options,
        value=quant_by_code[parsed_qp["quant"]],
        label="Quantization Format",
    )
    inject_outliers = mo.ui.checkbox(
        value=parsed_qp["outliers"],
        label="Inject 1% Outliers (10× 64.0 in 1,024 weights)",
    )

    unsupported_banner = []
    if parsed_qp["unsupported_quant"]:
        uq = html_lib.escape(parsed_qp["unsupported_quant"])
        unsupported_banner.append(
            mo.Html(
                f'<div role="status" style="padding:10px 14px;border-radius:8px;border:1px solid {palette["warn"]};background:{palette["surface"]};color:{palette["warn"]};font-size:13px;">'
                f'Requested quantization format <code>{uq}</code> is outside the 4-format scalar explorer (<code>fp16</code>/<code>int8</code>/<code>nf4</code>/<code>int4</code>); displaying <code>nf4</code>.'
                f"</div>"
            )
        )

    mo.vstack(
        [
            mo.Html(nav_html),
            header_md,
            *unsupported_banner,
            mo.hstack([family_select, width_input, height_input, frames_input], justify="start"),
            mo.hstack([steps_slider, distilled_nfe1, cfg_input], justify="start"),
            mo.hstack([quant_format, inject_outliers], justify="start"),
        ]
    )
    return (
        cfg_input,
        distilled_nfe1,
        family_select,
        frames_input,
        height_input,
        inject_outliers,
        is_zh,
        palette,
        quant_format,
        steps_slider,
        width_input,
    )


@app.cell
def _(
    cfg_input,
    distilled_nfe1,
    evaluate_diffusion_and_quant_lab,
    family_select,
    frames_input,
    height_input,
    html_lib,
    inject_outliers,
    is_zh,
    mo,
    palette,
    quant_format,
    steps_slider,
    width_input,
):
    is_distilled = bool(distilled_nfe1.value)
    eff_steps = 1 if is_distilled else int(steps_slider.value)
    eff_cfg = 1.0 if is_distilled else float(cfg_input.value)
    eff_fam = family_select.value

    eval_out = evaluate_diffusion_and_quant_lab(
        family=eff_fam,
        width=int(width_input.value),
        height=int(height_input.value),
        frames=int(frames_input.value),
        steps=eff_steps,
        cfg=eff_cfg,
        distilled=is_distilled,
        quant=quant_format.value,
        inject_outliers=bool(inject_outliers.value),
    )
    diff = eval_out["diffusion"]
    qres = eval_out["quant"]

    svg_w, svg_h = 600, 190
    pad_l, pad_r, pad_t, pad_b = 54, 20, 22, 32
    plot_w = svg_w - pad_l - pad_r
    plot_h = svg_h - pad_t - pad_b
    y_zero = pad_t + plot_h * 0.5

    pts = []
    traj = diff["trajectory"]
    max_step = max(1, diff["steps"])
    for pt in traj:
        x = pad_l + (pt["step"] / float(max_step)) * plot_w
        y = (pad_t + plot_h) - ((pt["clamped_snr_db"] + 40.0) / 80.0) * plot_h
        pts.append(f"{x:.1f},{y:.1f}")
    polyline = " ".join(pts)

    svg_title = f"VP Log-SNR Denoising Schedule for {diff['raw_family'].upper()} ({diff['steps']} steps, {diff['total_nfe']} NFE)"
    svg_desc = (
        f"Cosine variance-preserving log-SNR trajectory clamped to -40..+40 dB over {diff['steps']} steps, "
        f"latent shape {diff['latent_shape_text']}, required VRAM {diff['required_vram_gib']:.1f} GiB."
    )

    svg_curve = f"""
    <section style="background:{palette['surface']};border:1px solid {palette['border']};border-radius:12px;padding:16px;color:{palette['ink']};">
      <div style="font-size:13px;font-weight:600;margin-bottom:8px;display:flex;flex-wrap:wrap;gap:10px;">
        <span>KNOWN-TARGET SCHEDULE · 0 CU</span>
        <span>Latent <code>{html_lib.escape(diff['latent_shape_text'])}</code></span>
        <span>Pixel Scale <code>px={diff['pixel_area_factor']:.4f}</code></span>
        <span>Total NFE <code>{diff['total_nfe']}</code> (CFG {diff['cfg']:.2f})</span>
        <span>Required VRAM <strong style="color:{palette['accent']};">{diff['required_vram_gib']:.1f} GiB</strong></span>
      </div>
      <svg width="100%" viewBox="0 0 {svg_w} {svg_h}" role="img" aria-labelledby="snr-title snr-desc" xmlns="http://www.w3.org/2000/svg">
        <title id="snr-title">{html_lib.escape(svg_title)}</title>
        <desc id="snr-desc">{html_lib.escape(svg_desc)}</desc>
        <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="{palette['border']}" stroke-width="1.2"/>
        <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{svg_w - pad_r}" y2="{pad_t + plot_h}" stroke="{palette['border']}" stroke-width="1.2"/>
        <line x1="{pad_l}" y1="{y_zero:.1f}" x2="{svg_w - pad_r}" y2="{y_zero:.1f}" stroke="{palette['muted']}" stroke-width="1" stroke-dasharray="4 4" opacity="0.7"/>
        <polyline fill="none" stroke="{palette['curve']}" stroke-width="2.5" points="{polyline}"/>
        <text x="6" y="{pad_t + 4}" fill="{palette['muted']}" font-size="11" font-family="monospace">+40 dB</text>
        <text x="14" y="{y_zero + 4:.1f}" fill="{palette['muted']}" font-size="11" font-family="monospace">0 dB</text>
        <text x="6" y="{pad_t + plot_h}" fill="{palette['muted']}" font-size="11" font-family="monospace">-40 dB</text>
        <text x="{pad_l}" y="{svg_h - 8}" fill="{palette['muted']}" font-size="11" font-family="monospace">Step 0 (-∞ dB)</text>
        <text x="{svg_w - pad_r - 110}" y="{svg_h - 8}" fill="{palette['muted']}" font-size="11" font-family="monospace">Step {diff['steps']} (+∞ dB)</text>
      </svg>
    </section>
    """

    rows = []
    for gq in diff["gpu_quotes"]:
        gid = gq["id"]
        usable = gq["usable_gib"]
        st = gq["status"]
        if st == "unsupported":
            gate_txt = "UNSUPPORTED (sm_75 no BF16)"
            lat_txt = "—"
            cost_item = "—"
            cost_100 = "—"
        elif st == "insufficient":
            gate_txt = f"INSUFFICIENT (needs {diff['required_vram_gib']:.1f} GiB)"
            lat_txt = "—"
            cost_item = "—"
            cost_100 = "—"
        else:
            gate_txt = "FITS" if st == "fits" else "TIGHT"
            lat_txt = f"{gq['est_seconds']:.2f} s"
            cost_item = f"**{gq['formatted_per_item']}**"
            cost_100 = gq["formatted_per_100"]
        rows.append(f"| {gid} ({usable:.1f} GiB) | {gate_txt} | {lat_txt} | {cost_item} | {cost_100} |")

    table_md = mo.md(
        f"""
        ### {'显存门控算力报价' if is_zh else 'VRAM-Gated Quoting'} (`{diff['raw_family'].upper()}` · {diff['width']}×{diff['height']} · {diff['frames']}f · {diff['required_vram_gib']:.1f} GiB · {diff['steps']} steps · {diff['total_nfe']} NFE)

        | Colab GPU | VRAM Gate | Est. Latency | Cost / Item | Cost / 100 |
        |---|---|---:|---:|---:|
        """
        + "\n".join(rows)
    )

    quant_md = mo.md(
        f"""
        ### 1,024-Weight Quantization Explorer (`{qres['method'].upper()}`)

        - **Outliers**: `{"10 × 64.0 (1%)" if qres['inject_outliers'] else "0 (clean [-1, 1])"}`
        - **Clean-960 MSE**: **`{qres['clean_960_mse']:.6f}`** (RMSE **`{qres['clean_960_rmse']:.6f}`**)
        - **Rounding Parity**: Half-up integer quantization (`math.floor(x + 0.5)`) matching JS `Math.round()` cleanly with zero numpy/torch dependency.
        - **Heuristic footprint note**: QLoRA `NF4` double-quantization averages `~0.540 B/param` (`heuristic`); uniform `INT8` collapses clean weights to `5` levels `[-2..2]` when `1%` outliers at `64.0` are present, while `block-64 NF4` isolates the outlier block.
        """
    )

    mo.vstack([mo.Html(svg_curve), table_md, quant_md])
    return


if __name__ == "__main__":
    app.run()
