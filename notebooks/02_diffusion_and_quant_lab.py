import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium", app_title="0-CU Diffusion & Quantization Lab — colab_easy2use")


@app.cell
def _():
    import math
    import struct
    import marimo as mo
    return math, mo, struct


@app.cell
def _(mo):
    mo.md(
        """
        # Diffusion Denoising & Weight Quantization Lab (`0 CU · Local Simulation`)

        Build visual intuition for **diffusion noise schedules**, **classifier-free guidance (CFG)**,
        and **Gaussian neural-network weight quantization** (`FP16`, `INT8`, `NF4` NormalFloat codebook,
        `INT4`, and `INT2`) completely offline with zero Colab Compute Units spent.
        """
    )
    return


@app.cell
def _(mo):
    steps_slider = mo.ui.slider(start=8, stop=60, step=2, value=24, label="Denoising Steps")
    cfg_slider = mo.ui.slider(start=1.0, stop=15.0, step=0.5, value=7.0, label="CFG Guidance Scale")
    resolution_select = mo.ui.dropdown(
        options={"512 × 512 (SD 1.5)": 512, "1024 × 1024 (SDXL Reference)": 1024, "1536 × 1536 (High-Res)": 1536},
        value="1024 × 1024 (SDXL Reference)",
        label="Target Resolution",
    )
    schedule_select = mo.ui.dropdown(
        options=["cosine", "linear", "flow_match"],
        value="cosine",
        label="Noise Schedule",
    )
    quant_format = mo.ui.dropdown(
        options={
            "FP16 (IEEE 754 binary16)": "fp16",
            "INT8 (8-bit symmetric uniform, 255 levels)": "int8",
            "NF4 (4-bit QLoRA NormalFloat, 16 levels)": "nf4",
            "INT4 (4-bit symmetric uniform, 15 levels -7..+7)": "int4",
            "INT2 (2-bit symmetric uniform, 3 levels -1..+1)": "int2",
        },
        value="NF4 (4-bit QLoRA NormalFloat, 16 levels)",
        label="Quantization Format",
    )
    batch_images = mo.ui.slider(start=10, stop=500, step=10, value=100, label="Batch Render Count")

    mo.vstack(
        [
            mo.hstack([steps_slider, cfg_slider, schedule_select], justify="start"),
            mo.hstack([resolution_select, batch_images, quant_format], justify="start"),
        ]
    )
    return (
        batch_images,
        cfg_slider,
        quant_format,
        resolution_select,
        schedule_select,
        steps_slider,
    )


@app.cell
def _(batch_images, cfg_slider, math, mo, resolution_select, schedule_select, steps_slider):
    steps = steps_slider.value
    cfg = cfg_slider.value
    res = resolution_select.value
    sched = schedule_select.value
    count = batch_images.value

    # Compute signal retention alpha_bar(t) across denoising trajectory t in [0, 1]
    points = []
    width, height = 560, 170
    for i in range(steps + 1):
        t = i / max(steps, 1)  # t=0 clean image -> t=1 pure noise
        if sched == "cosine":
            alpha_bar = math.cos(((t + 0.008) / 1.008) * math.pi / 2.0) ** 2
        elif sched == "linear":
            alpha_bar = max(0.001, math.exp(-5.0 * (0.1 * t + 0.9 * t * t)))
        else:  # rectified flow / flow_match linear interpolation in velocity space
            alpha_bar = (1.0 - t) ** 2
        x = 40 + t * (width - 60)
        y = (height - 24) - alpha_bar * (height - 44)
        points.append(f"{x:.1f},{y:.1f}")

    polyline = " ".join(points)

    # Reference benchmark: ComfyUI SDXL 1024x1024, 24 steps, Euler sampler (single image, steady-state)
    px_factor = (res / 1024.0) ** 2
    step_factor = steps / 24.0
    gpu_speed_sec_per_img = [
        ("T4 (16GB)", 32.0 * px_factor * step_factor, 1.10),
        ("L4 (24GB)", 16.0 * px_factor * step_factor, 1.60),
        ("A100 (40GB)", 5.5 * px_factor * step_factor, 7.50),
        ("G4 (96GB)", 4.0 * px_factor * step_factor, 10.00),
    ]

    cfg_note = (
        "Under-guided (creative/loose prompt adherence)"
        if cfg < 4.0
        else ("Balanced fidelity & diversity" if cfg <= 9.0 else "High CFG (risk of oversaturation/artifacts)")
    )

    svg_curve = f"""
    <div style="background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:16px;color:#e2e8f0">
      <div style="font-size:14px;font-weight:600;margin-bottom:8px">
        Diffusion Signal Retention Curve <code>ᾱ(t)</code> — Schedule: <span style="color:#38bdf8">{sched}</span>
        &nbsp;|&nbsp; CFG {cfg:.1f}: <span style="color:#fbbf24">{cfg_note}</span>
      </div>
      <svg width="100%" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">
        <line x1="40" y1="{height - 24}" x2="{width - 15}" y2="{height - 24}" stroke="#334155" stroke-width="1"/>
        <line x1="40" y1="20" x2="40" y2="{height - 24}" stroke="#334155" stroke-width="1"/>
        <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{polyline}"/>
        <text x="44" y="16" fill="#94a3b8" font-size="11" font-family="monospace">ᾱ=1.0 (Clean Signal)</text>
        <text x="{width - 140}" y="{height - 8}" fill="#94a3b8" font-size="11" font-family="monospace">t → 1.0 (Pure Noise)</text>
      </svg>
    </div>
    """

    rows = []
    for name, sec_per_img, rate in gpu_speed_sec_per_img:
        total_min = (sec_per_img * count) / 60.0
        cu_cost = (total_min / 60.0) * rate
        rows.append(f"| {name} | {sec_per_img:.1f} s/img | {total_min:.1f} min | **{cu_cost:.2f} CU** |")

    table_md = mo.md(
        f"""
        ### ComfyUI Reference Workload Simulator ({count} images @ {res}×{res}, {steps} steps)

        *Reference baseline: SDXL 1024×1024, 24-step Euler sampler (steady-state latency; excludes model download/warmup).*

        | Colab GPU | Est. Latency | Total Time | Est. CU Cost |
        |---|---:|---:|---:|
        """
        + "\n".join(rows)
    )
    mo.vstack([mo.Html(svg_curve), table_md])
    return


@app.cell
def _(math, mo, quant_format, struct):
    fmt = quant_format.value

    # Official 16-level NF4 NormalFloat codebook (Dettmers et al., QLoRA)
    nf4_codebook = (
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

    # Deterministic Gaussian weight sample N(0, 1) via Box-Muller grid
    samples = []
    for k in range(1, 256):
        u1 = k / 256.0
        u2 = ((k * 37) % 255 + 0.5) / 256.0
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        samples.append(z)
    absmax = max(abs(w) for w in samples) or 1.0

    def quantize_value(w: float) -> float:
        if fmt == "fp16":
            # Exact IEEE 754 binary16 round-to-nearest-even with saturation to +/-65504.0
            clamped = max(-65504.0, min(65504.0, w))
            return struct.unpack("!e", struct.pack("!e", clamped))[0]
        if fmt == "nf4":
            norm = w / absmax
            nearest = min(nf4_codebook, key=lambda c: abs(c - norm))
            return nearest * absmax
        qmax_map = {"int8": 127, "int4": 7, "int2": 1}
        qmax = qmax_map[fmt]
        step = absmax / float(qmax)
        q_int = max(-qmax, min(qmax, round(w / step)))
        return q_int * step

    sq_err = sum((w - quantize_value(w)) ** 2 for w in samples)
    rmse = math.sqrt(sq_err / len(samples))

    meta = {
        "fp16": (16, "2.0×", "Exact IEEE 754 binary16 (1 sign, 5 exponent, 10 mantissa bits, ±65504 range)"),
        "int8": (8, "4.0×", "Symmetric uniform 8-bit integer grid (255 levels, -127..+127)"),
        "nf4": (4, "8.0×", "Non-uniform 16-level NormalFloat codebook denser near 0 where Gaussian weights cluster"),
        "int4": (4, "8.0×", "Symmetric uniform 4-bit integer grid (15 levels, -7..+7; higher Gaussian error than NF4)"),
        "int2": (2, "16.0×", "Symmetric uniform 2-bit ternary grid (3 levels, -1, 0, +1; severe distortion without QAT)"),
    }
    bits, compression, description = meta[fmt]

    mo.md(
        f"""
        ### Gaussian Weight Quantization Explorer (`{fmt.upper()}` · `{bits}-bit`)

        - **Method**: {description}
        - **Nominal Compression vs FP32**: **`{compression}`** (before blockwise scale overhead; QLoRA NF4 with double quantization averages ~0.58 B/param)
        - **RMSE on 255 synthetic $\\mathcal{{N}}(0, 1)$ weights**: **`{rmse:.6f}`**
        - **Compare `NF4` (16 levels) vs `INT4` (15 symmetric levels `-7..+7`)**: Both pack into 4 bits per weight, yet `NF4` places more quantization bins near zero where pretrained Transformer weights concentrate, yielding noticeably lower RMSE.
        """
    )
    return


if __name__ == "__main__":
    app.run()
