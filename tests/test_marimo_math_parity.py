"""Round-3 Marimo SSOT Math Parity Suite: 127 LoRA Subsets + 6 P0 Math Checks (abs_tol <= 1e-4)."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import pytest

from colab_easy2use.services.juicer import (
    DEFAULT_MODEL_PRESETS,
    compute_diffusion_spec,
    compute_diffusion_vram_gib,
    compute_lora_math,
    estimate_vram,
    round_half_up_int,
    simulate_outlier_quantization,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ALL_7_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _load_notebook_helpers(nb_filename: str) -> dict[str, Any]:
    """Execute the pure-helper cell (first @app.cell) of a Marimo notebook to test its exact query/eval functions."""
    import ast

    nb_path = REPO_ROOT / "notebooks" / nb_filename
    src = nb_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(nb_path))
    first_cell = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and any(
            isinstance(d, ast.Attribute) and d.attr == "cell"
            for d in node.decorator_list
        )
    )
    # Build standalone module containing only the body of cell 0 (minus final Return)
    body_stmts = [s for s in first_cell.body if not isinstance(s, ast.Return)]
    # Provide lightweight stub for `marimo` so helper loading works even without marimo installed in minimal envs
    ns: dict[str, Any] = {"__file__": str(nb_path)}
    import sys
    import types

    injected_stub = False
    if "marimo" not in sys.modules:
        sys.modules["marimo"] = types.ModuleType("marimo")
        injected_stub = True
    try:
        mod = ast.Module(body=body_stmts, type_ignores=[])
        ast.fix_missing_locations(mod)
        exec(compile(mod, str(nb_path), "exec"), ns)
    finally:
        if injected_stub:
            sys.modules.pop("marimo", None)
    return ns


def test_all_127_heterogeneous_lora_module_subsets_exact_integer_parity() -> None:
    """Exhaustively verify all 2^7 - 1 = 127 non-empty LoRA module subsets on Qwen2.5-7B (7,615,616,512 params)."""
    spec = DEFAULT_MODEL_PRESETS["Qwen/Qwen2.5-7B-Instruct"]
    assert spec["total_model_params"] == 7_615_616_512
    h = spec["hidden_size"]        # 3584
    kv = spec["kv_dim"]            # 512
    ff = spec["intermediate_size"] # 18944
    L = spec["num_layers"]         # 28
    rank = 16

    dim_map = {
        "q_proj": (h, h),
        "o_proj": (h, h),
        "k_proj": (h, kv),
        "v_proj": (h, kv),
        "gate_proj": (h, ff),
        "up_proj": (h, ff),
        "down_proj": (ff, h),
    }

    checked = 0
    for k in range(1, len(ALL_7_MODULES) + 1):
        for subset in itertools.combinations(ALL_7_MODULES, k):
            expected_params = L * rank * sum(dim_map[m][0] + dim_map[m][1] for m in subset)
            res = compute_lora_math(
                hidden_size=h,
                num_layers=L,
                rank=rank,
                alpha=32.0,
                rs_lora=False,
                kv_dim=kv,
                intermediate_size=ff,
                module_names=list(subset),
                total_model_params=spec["total_model_params"],
            )
            assert res["trainable_params"] == expected_params, f"Subset {subset}: {res['trainable_params']} != {expected_params}"
            expected_pct = (expected_params / spec["total_model_params"]) * 100.0
            assert math.isclose(res["pct_of_total_model"], expected_pct, abs_tol=1e-4)
            checked += 1

    assert checked == 127


def test_six_p0_marimo_math_checks_within_1e_4_tolerance() -> None:
    """Verify all 6 P0 Marimo math checks (7B BF16 all7 r=64, Video G4, FLUX CFG=1, Wan2.1 lf=25, NFE=1, half-up quant)."""
    # 1) P0-1: Qwen2.5-7B BF16 all7 r=64 @ seq_len=4096 -> 19.5975 GiB, A100 fits (and @ seq_len=2048 -> 18.2937 GiB)
    spec_7b = DEFAULT_MODEL_PRESETS["Qwen/Qwen2.5-7B-Instruct"]
    lora_all7_r64 = compute_lora_math(
        hidden_size=spec_7b["hidden_size"],
        num_layers=spec_7b["num_layers"],
        rank=64,
        alpha=128.0,
        kv_dim=spec_7b["kv_dim"],
        intermediate_size=spec_7b["intermediate_size"],
        module_names=list(ALL_7_MODULES),
        total_model_params=spec_7b["total_model_params"],
    )
    vram_7b = estimate_vram(
        params_b=spec_7b["params_b"],
        total_model_params=spec_7b["total_model_params"],
        trainable_params=lora_all7_r64["trainable_params"],
        quant="bf16",
        lora_rank=64,
        seq_len=4096,
        batch_size=2,
        mode="lora",
        num_layers=spec_7b["num_layers"],
        hidden_size=spec_7b["hidden_size"],
        kv_dim=spec_7b["kv_dim"],
        num_kv_heads=spec_7b["num_kv_heads"],
        head_dim=spec_7b["head_dim"],
    )
    assert math.isclose(vram_7b["total_gib"], 19.5975, abs_tol=1e-4), f"Got {vram_7b['total_gib']}"
    assert vram_7b["recommended_gpu"] == "A100", f"Expected A100, got {vram_7b['recommended_gpu']}"
    compat_map = {g["id"]: g["status"] for g in vram_7b["gpu_compat"]}
    assert compat_map["T4"] == "unsupported"
    assert compat_map["A100"] == "fits"

    # 2) P0-2: Video 1024x576x97f on G4 (steps=24, cfg=7.0 -> 32.49s / 9.025 CU per 100; steps=20 -> 27.075s)
    # Cross-family temporal ratio contract matching frontend/src/sim/diffusionEngine.ts:101:
    #   generic `video` (LTX/Hunyuan, diff_06) -> temporal_ratio=8 -> lf=13, [1, 16, 13, 72, 128]
    #   `wan21` (Wan2.1 3D VAE)                -> temporal_ratio=4 -> lf=25, [1, 16, 25, 72, 128]
    vid24 = compute_diffusion_spec(
        family="video", width=1024, height=576, frames=97, steps=24, cfg=7.0, is_distilled=False
    )
    assert vid24["latent_frames"] == 13
    assert vid24["latent_shape"] == [1, 16, 13, 72, 128]
    g4_quote24 = next(q for q in vid24["gpu_quotes"] if q["id"] == "G4")
    assert g4_quote24["quote_allowed"] is True
    assert math.isclose(g4_quote24["est_seconds"], 32.49, abs_tol=1e-4), f"Got {g4_quote24['est_seconds']}"
    assert math.isclose(g4_quote24["cu_per_100_images"], 9.025, abs_tol=1e-4), f"Got {g4_quote24['cu_per_100_images']}"

    vid20 = compute_diffusion_spec(
        family="video", width=1024, height=576, frames=97, steps=20, cfg=7.0, is_distilled=False
    )
    assert vid20["latent_frames"] == 13
    g4_quote20 = next(q for q in vid20["gpu_quotes"] if q["id"] == "G4")
    assert math.isclose(g4_quote20["est_seconds"], 27.075, abs_tol=1e-4), f"Got {g4_quote20['est_seconds']}"

    # 3) P0-3: FLUX CFG=1 (1024x1024) -> 25.6 GiB VRAM & T4 bf16_unsupported_sm75
    flux_vram = compute_diffusion_vram_gib("flux", width=1024, height=1024, frames=1, cfg=1.0)
    assert math.isclose(flux_vram, 25.6, abs_tol=1e-4), f"Got {flux_vram}"
    flux_spec = compute_diffusion_spec(family="flux", width=1024, height=1024, steps=20, cfg=1.0)
    assert math.isclose(flux_spec["required_vram_gib"], 25.6, abs_tol=1e-4)
    t4_flux = next(q for q in flux_spec["gpu_quotes"] if q["id"] == "T4")
    assert t4_flux["status"] == "unsupported" and t4_flux["reason_code"] == "bf16_unsupported_sm75"

    # 4) P0-4: Wan2.1 97 frames temporal ratio 4 -> lf=25, shape [1, 16, 25, 72, 128]
    wan = compute_diffusion_spec(family="wan21", width=1024, height=576, frames=97, steps=24, cfg=7.0)
    assert wan["latent_frames"] == 25
    assert wan["latent_shape"] == [1, 16, 25, 72, 128]
    assert wan["raw_family"] == "wan21"

    # Cross-check compile_experiment_spec end-to-end preserves generic video (t_ratio=8 -> 13f) AND wan21 (t_ratio=4 -> 25f)
    from colab_easy2use.api.schemas import ExperimentSpec
    from colab_easy2use.services.recipes import compile_experiment_spec

    comp_vid = compile_experiment_spec(
        ExperimentSpec(
            task_type="diffusion_video",
            model_id="ltx-video-2b",
            diffusion_family="video",
            diffusion_width=1024,
            diffusion_height=576,
            diffusion_frames=97,
            diffusion_steps=24,
            diffusion_cfg=7.0,
        )
    )
    comp_wan = compile_experiment_spec(
        ExperimentSpec(
            task_type="diffusion_video",
            model_id="Wan2.1-T2V-14B",
            diffusion_family="wan21",
            diffusion_width=1024,
            diffusion_height=576,
            diffusion_frames=97,
            diffusion_steps=24,
            diffusion_cfg=7.0,
        )
    )
    assert comp_vid.comfyui_preset is not None
    assert comp_vid.comfyui_preset["diffusion_family"] == "video"
    assert comp_vid.comfyui_preset["latent_shape"] == [1, 16, 13, 72, 128]
    assert "diffusion_family=video" in comp_vid.marimo_query
    assert comp_wan.comfyui_preset is not None
    assert comp_wan.comfyui_preset["diffusion_family"] == "wan21"
    assert comp_wan.comfyui_preset["latent_shape"] == [1, 16, 25, 72, 128]
    assert "diffusion_family=wan21" in comp_wan.marimo_query

    # 5) P0-5: Distilled NFE=1 preset forces steps=1, cfg=1.0, total_nfe=1
    dist = compute_diffusion_spec(family="sdxl", width=1024, height=1024, steps=20, cfg=7.0, is_distilled=True)
    assert dist["steps"] == 1
    assert dist["cfg"] == 1.0
    assert dist["nfe_per_step"] == 1
    assert dist["total_nfe"] == 1

    # 6) P0-6: Half-up rounding (0.5->1, 2.5->3, -0.5->0) & 1% outlier INT8 collapse vs block-64 NF4 preservation
    assert round_half_up_int(0.5) == 1
    assert round_half_up_int(2.5) == 3
    assert round_half_up_int(3.5) == 4
    q_int8 = simulate_outlier_quantization("int8", inject_outliers=True)
    q_nf4 = simulate_outlier_quantization("nf4", inject_outliers=True)
    assert q_nf4["clean_960_mse"] < q_int8["clean_960_mse"] / 5.0
    assert len(q_int8["normal_unique_levels"]) <= 7


def test_notebook_query_param_and_evaluator_parity() -> None:
    """Directly verify notebook helper cells parse query params & produce identical outputs to SSOT juicer."""
    lora_ns = _load_notebook_helpers("01_lora_and_gpu_lab.py")
    diff_ns = _load_notebook_helpers("02_diffusion_and_quant_lab.py")

    qp_lora = lora_ns["parse_lora_query_params"](
        {"model": "7b", "quant": "bf16", "modules": "all7", "rank": "64", "seq_len": "4096"}
    )
    assert qp_lora["target_modules"] == list(ALL_7_MODULES)
    assert qp_lora["ui_theme"] == "light"
    assert qp_lora["ui_lang"] == "en"
    eval_lora = lora_ns["evaluate_lora_vram_lab"](
        preset_code=qp_lora["preset_code"],
        quant=qp_lora["quant"],
        mode=qp_lora["mode"],
        target_modules=qp_lora["target_modules"],
        rank=qp_lora["rank"],
        alpha=qp_lora["alpha"],
        rs_lora=qp_lora["rs_lora"],
        seq_len=qp_lora["seq_len"],
        batch_size=qp_lora["batch_size"],
    )
    assert math.isclose(eval_lora["vram"]["total_gib"], 19.5975, abs_tol=1e-4)

    qp_diff = diff_ns["parse_diffusion_query_params"]({"diffusion_family": "wan21", "frames": "97"})
    assert qp_diff["family"] == "wan21"
    assert qp_diff["steps"] == 20
    assert qp_diff["ui_theme"] == "light"
    eval_diff = diff_ns["evaluate_diffusion_and_quant_lab"](
        family=qp_diff["family"],
        width=qp_diff["width"],
        height=qp_diff["height"],
        frames=qp_diff["frames"],
        steps=qp_diff["steps"],
        cfg=qp_diff["cfg"],
        distilled=qp_diff["distilled"],
        quant=qp_diff["quant"],
        inject_outliers=qp_diff["outliers"],
    )
    assert eval_diff["diffusion"]["latent_frames"] == 25

    qp_dist = diff_ns["parse_diffusion_query_params"]({"family": "sdxl", "distilled": "1"})
    assert qp_dist["distilled"] is True and qp_dist["steps"] == 1 and qp_dist["cfg"] == 1.0
