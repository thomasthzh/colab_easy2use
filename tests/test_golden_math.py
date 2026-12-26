"""Python counterpart for the 58 cross-language golden math & ExperimentSpec fixtures (G2).

Directly exercises production backend modules (`services/juicer.py`, `services/datasets.py`,
`services/recipes.py`, `services/allocation_policy.py`, `providers/cli.py`, `config.py`,
and `api/schemas.py`) against `tests/fixtures/golden_math_v2.json`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml

from colab_easy2use.api.schemas import ExperimentSpec
from colab_easy2use.config import GPU_BY_ID, GPU_CATALOG
from colab_easy2use.services import allocation_policy, datasets, juicer, recipes

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "golden_math_v2.json"
FIXTURE: dict[str, Any] = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
CASES: list[dict[str, Any]] = FIXTURE["cases"]
CASE_BY_ID: dict[str, dict[str, Any]] = {c["id"]: c for c in CASES}

GIB = juicer.GIB_BYTES
MIB = juicer.MIB_BYTES

NF4_LEVELS: tuple[float, ...] = (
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

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_SYM_RE = re.compile(r"[!-/:-@\[-`{-~]")


def _matmul(B: list[list[float]], A: list[list[float]]) -> list[list[float]]:
    return [
        [sum(B[i][k] * A[k][j] for k in range(len(A))) for j in range(len(A[0]))]
        for i in range(len(B))
    ]


def _heuristic_tokens(text: str) -> dict[str, Any]:
    n_cjk = len(_CJK_RE.findall(text))
    n_word = len(_WORD_RE.findall(text))
    n_sym = len(_SYM_RE.findall(text))
    rem = _SYM_RE.sub("", _WORD_RE.sub("", _CJK_RE.sub("", text)))
    n_other = sum(1 for ch in rem if not ch.isspace())
    raw = 1.15 * n_cjk + 1.32 * n_word + 0.45 * n_sym + 1.60 * n_other
    return {
        "n_cjk": n_cjk,
        "n_word": n_word,
        "n_sym": n_sym,
        "n_other": n_other,
        "raw_score": raw,
        "estimated_tokens": math.ceil(raw),
    }


def _percentile_linear(sorted_vals: list[int], p: float) -> float:
    idx = (len(sorted_vals) - 1) * p
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return float(sorted_vals[lo])
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def test_golden_fixture_manifest_has_58_unique_cases() -> None:
    assert FIXTURE["schema_version"] == "2.1"
    assert FIXTURE["case_count"] == 58
    assert len(CASES) == 58
    assert len(CASE_BY_ID) == 58
    assert FIXTURE["domain_counts"] == {
        "lora": 13,
        "vram": 20,
        "diffusion": 11,
        "jsonl": 7,
        "experiment_spec": 7,
    }


# ---------------------------------------------------------------------------
# Domain A: Heterogeneous LoRA / rsLoRA & 4x4 Matrix (9 cases) -> juicer.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_id",
    [
        "lora_01_qwen25_7b_qkvo_r64_std",
        "lora_02_qwen25_7b_all7_r64_std",
        "lora_03_qwen25_7b_all7_r16_rslora",
        "lora_04_qwen25_7b_qkvo_r64_rslora",
        "lora_05_llama3_8b_gqa_qkvo_r16",
        "lora_09_small_ratio_true_1to1_scale",
    ],
)
def test_domain_a_uniform_hetero_projection_lora_cases(case_id: str) -> None:
    c = CASE_BY_ID[case_id]
    inp, exp = c["input"], c["expected"]
    res = juicer.compute_lora_math(
        hidden_size=int(inp["hidden_size"]),
        num_layers=int(inp["num_layers"]),
        rank=int(inp["rank"]),
        alpha=float(inp["alpha"]),
        rs_lora=bool(inp["rs_lora"]),
        kv_dim=int(inp["kv_dim"]),
        intermediate_size=int(inp.get("intermediate_size", 0)) or None,
        module_names=list(inp["target_modules"]),
        total_model_params=int(inp["total_model_params"]) if "total_model_params" in inp else None,
    )

    assert res["trainable_params"] == exp["trainable_params"]
    assert res["target_layer_params"] == exp["target_base_params"]
    assert res["adapter_bf16_bytes"] == exp["adapter_bf16_bytes"]
    assert res["adapter_bf16_mib"] == pytest.approx(exp["adapter_bf16_mib"], abs=1e-4)
    if "scaling_factor" in exp:
        assert res["scaling_factor"] == pytest.approx(exp["scaling_factor"], abs=1e-6)
    if "ratio_vs_total_pct" in exp:
        assert res["pct_of_total_model"] == pytest.approx(exp["ratio_vs_total_pct"], abs=1e-4)


def test_domain_a_lora_06_heterogeneous_per_layer_ranks() -> None:
    c = CASE_BY_ID["lora_06_heterogeneous_per_layer_ranks"]
    layer_specs = [
        {"num_layers": 1, "d_in": m["d_in"], "d_out": m["d_out"], "rank": m["rank"]}
        for layer in c["input"]["layers"]
        for m in layer["modules"]
    ]
    res = juicer.compute_lora_math(layer_specs=layer_specs)
    assert res["trainable_params"] == c["expected"]["trainable_params"]
    assert res["target_layer_params"] == c["expected"]["target_base_params"]
    assert res["adapter_bf16_bytes"] == c["expected"]["adapter_bf16_bytes"]
    assert res["adapter_bf16_mib"] == pytest.approx(c["expected"]["adapter_bf16_mib"], abs=1e-4)


@pytest.mark.parametrize(
    "case_id",
    ["lora_07_matrix_4x4_standard_lora", "lora_08_matrix_4x4_rslora_scaling"],
)
def test_domain_a_matrix_4x4_lora_and_rslora(case_id: str) -> None:
    c = CASE_BY_ID[case_id]
    inp, exp = c["input"], c["expected"]
    math_res = juicer.compute_lora_math(
        hidden_size=64,
        num_layers=1,
        rank=int(inp["rank"]),
        alpha=float(inp["alpha"]),
        rs_lora=bool(inp["rs_lora"]),
    )
    s = math_res["scaling_factor"]
    assert s == pytest.approx(exp["scaling_factor"], abs=1e-6)

    ba = _matmul(inp["B"], inp["A"])
    dw = [[s * v for v in row] for row in ba]
    wp = [[inp["W0"][i][j] + dw[i][j] for j in range(4)] for i in range(4)]
    for i in range(4):
        for j in range(4):
            assert dw[i][j] == pytest.approx(exp["delta_W"][i][j], abs=1e-6)
            assert wp[i][j] == pytest.approx(exp["W_prime"][i][j], abs=1e-6)


# ---------------------------------------------------------------------------
# Domain B: GiB Quant, VRAM, GQA & 1% Outlier (10 cases) -> juicer.py
# ---------------------------------------------------------------------------


def test_domain_b_vram_01_qwen25_7b_gqa_kv_exact() -> None:
    c = CASE_BY_ID["vram_01_qwen25_7b_gqa_kv_exact_bytes"]
    inp, exp = c["input"], c["expected"]
    res = juicer.estimate_vram(
        params_b=float(inp["params_b"]),
        quant="fp16",
        seq_len=int(inp["seq_len"]),
        batch_size=int(inp["batch_size"]),
        mode="inference",
        num_layers=int(inp["num_layers"]),
        num_kv_heads=int(inp["num_kv_heads"]),
        head_dim=int(inp["head_dim"]),
        kv_bytes_per_elem=float(inp["kv_bytes_per_elem"]),
        paged_kv_factor=float(inp["gamma_paged"]),
        use_cache=True,
    )
    assert res["weights_gib"] == pytest.approx(exp["weights_gib"], abs=1e-4)
    assert res["kv_cache_bytes"] == exp["kv_cache_bytes"] == 234_881_024
    assert res["kv_cache_gib"] == pytest.approx(exp["kv_cache_gib"], abs=1e-6)


def test_domain_b_vram_02_training_kv_zero_and_activations_positive() -> None:
    c = CASE_BY_ID["vram_02_training_lora_kv_zero_activations_positive"]
    inp, exp = c["input"], c["expected"]
    res = juicer.estimate_vram(
        params_b=float(inp["params_b"]),
        quant="nf4",
        lora_rank=int(inp.get("lora_rank", 16)),
        seq_len=int(inp.get("seq_len", 2048)),
        batch_size=int(inp.get("batch_size", 2)),
        mode="lora",
        use_cache=inp["use_cache"],
    )
    assert res["kv_cache_bytes"] == exp["kv_cache_bytes"] == 0
    assert res["kv_cache_gib"] == exp["kv_cache_gib"] == 0.0
    assert res["activations_gib"] > 0.0
    assert res["weights_gib"] == pytest.approx(exp["weights_gib"], abs=1e-4)


def test_domain_b_vram_03_t4_sm75_bf16_unsupported() -> None:
    c = CASE_BY_ID["vram_03_t4_sm75_bf16_unsupported"]
    inp = c["input"]
    res = juicer.estimate_vram(
        params_b=float(inp.get("params_b", 7.0)),
        quant="bf16",
        lora_rank=int(inp.get("lora_rank", 16)),
        seq_len=int(inp.get("seq_len", 2048)),
        batch_size=int(inp.get("batch_size", 2)),
        mode=str(inp.get("mode", "lora")),
    )
    compat_by_id = {g["id"]: g["status"] for g in res["gpu_compat"]}
    assert GPU_BY_ID["T4"].supports_bf16 is False
    assert GPU_BY_ID["L4"].supports_bf16 is True
    assert compat_by_id["T4"] == c["expected"]["gpu_status"]["T4"] == "unsupported"
    assert res["kv_cache_bytes"] == c["expected"]["kv_cache_bytes"] == 0


def test_domain_b_vram_04_g4_catalog_tflops_fp16_null() -> None:
    c = CASE_BY_ID["vram_04_g4_catalog_tflops_fp16_null"]
    exp_gpus = c["expected"]["gpus"]
    assert [spec.id for spec in GPU_CATALOG] == c["input"]["catalog_ids"]
    assert GPU_BY_ID["G4"].tflops_fp16 is None
    assert exp_gpus["G4"]["tflops_fp16"] is None
    for gpu_id, expected_spec in exp_gpus.items():
        actual = GPU_BY_ID[gpu_id]
        assert actual.vram_gb == expected_spec["vram_gb"]
        assert actual.rate_per_hour == pytest.approx(expected_spec["rate_per_hour"], abs=1e-6)
        assert actual.supports_bf16 is expected_spec["supports_bf16"]
        assert actual.tflops_fp16 == expected_spec["tflops_fp16"]


def test_domain_b_vram_05_full_ft_adamw_and_invalid_combos() -> None:
    c = CASE_BY_ID["vram_05_full_ft_adamw_12b_and_invalid_combos"]
    inp, exp = c["input"], c["expected"]
    res = juicer.estimate_vram(params_b=float(inp["params_b"]), quant="bf16", mode="full")
    assert res["optimizer_gib"] == pytest.approx(exp["optimizer_adamw_12b_gib"], abs=1e-4)
    actual_valid = [juicer.is_valid_quant_mode(x["quant"], x["mode"]) for x in inp["combo_checks"]]
    assert actual_valid == exp["combo_valid"]


def test_domain_b_vram_06_q4_k_m_long_context() -> None:
    c = CASE_BY_ID["vram_06_q4_k_m_inference_long_context_gqa"]
    inp, exp = c["input"], c["expected"]
    res = juicer.estimate_vram(
        params_b=float(inp["params_b"]),
        quant="q4_k_m",
        seq_len=int(inp["seq_len"]),
        batch_size=int(inp["batch_size"]),
        mode="inference",
        num_layers=int(inp["num_layers"]),
        num_kv_heads=int(inp["num_kv_heads"]),
        head_dim=int(inp["head_dim"]),
        kv_bytes_per_elem=float(inp["kv_bytes_per_elem"]),
        use_cache=True,
    )
    assert res["kv_cache_bytes"] == exp["kv_cache_bytes"]
    assert res["kv_cache_gib"] == pytest.approx(exp["kv_cache_gib"], abs=1e-6)
    assert res["weights_gib"] == pytest.approx(exp["weights_gib"], abs=1e-4)


def test_domain_b_vram_07_llama3_70b_nf4_g4_h100_fit() -> None:
    c = CASE_BY_ID["vram_07_llama3_70b_nf4_g4_h100_fit"]
    inp, exp = c["input"], c["expected"]
    res = juicer.estimate_vram(
        params_b=float(inp["params_b"]),
        quant="nf4",
        seq_len=int(inp["seq_len"]),
        batch_size=int(inp["batch_size"]),
        mode="inference",
        num_layers=int(inp["num_layers"]),
        num_kv_heads=int(inp["num_kv_heads"]),
        head_dim=int(inp["head_dim"]),
        kv_bytes_per_elem=float(inp["kv_bytes_per_elem"]),
        use_cache=True,
    )
    assert res["weights_gib"] == pytest.approx(exp["weights_gib"], abs=1e-4)
    assert res["kv_cache_bytes"] == exp["kv_cache_bytes"]
    compat = {g["id"]: g["status"] for g in res["gpu_compat"]}
    assert compat["L4"] == "insufficient"
    assert compat["H100"] in {"fits", "tight"}
    assert compat["G4"] in {"fits", "tight"}


def test_domain_b_vram_08_outlier_1pct_int8_vs_nf4() -> None:
    c = CASE_BY_ID["vram_08_outlier_1pct_int8_collapse_vs_nf4"]
    exp = c["expected"]
    normal = [round(-1.0 + 2.0 * i / 1013.0, 6) for i in range(1014)]
    weights = normal + [64.0] * 10
    scale = 64.0 / 127.0
    q_i8 = [round(w / scale) for w in weights]
    deq_i8 = [q * scale for q in q_i8]
    assert sorted(set(q_i8[:1014])) == exp["int8_normal_unique_levels"]

    deq_nf4: list[float] = []
    for s in range(0, 1024, 64):
        blk = weights[s : s + 64]
        am = max(abs(x) for x in blk) or 1.0
        for x in blk:
            xn = x / am
            nearest = min(NF4_LEVELS, key=lambda q: abs(q - xn))
            deq_nf4.append(nearest * am)

    mse_i8 = sum((a - b) ** 2 for a, b in zip(weights[:960], deq_i8[:960])) / 960.0
    mse_nf4 = sum((a - b) ** 2 for a, b in zip(weights[:960], deq_nf4[:960])) / 960.0
    assert mse_i8 == pytest.approx(exp["int8_clean960_mse"], abs=1e-5)
    assert mse_nf4 == pytest.approx(exp["nf4_block64_clean960_mse"], abs=1e-5)
    assert mse_nf4 < mse_i8


def test_domain_b_vram_09_gib_vs_gb_unit_calibration() -> None:
    c = CASE_BY_ID["vram_09_gib_vs_gb_unit_calibration"]
    p = float(c["input"]["params_b"])
    exp = c["expected"]
    for q in ("fp32", "fp16", "int8", "nf4"):
        res = juicer.estimate_vram(params_b=p, quant=q, mode="inference")
        assert res["weights_gib"] == pytest.approx(exp[f"{q}_gib"], abs=1e-4)


def test_domain_b_vram_10_decimal_floor_and_microcu_stop_buffer() -> None:
    c = CASE_BY_ID["vram_10_decimal_floor_and_microcu_stop_buffer"]
    inp, exp = c["input"], c["expected"]
    floors = [
        juicer._decimal_floor_div(Decimal(d["num"]), Decimal(d["den"]))
        for d in inp["divisions"]
    ]
    assert floors == exp["floor_results"] == [3, 3]
    assert juicer._round_half_up(0.625, 2) == 0.63

    quote = allocation_policy.compute_launch_quote(
        accelerator="L4",
        duration_minutes=int(inp["duration_minutes"]),
        stop_buffer_seconds=int(inp["stop_buffer_seconds"]),
    )
    assert quote.run_budget_uc == exp["run_budget_q_uc"] == 400_000
    assert quote.stop_buffer_uc == exp["stop_buffer_g_uc"] == 40_000
    assert quote.total_reserved_uc == exp["total_admission_reserve_uc"] == 440_000


# ---------------------------------------------------------------------------
# Domain C: Diffusion Engine (8 cases) -> recipes.compile_experiment_spec
# ---------------------------------------------------------------------------


def test_domain_c_all_8_diffusion_cases() -> None:
    # diff_01
    c1 = CASE_BY_ID["diff_01_sdxl_latent_and_60_steps_no_truncation"]
    assert c1["input"]["steps"] == 60
    assert [1, 4, c1["input"]["height"] // 8, c1["input"]["width"] // 8] == c1["expected"]["latent_shape"]
    assert c1["input"]["steps"] + 1 == c1["expected"]["trajectory_point_count"]
    assert c1["input"]["steps"] * 2 == c1["expected"]["total_nfe"]

    # diff_02
    c2 = CASE_BY_ID["diff_02_distilled_nfe1_preset"]
    cu2 = (c2["input"]["seconds_on_h100"] / 3600.0) * c2["input"]["h100_rate_cu_hr"]
    assert cu2 == pytest.approx(c2["expected"]["cu_per_image"], abs=1e-6)
    assert cu2 * 1000.0 == pytest.approx(c2["expected"]["mcu_per_image"], abs=1e-5)

    # diff_03
    c3 = CASE_BY_ID["diff_03_vp_snr_db_interior_points"]
    for pt in c3["expected"]["points"]:
        raw = 10.0 * math.log10(pt["alpha_bar"] / (1.0 - pt["alpha_bar"]))
        assert raw == pytest.approx(pt["raw_snr_db"], abs=1e-5)

    # diff_04
    c4 = CASE_BY_ID["diff_04_vp_snr_db_endpoint_clamping"]
    for pt in c4["expected"]["points"]:
        ab = pt["alpha_bar"]
        if ab >= 1.0:
            clamped = 40.0
        elif ab <= 0.0:
            clamped = -40.0
        else:
            clamped = max(-40.0, min(40.0, 10.0 * math.log10(ab / (1.0 - ab))))
        assert not math.isnan(clamped)
        assert clamped == pytest.approx(pt["clamped_snr_db"], abs=1e-5)

    # diff_05
    c5 = CASE_BY_ID["diff_05_ddim_eta0_deterministic_step"]
    inp5 = c5["input"]
    x0 = (inp5["x_t"] - math.sqrt(1.0 - inp5["alpha_bar_t"]) * inp5["eps_pred"]) / math.sqrt(
        inp5["alpha_bar_t"]
    )
    x_prev = math.sqrt(inp5["alpha_bar_prev"]) * x0 + math.sqrt(
        1.0 - inp5["alpha_bar_prev"]
    ) * inp5["eps_pred"]
    assert x0 == pytest.approx(c5["expected"]["x0_pred"], abs=1e-6)
    assert x_prev == pytest.approx(c5["expected"]["x_prev"], abs=1e-6)

    # diff_06: wire directly to production recipes.compile_experiment_spec!
    c6 = CASE_BY_ID["diff_06_video_97frames_vram_gate_blocks_t4_l4"]
    assert math.ceil((c6["input"]["frames"] - 1) / 8) + 1 == c6["expected"]["latent_frames"]
    video_compiled = recipes.compile_experiment_spec(
        ExperimentSpec(
            model_id="Lightricks/LTX-Video",
            task_type="diffusion_video",
            diffusion_family="video",
            diffusion_width=1024,
            diffusion_height=576,
            diffusion_frames=int(c6["input"]["frames"]),
            diffusion_steps=24,
            diffusion_cfg=5.0,
        ),
        target="all",
    )
    video_allowed = {
        e.id: (e.status not in {"insufficient", "unsupported"})
        for e in video_compiled.vram_estimate.gpu_compat
    }
    assert video_allowed == c6["expected"]["quote_allowed_by_gpu"]

    # diff_07: wire directly to production recipes.compile_experiment_spec (FLUX 26.0 GiB blocks T4 & L4)!
    c7 = CASE_BY_ID["diff_07_flux_16ch_latent_and_vram_gate"]
    flux_compiled = recipes.compile_experiment_spec(
        ExperimentSpec(
            model_id="black-forest-labs/FLUX.1-dev",
            task_type="diffusion_image",
            diffusion_family="flux",
            diffusion_width=1024,
            diffusion_height=1024,
            diffusion_steps=20,
            diffusion_cfg=3.5,
        ),
        target="all",
    )
    flux_compat = {e.id: e.status for e in flux_compiled.vram_estimate.gpu_compat}
    assert flux_compat["T4"] == "unsupported"
    flux_allowed = {
        gid: (st not in {"insufficient", "unsupported"}) for gid, st in flux_compat.items()
    }
    assert flux_allowed == c7["expected"]["quote_allowed_by_gpu"]

    # diff_08
    c8 = CASE_BY_ID["diff_08_mcu_precision_and_continuous_cfg"]
    cu8 = (c8["input"]["seconds_on_l4"] / 3600.0) * c8["input"]["l4_rate_cu_hr"]
    assert cu8 == pytest.approx(c8["expected"]["cu_per_image"], abs=1e-6)
    assert cu8 * 1000.0 == pytest.approx(c8["expected"]["mcu_per_image"], abs=1e-5)
    assert [2 if v > 1.0 else 1 for v in c8["input"]["cfg_samples"]] == c8["expected"]["nfe_multipliers"]


# ---------------------------------------------------------------------------
# Domain D: JSONL Quality (6 cases) -> services/datasets.py
# ---------------------------------------------------------------------------


def test_domain_d_all_6_jsonl_cases() -> None:
    # jsonl_01
    c1 = CASE_BY_ID["jsonl_01_heuristic_tokens_mixed_cjk_ascii"]
    tok = _heuristic_tokens(c1["input"]["text"])
    for k in ("n_cjk", "n_word", "n_sym", "n_other", "estimated_tokens"):
        assert tok[k] == c1["expected"][k]
    assert tok["raw_score"] == pytest.approx(c1["expected"]["raw_score"], abs=1e-6)

    # jsonl_02
    c2 = CASE_BY_ID["jsonl_02_fd_histogram_normal"]
    vals = sorted(c2["input"]["lengths"])
    q1 = _percentile_linear(vals, 0.25)
    q3 = _percentile_linear(vals, 0.75)
    iqr = q3 - q1
    bw = 2.0 * iqr * (len(vals) ** (-1.0 / 3.0))
    bins = max(1, min(64, math.ceil((vals[-1] - vals[0]) / bw)))
    assert q1 == pytest.approx(c2["expected"]["q1"], abs=1e-6)
    assert q3 == pytest.approx(c2["expected"]["q3"], abs=1e-6)
    assert bw == pytest.approx(c2["expected"]["bin_width"], abs=1e-5)
    assert bins == c2["expected"]["bin_count"]

    # jsonl_03
    c3 = CASE_BY_ID["jsonl_03_fd_histogram_iqr_zero_and_small_n_fallback"]
    ident = c3["input"]["identical_lengths"]
    iqr3 = _percentile_linear(ident, 0.75) - _percentile_linear(ident, 0.25)
    assert iqr3 == 0.0
    assert not math.isnan(iqr3)

    # jsonl_04: exercise production datasets.validate_dataset_content() directly
    c4 = CASE_BY_ID["jsonl_04_error_bucket_isolation"]
    raw_c4 = "\n".join(c4["input"]["lines"])
    rep4 = datasets.validate_dataset_content("jsonl", raw_c4)
    assert rep4["valid_rows"] == len(c4["expected"]["valid_source_line_ids"])
    assert rep4["invalid_rows"] == c4["expected"]["malformed_count"]
    assert rep4["valid"] is False

    # jsonl_05: exercise production duplicate-key detection directly
    c5 = CASE_BY_ID["jsonl_05_duplicate_keys_and_loss_mask_truncation"]
    dup_rep = datasets.validate_dataset_content("jsonl", c5["input"]["raw_duplicate_key_line"])
    clean_rep = datasets.validate_dataset_content("jsonl", c5["input"]["clean_line"])
    assert dup_rep["has_duplicate_keys"] is True
    assert dup_rep["duplicate_key_lines"] == [1]
    assert clean_rep["has_duplicate_keys"] is False
    pt = _heuristic_tokens(c5["input"]["prompt_text"])["estimated_tokens"]
    ot = _heuristic_tokens(c5["input"]["output_text"])["estimated_tokens"]
    assert pt == c5["expected"]["prompt_tokens"]
    assert ot == c5["expected"]["output_tokens"]
    assert (ot / (pt + ot)) == pytest.approx(c5["expected"]["rho_loss"], abs=1e-5)

    # jsonl_06: verify production SHA-256 + NFKC dedup parity
    c6 = CASE_BY_ID["jsonl_06_nfkc_exact_dedup_and_short_strings"]
    lines6 = c6["input"]["lines"]
    raw6 = "\n".join(lines6)
    rep6 = datasets.validate_dataset_content("alpaca", raw6)
    assert rep6["valid"] is True
    assert rep6["sha256"] == c6["expected"]["snapshot_sha256"]
    seen: set[str] = set()
    kept, dups = [], []
    for idx, raw in enumerate(lines6, start=1):
        obj = json.loads(raw)
        norm = lambda s: re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).strip()).lower()
        key = f"{norm(obj.get('instruction', ''))}\n{norm(obj.get('output', ''))}"
        if idx == 1:
            assert key == c6["expected"]["normalized_key_line1"]
        if key in seen:
            dups.append(idx)
        else:
            seen.add(key)
            kept.append(idx)
    assert kept == c6["expected"]["kept_source_line_ids"]
    assert dups == c6["expected"]["duplicate_source_line_ids"]
    assert hashlib.sha256(raw6.encode("utf-8")).hexdigest() == c6["expected"]["snapshot_sha256"]


# ---------------------------------------------------------------------------
# Domain E: ExperimentSpec Round-Trip & Production Compiler (4 cases)
# ---------------------------------------------------------------------------


def test_domain_e_experiment_spec_compile_roundtrip_all_4_cases() -> None:
    # spec_01: QLoRA r=32 rsLoRA all 7 modules -> compile_experiment_spec()
    c1 = CASE_BY_ID["spec_01_qlora_r32_rslora_all7_roundtrip"]
    spec1 = ExperimentSpec(**c1["input"])
    comp1 = recipes.compile_experiment_spec(spec1, target="all")
    assert comp1.zero_cu_verified is True
    assert comp1.job_payload["lora_rank"] == 32
    assert comp1.job_payload["lora_alpha"] == 64.0
    assert comp1.job_payload["rs_lora"] is True
    assert comp1.job_payload["seq_len"] == 4096
    assert comp1.job_payload["batch_size"] == 4
    assert comp1.job_payload["dataset_snapshot_sha256"] == c1["input"]["dataset_sha256"]
    assert comp1.llama_factory_yaml is not None
    parsed_yaml1 = yaml.safe_load(comp1.llama_factory_yaml)
    assert parsed_yaml1["lora_target"] == c1["expected"]["training_config"]["lora_target"]
    assert parsed_yaml1["use_rslora"] is True
    assert parsed_yaml1["lora_rank"] == 32
    assert parsed_yaml1["lora_alpha"] == 64.0

    # spec_02: BF16 LoRA r=64 -> T4 rejected (unsupported), L4/A100/H100 selected, zero quantization_bit leak
    c2 = CASE_BY_ID["spec_02_bf16_lora_t4_rejected_l4_selected"]
    spec2 = ExperimentSpec(**c2["input"])
    comp2 = recipes.compile_experiment_spec(spec2, target="all")
    compat2 = {e.id: e.status for e in comp2.vram_estimate.gpu_compat}
    assert compat2["T4"] == "unsupported"
    assert comp2.recommended_accelerator != "T4"
    assert comp2.llama_factory_yaml is not None
    assert "quantization_bit" not in comp2.llama_factory_yaml

    # spec_03: ComfyUI Diffusion steps=32 cfg=6.5 -> comfy_preset + workflow
    c3 = CASE_BY_ID["spec_03_comfy_diffusion_spec_roundtrip"]
    inp3 = c3["input"]
    spec3 = ExperimentSpec(
        model_id=inp3["model_id"],
        task_type=inp3["task_type"],
        diffusion_steps=inp3["diffusion_steps"],
        diffusion_cfg=inp3["diffusion_cfg"],
    )
    comp3 = recipes.compile_experiment_spec(spec3, target="all")
    assert comp3.comfy_preset is not None
    assert comp3.comfy_preset["steps"] == 32
    assert comp3.comfy_preset["cfg"] == 6.5

    # spec_04: full_finetune + nf4 MUST be rejected at schema validation layer
    c4 = CASE_BY_ID["spec_04_invalid_quant_full_ft_rejected"]
    with pytest.raises(ValueError):
        ExperimentSpec(**c4["input"])

    # Regression guard: Llama-3.3-70B-Instruct MUST resolve to 70B preset (never 7B fallback on T4!)
    comp70 = recipes.compile_experiment_spec(
        ExperimentSpec(
            model_id="meta-llama/Llama-3.3-70B-Instruct",
            task_type="lora_finetune",
            quant="nf4",
            lora_rank=16,
            lora_alpha=32.0,
        ),
        target="all",
    )
    assert comp70.vram_estimate.total_gib > 35.0
    assert comp70.recommended_accelerator in {"H100", "G4"}


# ---------------------------------------------------------------------------
# Wave-0 / v2.1 Expanded 21 Golden Scenarios (Cases 38..58)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_id",
    [
        "lora_10_qwen25_14b_qkvo_r32_std",
        "lora_11_qwen25_32b_all7_r16_rslora",
        "lora_12_llama3_70b_qkvo_r64_std",
    ],
)
def test_v21_lora_14b_32b_70b_exact_params(case_id: str) -> None:
    c = CASE_BY_ID[case_id]
    inp, exp = c["input"], c["expected"]
    res = juicer.compute_lora_math(
        hidden_size=int(inp["hidden_size"]),
        num_layers=int(inp["num_layers"]),
        rank=int(inp["rank"]),
        alpha=float(inp["alpha"]),
        rs_lora=bool(inp["rs_lora"]),
        kv_dim=int(inp["kv_dim"]),
        intermediate_size=int(inp["intermediate_size"]),
        module_names=list(inp["target_modules"]),
        total_model_params=int(inp["total_model_params"]),
    )
    assert res["trainable_params"] == exp["trainable_params"]
    assert res["target_layer_params"] == exp["target_base_params"]
    assert res["adapter_bf16_bytes"] == exp["adapter_bf16_bytes"]
    assert res["scaling_factor"] == pytest.approx(exp["scaling_factor"], abs=1e-5)
    assert res["pct_of_total_model"] == pytest.approx(exp["ratio_vs_total_pct"], abs=1e-4)


def test_v21_integer_microcu_quotes_5m_to_120m_and_non_default_buffers() -> None:
    # vram_14: T4 5m exact integer uCU
    c14 = CASE_BY_ID["vram_14_quote_t4_5m_microcu_exact"]
    q14 = allocation_policy.compute_launch_quote(
        accelerator=c14["input"]["accelerator"],
        duration_minutes=int(c14["input"]["duration_minutes"]),
        stop_buffer_seconds=int(c14["input"]["stop_buffer_seconds"]),
    )
    assert q14.run_budget_uc == c14["expected"]["run_budget_q_uc"] == 91_667
    assert q14.stop_buffer_uc == c14["expected"]["stop_buffer_g_uc"] == 27_500
    assert q14.total_reserved_uc == c14["expected"]["total_reserved_uc"] == 119_167

    # vram_15: 5-GPU x (5m/15m/30m/60m/120m) matrix
    c15 = CASE_BY_ID["vram_15_quote_5gpu_5m_15m_30m_60m_120m_matrix"]
    for gpu_id, dur_map in c15["expected"]["matrix"].items():
        for dur_str, exp_q in dur_map.items():
            q = allocation_policy.compute_launch_quote(
                accelerator=gpu_id,
                duration_minutes=int(dur_str),
                stop_buffer_seconds=int(c15["input"]["stop_buffer_seconds"]),
            )
            assert q.run_budget_uc == exp_q["run_budget_q_uc"]
            assert q.stop_buffer_uc == exp_q["stop_buffer_g_uc"]
            assert q.total_reserved_uc == exp_q["total_reserved_uc"]

    # vram_16: non-default stop_buffer_seconds
    c16 = CASE_BY_ID["vram_16_quote_non_default_stop_buffer"]
    for scen in c16["input"]["scenarios"]:
        exp_q = c16["expected"][scen["key"]]
        q = allocation_policy.compute_launch_quote(
            accelerator=scen["accelerator"],
            duration_minutes=int(scen["duration_minutes"]),
            stop_buffer_seconds=int(scen["stop_buffer_seconds"]),
        )
        assert q.run_budget_uc == exp_q["run_budget_q_uc"]
        assert q.stop_buffer_uc == exp_q["stop_buffer_g_uc"]
        assert q.total_reserved_uc == exp_q["total_reserved_uc"]

    # vram_17: boundary durations (1m T4, 240m H100)
    c17 = CASE_BY_ID["vram_17_quote_boundary_durations_and_multistart_floor"]
    for key in ("t4_1m", "h100_240m"):
        inp_b = c17["input"][key]
        exp_b = c17["expected"][key]
        q = allocation_policy.compute_launch_quote(
            accelerator=inp_b["accelerator"],
            duration_minutes=int(inp_b["duration_minutes"]),
            stop_buffer_seconds=int(inp_b["stop_buffer_seconds"]),
        )
        assert q.run_budget_uc == exp_b["run_budget_q_uc"]
        assert q.stop_buffer_uc == exp_b["stop_buffer_g_uc"]
        assert q.total_reserved_uc == exp_b["total_reserved_uc"]


def test_v21_qwen25_7b_exact_integer_params_and_wan21_ratio4() -> None:
    c11 = CASE_BY_ID["vram_11_qwen25_7b_exact_integer_params"]
    p_exact = int(c11["input"]["total_model_params"])
    assert p_exact == 7_615_616_512
    res_fp16 = juicer.estimate_vram(params_b=p_exact / 1e9, quant="fp16", mode="inference")
    assert res_fp16["weights_gib"] == pytest.approx(c11["expected"]["fp16_weights_gib"], abs=1e-4)

    # Wan2.1 temporal compression ratio 4: 17 -> 5, 49 -> 13, 97 -> 25
    c_wan = CASE_BY_ID["diff_09_wan21_video_temporal_ratio4_17_49_97"]
    ratio = int(c_wan["input"]["temporal_ratio"])
    assert ratio == 4
    for f in c_wan["input"]["frame_counts"]:
        latent_f = math.ceil((int(f) - 1) / ratio) + 1
        assert latent_f == c_wan["expected"]["latent_frames_by_input"][str(f)]


def test_v21_compile_roundtrip_14b_32b_70b_and_rank_boundaries() -> None:
    c5 = CASE_BY_ID["spec_05_compile_roundtrip_14b_32b_70b_presets"]
    for raw_spec in c5["input"]["specs"]:
        comp = recipes.compile_experiment_spec(ExperimentSpec(**raw_spec), target="all")
        exp = c5["expected"][raw_spec["model_id"]]
        assert comp.zero_cu_verified is True
        lora_dto = getattr(comp, "lora", None) or getattr(comp, "lora_summary", None)
        assert lora_dto is not None
        assert lora_dto.trainable_params == exp["trainable_params"]
        if "recommended_in" in exp:
            assert comp.recommended_accelerator in set(exp["recommended_in"])

    c7 = CASE_BY_ID["spec_07_compile_lora_rank_boundary_1_to_512"]
    comp_min = recipes.compile_experiment_spec(ExperimentSpec(**c7["input"]["min_rank"]), target="all")
    comp_max = recipes.compile_experiment_spec(ExperimentSpec(**c7["input"]["max_rank"]), target="all")
    lora_min = getattr(comp_min, "lora", None) or getattr(comp_min, "lora_summary", None)
    lora_max = getattr(comp_max, "lora", None) or getattr(comp_max, "lora_summary", None)
    assert lora_min is not None
    assert lora_max is not None
    assert lora_min.trainable_params == c7["expected"]["min_rank_trainable_params"]
    assert lora_max.trainable_params == c7["expected"]["max_rank_trainable_params"]
    assert comp_min.vram_estimate.kv_cache_bytes == 0
    assert comp_max.vram_estimate.kv_cache_bytes == 0


# ---------------------------------------------------------------------------
# P1-13[QA]: Complete Remaining 10 Golden Scenarios (48/58 -> 58/58 Parity)
# ---------------------------------------------------------------------------


def test_v21_lora_13_hetero_order_independent_max_rank() -> None:
    c = CASE_BY_ID["lora_13_hetero_order_independent_max_rank"]
    inp, exp = c["input"], c["expected"]
    specs_fwd = [
        {"num_layers": 1, "d_in": m["d_in"], "d_out": m["d_out"], "rank": m["rank"]}
        for layer in inp["layers"]
        for m in layer["modules"]
    ]
    specs_rev = list(reversed(specs_fwd))
    res_fwd = juicer.compute_lora_math(
        layer_specs=specs_fwd, alpha=float(inp["alpha"]), rs_lora=False
    )
    res_rev = juicer.compute_lora_math(
        layer_specs=specs_rev, alpha=float(inp["alpha"]), rs_lora=False
    )
    res_rs = juicer.compute_lora_math(
        layer_specs=specs_fwd, alpha=float(inp["alpha"]), rs_lora=True
    )

    assert res_fwd["rank"] == exp["ref_rank"] == 32
    assert res_rev["rank"] == exp["ref_rank"] == 32
    assert res_fwd["scaling_factor"] == pytest.approx(exp["scaling_factor"], abs=1e-6)
    assert res_rev["scaling_factor"] == pytest.approx(exp["scaling_factor"], abs=1e-6)
    assert res_rs["scaling_factor"] == pytest.approx(exp["rslora_scaling_factor"], abs=1e-5)
    assert res_fwd["trainable_params"] == res_rev["trainable_params"] == exp["trainable_params"]
    assert res_fwd["target_layer_params"] == exp["target_base_params"]
    assert res_fwd["adapter_bf16_bytes"] == exp["adapter_bf16_bytes"]
    assert res_fwd["adapter_bf16_mib"] == pytest.approx(exp["adapter_bf16_mib"], abs=1e-4)


def test_v21_vram_12_full_ft_fp32_vs_mixed_precision() -> None:
    c = CASE_BY_ID["vram_12_full_ft_fp32_vs_mixed_precision_optimizer"]
    inp, exp = c["input"], c["expected"]
    total_p = int(inp["total_model_params"])
    params_b = float(inp["params_b"])

    fp32 = juicer.estimate_vram(
        params_b=params_b, total_model_params=total_p, quant="fp32", mode="full"
    )
    bf16 = juicer.estimate_vram(
        params_b=params_b, total_model_params=total_p, quant="bf16", mode="full"
    )
    assert fp32["weights_gib"] == pytest.approx(exp["fp32"]["weights_gib"], abs=1e-4)
    assert fp32["gradients_gib"] == pytest.approx(exp["fp32"]["gradients_gib"], abs=1e-4)
    assert fp32["optimizer_gib"] == pytest.approx(exp["fp32"]["optimizer_gib"], abs=1e-4)
    assert bf16["weights_gib"] == pytest.approx(exp["bf16_mixed"]["weights_gib"], abs=1e-4)
    assert bf16["gradients_gib"] == pytest.approx(exp["bf16_mixed"]["gradients_gib"], abs=1e-4)
    assert bf16["optimizer_gib"] == pytest.approx(exp["bf16_mixed"]["optimizer_gib"], abs=1e-4)
    # Conservation: both FP32 (4+4+8=16B) and BF16 mixed (2+2+12=16B) total 16 bytes/param
    fp32_state = fp32["weights_gib"] + fp32["gradients_gib"] + fp32["optimizer_gib"]
    bf16_state = bf16["weights_gib"] + bf16["gradients_gib"] + bf16["optimizer_gib"]
    assert fp32_state == pytest.approx(bf16_state, abs=1e-3)


def test_v21_vram_13_14b_32b_70b_nf4_lora_5gpu_parity() -> None:
    c = CASE_BY_ID["vram_13_14b_32b_70b_nf4_lora_5gpu_parity"]
    inp, exp = c["input"], c["expected"]
    for m in inp["models"]:
        res = juicer.estimate_vram(
            params_b=float(m["params_b"]),
            total_model_params=int(m["total_model_params"]),
            quant=inp["quant"],
            mode=inp["mode"],
            lora_rank=int(inp["lora_rank"]),
            seq_len=int(inp["seq_len"]),
            batch_size=int(inp["batch_size"]),
        )
        e = exp[m["model_id"]]
        assert res["weights_gib"] == pytest.approx(e["weights_gib"], abs=1e-4)
        compat = {g["id"]: g["status"] for g in res["gpu_compat"]}
        assert compat == e["gpu_status"]


def test_v21_vram_18_exact_trainable_params_passthrough() -> None:
    c = CASE_BY_ID["vram_18_exact_trainable_params_passthrough_lora_vram"]
    inp, exp = c["input"], c["expected"]
    res = juicer.estimate_vram(
        params_b=int(inp["total_model_params"]) / 1e9,
        total_model_params=int(inp["total_model_params"]),
        trainable_params=int(inp["trainable_params"]),
        quant=inp["quant"],
        mode=inp["mode"],
        lora_rank=int(inp["lora_rank"]),
    )
    assert int(inp["trainable_params"]) * 4 == exp["grad_fp32_bytes"]
    assert int(inp["trainable_params"]) * 8 == exp["adamw_moments_bytes"]
    assert res["gradients_gib"] == pytest.approx(exp["grad_fp32_gib"], abs=1e-4)
    assert res["optimizer_gib"] == pytest.approx(exp["adamw_moments_gib"], abs=1e-4)


def test_v21_vram_19_fp8_bf16_tristate_5gpu_compat() -> None:
    c = CASE_BY_ID["vram_19_fp8_bf16_tristate_5gpu_compat"]
    exp = c["expected"]
    bf16_res = juicer.estimate_vram(params_b=7.0, quant="bf16", mode="inference")
    fp8_res = juicer.estimate_vram(params_b=7.0, quant="fp8", mode="inference")
    bf16_ok = {g["id"]: (g["status"] != "unsupported") for g in bf16_res["gpu_compat"]}
    fp8_ok = {g["id"]: (g["status"] != "unsupported") for g in fp8_res["gpu_compat"]}
    assert bf16_ok == exp["supports_bf16"]
    assert fp8_ok == exp["supports_fp8"]


def test_v21_vram_20_fallback_chain_3state_semantics() -> None:
    c = CASE_BY_ID["vram_20_fallback_chain_3state_semantics"]
    inp, exp = c["input"], c["expected"]
    req = inp["requested_accelerator"]
    for case in inp["cases"]:
        actual = allocation_policy.build_fallback_candidates(
            requested_accelerator=req,
            auto_fallback=bool(case["auto_fallback"]),
            fallback_chain=case["fallback_chain"],
            allow_higher_cost_fallback=bool(case["allow_higher"]),
            max_rate_per_hour=case.get("max_rate_per_hour"),
        )
        assert actual == exp[case["key"]]


def test_v21_diff_10_distilled_nfe_cfg_validation() -> None:
    c = CASE_BY_ID["diff_10_distilled_nfe_cfg_validation"]
    checks = c["input"]["checks"]
    exp = c["expected"]
    actual_nfe_per_step: list[int] = []
    actual_total_nfe: list[int] = []
    actual_valid: list[bool] = []

    for item in checks:
        steps = int(item["steps"])
        cfg = float(item["cfg"])
        nfe_per_step = 2 if cfg > 1.0 else 1
        actual_nfe_per_step.append(nfe_per_step)
        actual_total_nfe.append(steps * nfe_per_step)
        is_distilled = str(item["preset"]).startswith("distilled")
        try:
            ExperimentSpec(
                model_id="stabilityai/sdxl-turbo" if is_distilled else "stabilityai/stable-diffusion-xl-base-1.0",
                task_type="diffusion_image",
                diffusion_family="sdxl",
                diffusion_steps=steps,
                diffusion_cfg=cfg,
                nfe_one_distilled=(item["preset"] in {"distilled_nfe1", "distilled_cfg_gt_1"}),
            )
            actual_valid.append(True)
        except ValueError:
            actual_valid.append(False)

    assert actual_nfe_per_step == exp["nfe_per_step"]
    assert actual_total_nfe == exp["total_nfe"]
    assert actual_valid == exp["distilled_cfg_valid"]


def test_v21_diff_11_5gpu_diffusion_vram_gate_parity() -> None:
    c = CASE_BY_ID["diff_11_5gpu_diffusion_vram_gate_parity"]
    inp, exp = c["input"], c["expected"]
    for key, task_type, model_id in (
        ("sdxl", "diffusion_image", "stabilityai/stable-diffusion-xl-base-1.0"),
        ("flux", "diffusion_image", "black-forest-labs/FLUX.1-dev"),
        ("video49", "diffusion_video", "Wan-AI/Wan2.1-T2V-14B"),
    ):
        cfg = inp[key]
        vram_gib = juicer.compute_diffusion_vram_gib(
            cfg["family"], cfg["width"], cfg["height"], cfg["frames"], cfg["cfg"]
        )
        assert vram_gib == pytest.approx(exp[f"{key}_vram_gib"], abs=1e-4)
        compiled = recipes.compile_experiment_spec(
            ExperimentSpec(
                model_id=model_id,
                task_type=task_type,
                diffusion_family=cfg["family"],
                diffusion_width=cfg["width"],
                diffusion_height=cfg["height"],
                diffusion_frames=cfg["frames"],
                diffusion_steps=20,
                diffusion_cfg=cfg["cfg"],
            ),
            target="all",
        )
        allowed = {
            g.id: (g.status not in {"insufficient", "unsupported"})
            for g in compiled.vram_estimate.gpu_compat
        }
        assert allowed == exp[f"{key}_allowed"]


def test_v21_jsonl_07_exact_vs_normalized_dup_and_sharegpt_model_role() -> None:
    c = CASE_BY_ID["jsonl_07_exact_vs_normalized_dup_and_sharegpt_model_role"]
    inp, exp = c["input"], c["expected"]
    raw_lines = list(inp["lines"])
    raw_text = "\n".join(raw_lines) + ("\n" if inp.get("trailing_newline") else "")

    rep = datasets.validate_dataset_content(inp["format"], raw_text)
    assert rep["valid"] is True
    assert rep["total_rows"] == exp["total_lines"]
    assert rep["valid_rows"] == exp["valid_count"]

    def _norm(s: str) -> str:
        return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).strip()).lower()

    exact_seen: set[str] = set()
    norm_seen: set[str] = set()
    kept, exact_dups, norm_dups = [], [], []
    for line_no, raw in enumerate(raw_lines, start=1):
        obj = json.loads(raw)
        convs = obj["conversations"]
        assert any((t.get("from") or t.get("role")) == "model" for t in convs)
        exact_key = json.dumps(convs, sort_keys=True, ensure_ascii=False)
        norm_key = "\n".join(
            f"{_norm(str(t.get('from') or t.get('role') or ''))}:{_norm(str(t.get('value') or t.get('content') or ''))}"
            for t in convs
        )
        if exact_key in exact_seen:
            exact_dups.append(line_no)
        elif norm_key in norm_seen:
            norm_dups.append(line_no)
        else:
            exact_seen.add(exact_key)
            norm_seen.add(norm_key)
            kept.append(line_no)

    assert len(kept) == exp["unique_count"]
    assert len(exact_dups) == exp["exact_duplicate_count"]
    assert len(norm_dups) == exp["normalized_duplicate_count"]
    assert kept == exp["kept_source_line_ids"]
    assert exact_dups == exp["exact_duplicate_line_ids"]
    assert norm_dups == exp["normalized_duplicate_line_ids"]


def test_v21_spec_06_compile_sim_only_task_queue_ineligible() -> None:
    c = CASE_BY_ID["spec_06_compile_sim_only_task_queue_ineligible"]
    inp, exp = c["input"], c["expected"]
    spec = ExperimentSpec(**inp)
    comp = recipes.compile_experiment_spec(spec, target="all")
    assert comp.zero_cu_verified is True
    assert comp.task_type == exp["task_type"] == "inference"
    assert comp.queue_eligible is exp["queue_eligible"] is False
    assert comp.job_type is None
    assert (comp.blocking_reason is not None) is exp["blocking_reason_not_null"]
    assert (comp.vram_estimate.kv_cache_bytes > 0) is exp["kv_cache_bytes_gt_zero"]


def test_golden_math_covers_all_58_fixture_ids() -> None:
    """Manifest coverage guard: every single case ID in golden_math_v2.json MUST be exercised here."""
    src = Path(__file__).read_text(encoding="utf-8")
    missing = [cid for cid in CASE_BY_ID if f'"{cid}"' not in src and f"'{cid}'" not in src]
    assert not missing, f"Unexercised golden_math_v2.json fixture IDs ({len(missing)}): {missing}"
    assert len(CASE_BY_ID) == 58
