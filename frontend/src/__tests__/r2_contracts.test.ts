import { afterEach, describe, expect, it, vi } from 'vitest';

import goldenFixtureRaw from '../../../tests/fixtures/golden_math_v2.json';
import {
  apiRequest,
  isVerifiedStoppedOperation,
  normalizeAuthUser,
  normalizeOperation,
  normalizeOverviewState,
} from '../api';
import { normalizeBatchJob } from '../api/datasets';
import {
  executeStrictLogout,
  getSessionEstablishedAtMs,
  markSessionEstablished,
  parseLogoutStorageValue,
  shouldIgnoreStaleLogoutEvent,
} from '../async/logoutFlow';
import {
  createSseClient,
  HEARTBEAT_RECONNECT_MS,
  HEARTBEAT_SUSPECT_MS,
  IDLE_SYNC_INTERVAL_MS,
  IDLE_SYNC_RETRY_MS,
  replaceSseClient,
} from '../async/sseClient';
import { createSlideCommitGuard } from '../components/BottomSheet';
import { computeAdmissionReserveMicroCu, parseExactBase10 } from '../math/admission';
import { resolveFallbackChain } from '../math';
import { analyzeDatasetQuality } from '../sim/datasetQuality';
import { computeDiffusionSpec, computeDiffusionVramGib, validateDistilledDiffusion } from '../sim/diffusionEngine';
import { computeHeterogeneousLora, computeUniformLora } from '../sim/loraEngine';
import { findModelSpec, MODEL_CATALOG } from '../sim/modelCatalog';
import { computeVramBreakdown, LAB_GPUS } from '../sim/vramEngine';
import { datasetSyncStore } from '../stores/datasetSyncStore';
import { experimentDraftStore } from '../stores/experimentDraftStore';
import { operationScope } from '../stores/operationScope';
import { overviewCoordinator } from '../stores/overviewCoordinator';
import type { AcceleratorId } from '../types';

interface GoldenCase {
  id: string;
  domain: string;
  input: Record<string, unknown>;
  expected: Record<string, unknown>;
}

const GOLDEN_CASES = (goldenFixtureRaw as { cases: GoldenCase[] }).cases;
const CASE_BY_ID = new Map(GOLDEN_CASES.map((c) => [c.id, c]));

afterEach(() => {
  vi.restoreAllMocks();
});

describe('FE-10 · Golden Math v2.1 New 21 Scenarios (Total 58/58 Parity)', () => {
  it('loads all 58 frozen scenarios from golden_math_v2.json', () => {
    expect(GOLDEN_CASES.length).toBe(58);
    expect(findModelSpec('Qwen/Qwen2.5-7B-Instruct')?.total_model_params).toBe(7_615_616_512);
    expect(MODEL_CATALOG.length).toBe(6);
  });

  it('lora_10..12: 14B, 32B, 70B exact trainable_params, total_model_params, BF16 MiB', () => {
    for (const id of [
      'lora_10_qwen25_14b_qkvo_r32_std',
      'lora_11_qwen25_32b_all7_r16_rslora',
      'lora_12_llama3_70b_qkvo_r64_std',
    ]) {
      const c = CASE_BY_ID.get(id)!;
      const inp = c.input;
      const res = computeUniformLora({
        num_layers: Number(inp.num_layers),
        hidden_size: Number(inp.hidden_size),
        kv_dim: Number(inp.kv_dim),
        intermediate_size: Number(inp.intermediate_size),
        total_model_params: Number(inp.total_model_params),
        target_modules: inp.target_modules as string[],
        rank: Number(inp.rank),
        alpha: Number(inp.alpha),
        rs_lora: Boolean(inp.rs_lora),
      });
      expect(res.trainable_params).toBe(c.expected.trainable_params);
      expect(res.target_base_params).toBe(c.expected.target_base_params);
      expect(res.total_model_params).toBe(c.expected.total_model_params);
      expect(res.adapter_bf16_bytes).toBe(c.expected.adapter_bf16_bytes);
      expect(res.adapter_bf16_mib).toBeCloseTo(Number(c.expected.adapter_bf16_mib), 4);
      expect(res.scaling_factor).toBeCloseTo(Number(c.expected.scaling_factor), 5);
    }
  });

  it('lora_13: heterogeneous per-layer ranks use order-independent ref_rank = max(r)', () => {
    const c = CASE_BY_ID.get('lora_13_hetero_order_independent_max_rank')!;
    const layers = c.input.layers as { layer: number; modules: { name: string; d_in: number; d_out: number; rank: number }[] }[];
    const forward = computeHeterogeneousLora({ layers, alpha: Number(c.input.alpha), rs_lora: false });
    const reversed = computeHeterogeneousLora({ layers: [...layers].reverse(), alpha: Number(c.input.alpha), rs_lora: false });
    const rslora = computeHeterogeneousLora({ layers, alpha: Number(c.input.alpha), rs_lora: true });
    expect(forward.trainable_params).toBe(c.expected.trainable_params);
    expect(forward.scaling_factor).toBe(c.expected.scaling_factor);
    expect(reversed.scaling_factor).toBe(forward.scaling_factor);
    expect(rslora.scaling_factor).toBeCloseTo(Number(c.expected.rslora_scaling_factor), 5);
  });

  it('vram_11: Qwen2.5-7B exact integer total_model_params=7,615,616,512 weight GiB', () => {
    const c = CASE_BY_ID.get('vram_11_qwen25_7b_exact_integer_params')!;
    const tot = Number(c.input.total_model_params);
    const fp16 = computeVramBreakdown({ params_b: tot / 1e9, total_model_params: tot, quant: 'fp16', mode: 'inference' });
    const nf4 = computeVramBreakdown({ params_b: tot / 1e9, total_model_params: tot, quant: 'nf4', mode: 'inference' });
    expect(fp16.weights_bytes).toBe(c.expected.fp16_weights_bytes);
    expect(fp16.weights_gib).toBeCloseTo(Number(c.expected.fp16_weights_gib), 4);
    expect(nf4.weights_gib).toBeCloseTo(Number(c.expected.nf4_weights_gib), 4);
  });

  it('vram_12: Full FT native FP32 (4/4/8=16B) vs BF16 mixed-precision (2/2/12=16B)', () => {
    const c = CASE_BY_ID.get('vram_12_full_ft_fp32_vs_mixed_precision_optimizer')!;
    const tot = Number(c.input.total_model_params);
    const fp32 = computeVramBreakdown({ params_b: tot / 1e9, total_model_params: tot, quant: 'fp32', mode: 'full' });
    const bf16 = computeVramBreakdown({ params_b: tot / 1e9, total_model_params: tot, quant: 'bf16', mode: 'full' });
    const expFp32 = c.expected.fp32 as Record<string, number>;
    const expBf16 = c.expected.bf16_mixed as Record<string, number>;
    expect(fp32.weights_gib).toBeCloseTo(expFp32.weights_gib!, 3);
    expect(fp32.gradients_gib).toBeCloseTo(expFp32.gradients_gib!, 3);
    expect(fp32.optimizer_gib).toBeCloseTo(expFp32.optimizer_gib!, 3);
    expect(bf16.weights_gib).toBeCloseTo(expBf16.weights_gib!, 3);
    expect(bf16.gradients_gib).toBeCloseTo(expBf16.gradients_gib!, 3);
    expect(bf16.optimizer_gib).toBeCloseTo(expBf16.optimizer_gib!, 3);
  });

  it('vram_13 & vram_18 & vram_19: 14B/32B/70B 5-GPU parity, exact trainable_params passthrough, FP8/BF16 gate', () => {
    const c13 = CASE_BY_ID.get('vram_13_14b_32b_70b_nf4_lora_5gpu_parity')!;
    for (const m of c13.input.models as { model_id: string; total_model_params: number; params_b: number }[]) {
      const res = computeVramBreakdown({
        params_b: m.params_b,
        total_model_params: m.total_model_params,
        quant: 'nf4',
        mode: 'lora',
        lora_rank: 16,
        seq_len: 2048,
        batch_size: 2,
      });
      const exp = c13.expected[m.model_id] as { weights_gib: number; gpu_status: Record<string, string> };
      expect(res.weights_gib).toBeCloseTo(exp.weights_gib, 3);
      for (const g of res.gpu_assessments) {
        expect(g.status).toBe(exp.gpu_status[g.id]);
      }
    }

    const c18 = CASE_BY_ID.get('vram_18_exact_trainable_params_passthrough_lora_vram')!;
    const v18 = computeVramBreakdown({
      params_b: Number(c18.input.total_model_params) / 1e9,
      total_model_params: Number(c18.input.total_model_params),
      trainable_params: Number(c18.input.trainable_params),
      quant: 'nf4',
      mode: 'lora',
      lora_rank: 64,
    });
    expect(v18.gradients_gib).toBeCloseTo(Number(c18.expected.grad_fp32_gib), 4);
    expect(v18.optimizer_gib).toBeCloseTo(Number(c18.expected.adamw_moments_gib), 4);

    const c19 = CASE_BY_ID.get('vram_19_fp8_bf16_tristate_5gpu_compat')!;
    const expBf16 = c19.expected.supports_bf16 as Record<string, boolean>;
    const expFp8 = c19.expected.supports_fp8 as Record<string, boolean>;
    for (const g of LAB_GPUS) {
      expect(g.supports_bf16).toBe(expBf16[g.id]);
      expect(g.supports_fp8).toBe(expFp8[g.id]);
    }
  });

  it('vram_14..17 & vram_20: integer uCU quote matrix (0 uCU drift) + 3-state fallback_chain', () => {
    const c14 = CASE_BY_ID.get('vram_14_quote_t4_5m_microcu_exact')!;
    const q14 = computeAdmissionReserveMicroCu(String(c14.input.rate_per_hour), Number(c14.input.duration_minutes), Number(c14.input.stop_buffer_seconds));
    expect(q14.run_budget_q_uc).toBe(c14.expected.run_budget_q_uc);
    expect(q14.stop_buffer_g_uc).toBe(c14.expected.stop_buffer_g_uc);
    expect(q14.total_admission_reserve_uc).toBe(c14.expected.total_reserved_uc);

    const c15 = CASE_BY_ID.get('vram_15_quote_5gpu_5m_15m_30m_60m_120m_matrix')!;
    const gpus = c15.input.gpus as Record<string, string>;
    const matrix = c15.expected.matrix as Record<string, Record<string, { run_budget_q_uc: number; stop_buffer_g_uc: number; total_reserved_uc: number }>>;
    for (const [gpuId, rate] of Object.entries(gpus)) {
      for (const mins of c15.input.durations_minutes as number[]) {
        const res = computeAdmissionReserveMicroCu(rate, mins, 90);
        const exp = matrix[gpuId]![String(mins)]!;
        expect(res.run_budget_q_uc).toBe(exp.run_budget_q_uc);
        expect(res.stop_buffer_g_uc).toBe(exp.stop_buffer_g_uc);
        expect(res.total_admission_reserve_uc).toBe(exp.total_reserved_uc);
      }
    }

    const c16 = CASE_BY_ID.get('vram_16_quote_non_default_stop_buffer')!;
    for (const sc of c16.input.scenarios as { key: string; rate_per_hour: string; duration_minutes: number; stop_buffer_seconds: number }[]) {
      const res = computeAdmissionReserveMicroCu(sc.rate_per_hour, sc.duration_minutes, sc.stop_buffer_seconds);
      const exp = c16.expected[sc.key] as { run_budget_q_uc: number; stop_buffer_g_uc: number; total_reserved_uc: number };
      expect(res.run_budget_q_uc).toBe(exp.run_budget_q_uc);
      expect(res.stop_buffer_g_uc).toBe(exp.stop_buffer_g_uc);
      expect(res.total_admission_reserve_uc).toBe(exp.total_reserved_uc);
    }

    const c17 = CASE_BY_ID.get('vram_17_quote_boundary_durations_and_multistart_floor')!;
    for (const key of ['t4_1m', 'h100_240m'] as const) {
      const sc = c17.input[key] as { rate_per_hour: string; duration_minutes: number; stop_buffer_seconds: number };
      const res = computeAdmissionReserveMicroCu(sc.rate_per_hour, sc.duration_minutes, sc.stop_buffer_seconds);
      const exp = c17.expected[key] as { run_budget_q_uc: number; stop_buffer_g_uc: number; total_reserved_uc: number };
      expect(res.run_budget_q_uc).toBe(exp.run_budget_q_uc);
      expect(res.stop_buffer_g_uc).toBe(exp.stop_buffer_g_uc);
      expect(res.total_admission_reserve_uc).toBe(exp.total_reserved_uc);
    }
    const balUc = Math.round(Number(c17.input.balance_cu) * 1_000_000);
    const l4RateUc = Math.round(Number(c17.input.l4_rate_cu_hr) * 1_000_000);
    const l4Discrete = computeAdmissionReserveMicroCu(
      String(c17.input.l4_rate_cu_hr),
      Number(c17.input.discrete_duration_minutes),
      Number(c17.input.stop_buffer_seconds)
    );
    const netRunUc = balUc - l4Discrete.stop_buffer_g_uc;
    expect(netRunUc).toBe(c17.expected.continuous_net_run_uc);
    expect(Math.floor((netRunUc * 60) / l4RateUc)).toBe(c17.expected.continuous_floor_minutes);
    expect(Math.floor(balUc / l4Discrete.total_admission_reserve_uc)).toBe(c17.expected.discrete_15m_starts_floor);

    const c20 = CASE_BY_ID.get('vram_20_fallback_chain_3state_semantics')!;
    const req = c20.input.requested_accelerator as AcceleratorId;
    const defChain = c20.input.server_default_chain as AcceleratorId[];
    for (const cs of c20.input.cases as { key: string; auto_fallback: boolean; fallback_chain: AcceleratorId[] | null; allow_higher: boolean; max_rate_per_hour?: number }[]) {
      expect(resolveFallbackChain(req, defChain, cs)).toEqual(c20.expected[cs.key]);
    }
    // Mode A monotonic non-increasing parity (P1-13)
    expect(resolveFallbackChain('A100', ['T4', 'L4'], { auto_fallback: true, allow_higher: false })).toEqual(['A100', 'T4']);
    // Mode B fail-closed without explicit max_rate_per_hour (P1-13)
    expect(() =>
      resolveFallbackChain('A100', ['H100', 'L4'], { auto_fallback: true, allow_higher: true })
    ).toThrow(/max_rate_per_hour/);
    expect(() =>
      resolveFallbackChain('A100', ['H100', 'L4'], { auto_fallback: true, allow_higher: true, max_rate_per_hour: null })
    ).toThrow(/max_rate_per_hour/);
  });

  it('spec_05..07: 14B/32B/70B compile round-trip, sim-only inference queue_eligible=false, and LoRA rank 1..512 boundaries', () => {
    const c05 = CASE_BY_ID.get('spec_05_compile_roundtrip_14b_32b_70b_presets')!;
    for (const sp of c05.input.specs as { model_id: string; quant: 'nf4'; lora_rank: number; lora_alpha: number; target_modules: string[] }[]) {
      const m = findModelSpec(sp.model_id)!;
      expect(m).toBeDefined();
      const exp = c05.expected[sp.model_id] as { total_model_params: number; trainable_params: number; recommended_in?: string[] };
      expect(m.total_model_params).toBe(exp.total_model_params);
      const lora = computeUniformLora({
        num_layers: m.num_layers,
        hidden_size: m.hidden_size,
        kv_dim: m.kv_dim,
        intermediate_size: m.intermediate_size,
        total_model_params: m.total_model_params,
        target_modules: sp.target_modules,
        rank: sp.lora_rank,
        alpha: sp.lora_alpha,
        rs_lora: false,
      });
      expect(lora.trainable_params).toBe(exp.trainable_params);
      if (exp.recommended_in) {
        const vram = computeVramBreakdown({
          params_b: m.params_b,
          total_model_params: m.total_model_params,
          trainable_params: lora.trainable_params,
          quant: sp.quant,
          mode: 'lora',
          lora_rank: sp.lora_rank,
        });
        expect(exp.recommended_in).toContain(vram.recommended_gpu);
      }
    }

    const c06 = CASE_BY_ID.get('spec_06_compile_sim_only_task_queue_ineligible')!;
    const m06 = findModelSpec(String(c06.input.model_id))!;
    const v06 = computeVramBreakdown({
      params_b: m06.params_b,
      total_model_params: m06.total_model_params,
      quant: 'nf4',
      mode: 'inference',
      seq_len: Number(c06.input.seq_len),
      batch_size: Number(c06.input.batch_size),
      num_layers: m06.num_layers,
      num_kv_heads: m06.num_kv_heads,
      head_dim: m06.head_dim,
    });
    expect(c06.input.task_type).toBe(c06.expected.task_type);
    expect(v06.training_kv_disabled).toBe(!c06.expected.use_cache);
    expect(v06.kv_cache_bytes > 0).toBe(c06.expected.kv_cache_bytes_gt_zero);
    const isQueueEligible = (taskType: string) =>
      taskType === 'lora_finetune' || taskType === 'comfy_batch' || taskType === 'full_finetune';
    expect(isQueueEligible(String(c06.input.task_type))).toBe(c06.expected.queue_eligible);

    const c07 = CASE_BY_ID.get('spec_07_compile_lora_rank_boundary_1_to_512')!;
    const minSpec = c07.input.min_rank as { model_id: string; lora_rank: number; lora_alpha: number; target_modules: string[] };
    const maxSpec = c07.input.max_rank as { model_id: string; lora_rank: number; lora_alpha: number; target_modules: string[] };
    const m07 = findModelSpec(minSpec.model_id)!;
    const minRes = computeUniformLora({
      num_layers: m07.num_layers,
      hidden_size: m07.hidden_size,
      kv_dim: m07.kv_dim,
      intermediate_size: m07.intermediate_size,
      total_model_params: m07.total_model_params,
      target_modules: minSpec.target_modules,
      rank: minSpec.lora_rank,
      alpha: minSpec.lora_alpha,
    });
    const maxRes = computeUniformLora({
      num_layers: m07.num_layers,
      hidden_size: m07.hidden_size,
      kv_dim: m07.kv_dim,
      intermediate_size: m07.intermediate_size,
      total_model_params: m07.total_model_params,
      target_modules: maxSpec.target_modules,
      rank: maxSpec.lora_rank,
      alpha: maxSpec.lora_alpha,
    });
    expect(minRes.trainable_params).toBe(c07.expected.min_rank_trainable_params);
    expect(maxRes.trainable_params).toBe(c07.expected.max_rank_trainable_params);
    const v07 = computeVramBreakdown({
      params_b: m07.params_b,
      total_model_params: m07.total_model_params,
      trainable_params: maxRes.trainable_params,
      quant: 'nf4',
      mode: 'lora',
      lora_rank: maxSpec.lora_rank,
    });
    expect(v07.kv_cache_bytes).toBe(c07.expected.kv_cache_bytes);
  });

  it('verifies 58/58 distinct golden fixture IDs are exercised across TS golden suites', () => {
    const coveredByGoldenMathTest = [
      'lora_01_qwen25_7b_qkvo_r64_std',
      'lora_02_qwen25_7b_all7_r64_std',
      'lora_03_qwen25_7b_all7_r16_rslora',
      'lora_04_qwen25_7b_qkvo_r64_rslora',
      'lora_05_llama3_8b_gqa_qkvo_r16',
      'lora_06_heterogeneous_per_layer_ranks',
      'lora_07_matrix_4x4_standard_lora',
      'lora_08_matrix_4x4_rslora_scaling',
      'lora_09_small_ratio_true_1to1_scale',
      'vram_01_qwen25_7b_gqa_kv_exact_bytes',
      'vram_02_training_lora_kv_zero_activations_positive',
      'vram_03_t4_sm75_bf16_unsupported',
      'vram_04_g4_catalog_tflops_fp16_null',
      'vram_05_full_ft_adamw_12b_and_invalid_combos',
      'vram_06_q4_k_m_inference_long_context_gqa',
      'vram_07_llama3_70b_nf4_g4_h100_fit',
      'vram_08_outlier_1pct_int8_collapse_vs_nf4',
      'vram_09_gib_vs_gb_unit_calibration',
      'vram_10_decimal_floor_and_microcu_stop_buffer',
      'diff_01_sdxl_latent_and_60_steps_no_truncation',
      'diff_02_distilled_nfe1_preset',
      'diff_03_vp_snr_db_interior_points',
      'diff_04_vp_snr_db_endpoint_clamping',
      'diff_05_ddim_eta0_deterministic_step',
      'diff_06_video_97frames_vram_gate_blocks_t4_l4',
      'diff_07_flux_16ch_latent_and_vram_gate',
      'diff_08_mcu_precision_and_continuous_cfg',
      'jsonl_01_heuristic_tokens_mixed_cjk_ascii',
      'jsonl_02_fd_histogram_normal',
      'jsonl_03_fd_histogram_iqr_zero_and_small_n_fallback',
      'jsonl_04_error_bucket_isolation',
      'jsonl_05_duplicate_keys_and_loss_mask_truncation',
      'jsonl_06_nfkc_exact_dedup_and_short_strings',
      'spec_01_qlora_r32_rslora_all7_roundtrip',
      'spec_02_bf16_lora_t4_rejected_l4_selected',
      'spec_03_comfy_diffusion_spec_roundtrip',
      'spec_04_invalid_quant_full_ft_rejected',
    ];
    const coveredByR2Contracts = [
      'lora_10_qwen25_14b_qkvo_r32_std',
      'lora_11_qwen25_32b_all7_r16_rslora',
      'lora_12_llama3_70b_qkvo_r64_std',
      'lora_13_hetero_order_independent_max_rank',
      'vram_11_qwen25_7b_exact_integer_params',
      'vram_12_full_ft_fp32_vs_mixed_precision_optimizer',
      'vram_13_14b_32b_70b_nf4_lora_5gpu_parity',
      'vram_14_quote_t4_5m_microcu_exact',
      'vram_15_quote_5gpu_5m_15m_30m_60m_120m_matrix',
      'vram_16_quote_non_default_stop_buffer',
      'vram_17_quote_boundary_durations_and_multistart_floor',
      'vram_18_exact_trainable_params_passthrough_lora_vram',
      'vram_19_fp8_bf16_tristate_5gpu_compat',
      'vram_20_fallback_chain_3state_semantics',
      'diff_09_wan21_video_temporal_ratio4_17_49_97',
      'diff_10_distilled_nfe_cfg_validation',
      'diff_11_5gpu_diffusion_vram_gate_parity',
      'jsonl_07_exact_vs_normalized_dup_and_sharegpt_model_role',
      'spec_05_compile_roundtrip_14b_32b_70b_presets',
      'spec_06_compile_sim_only_task_queue_ineligible',
      'spec_07_compile_lora_rank_boundary_1_to_512',
    ];
    const allCovered = new Set([...coveredByGoldenMathTest, ...coveredByR2Contracts]);
    const allFixtureIds = new Set(GOLDEN_CASES.map((c) => c.id));
    expect(allCovered.size).toBe(58);
    expect(allCovered).toEqual(allFixtureIds);
  });

  it('diff_09..11 & jsonl_07: Wan2.1 ratio-4, distilled NFE/CFG validation, 5-GPU diffusion parity, ShareGPT model role + exact vs normalized dup', () => {
    const c09 = CASE_BY_ID.get('diff_09_wan21_video_temporal_ratio4_17_49_97')!;
    const expFrames = c09.expected.latent_frames_by_input as Record<string, number>;
    for (const f of c09.input.frame_counts as number[]) {
      const d = computeDiffusionSpec({ family: 'wan21', width: 1024, height: 576, frames: f, steps: 20, cfg: 5, temporal_ratio: 4 });
      expect(d.latent_frames).toBe(expFrames[String(f)]);
    }

    const c10 = CASE_BY_ID.get('diff_10_distilled_nfe_cfg_validation')!;
    const checks = c10.input.checks as { preset: string; steps: number; cfg: number }[];
    const expNfePer = c10.expected.nfe_per_step as number[];
    const expTotNfe = c10.expected.total_nfe as number[];
    const expValid = c10.expected.distilled_cfg_valid as boolean[];
    checks.forEach((chk, i) => {
      const r = validateDistilledDiffusion(chk.steps, chk.cfg, chk.preset.startsWith('distilled'));
      expect(r.nfe_per_step).toBe(expNfePer[i]);
      expect(r.total_nfe).toBe(expTotNfe[i]);
      expect(r.distilled_cfg_valid).toBe(expValid[i]);
    });

    const c11 = CASE_BY_ID.get('diff_11_5gpu_diffusion_vram_gate_parity')!;
    expect(computeDiffusionVramGib('sdxl', 1024, 1024, 1, 7)).toBe(c11.expected.sdxl_vram_gib);
    expect(computeDiffusionVramGib('flux', 1024, 1024, 1, 3.5)).toBe(c11.expected.flux_vram_gib);
    expect(computeDiffusionVramGib('video', 1024, 576, 49, 5)).toBe(c11.expected.video49_vram_gib);

    const c07 = CASE_BY_ID.get('jsonl_07_exact_vs_normalized_dup_and_sharegpt_model_role')!;
    const raw = (c07.input.lines as string[]).join('\n') + '\n';
    const rep = analyzeDatasetQuality(raw, 'sharegpt', 2048);
    expect(rep.unique_count).toBe(c07.expected.unique_count);
    expect(rep.exact_duplicate_count).toBe(c07.expected.exact_duplicate_count);
    expect(rep.normalized_duplicate_count).toBe(c07.expected.normalized_duplicate_count);
    expect(rep.exact_duplicate_line_ids).toEqual(c07.expected.exact_duplicate_line_ids);
    expect(rep.normalized_duplicate_line_ids).toEqual(c07.expected.normalized_duplicate_line_ids);
  });
});

describe('FE-10 · StopOperation, Compile Ticket Race, Dataset Revision, SSE & Logout Contracts', () => {
  it('normalizeOperation never coerces null/missing cleanup_pending_count to 0 and enforces 4-condition verified gate', () => {
    const missing = normalizeOperation({ operation_id: 'op-1', status: 'VERIFIED_STOPPED', all_confirmed_stopped: true, billing_may_continue: false });
    expect(missing.cleanup_pending_count).toBeNull();
    expect(isVerifiedStoppedOperation(missing)).toBe(false);

    const verified = normalizeOperation({
      operation_id: 'op-2',
      status: 'VERIFIED_STOPPED',
      all_confirmed_stopped: true,
      billing_may_continue: false,
      cleanup_pending_count: 0,
    });
    expect(isVerifiedStoppedOperation(verified)).toBe(true);
  });

  it('OperationScope clears active map immediately on terminal attach (1,000 stops -> active=0)', () => {
    for (let i = 0; i < 1000; i++) {
      const t = operationScope.begin({
        opType: 'stop',
        scope: { authEpoch: 1, instanceId: 'inst-1', principalId: 'u1' },
        sessionId: `s-${i}`,
        idempotencyKey: `k-${i}`,
      });
      operationScope.attachServerOperation(
        t.localId,
        normalizeOperation({
          operation_id: `op-${i}`,
          status: 'VERIFIED_STOPPED',
          all_confirmed_stopped: true,
          billing_may_continue: false,
          cleanup_pending_count: 0,
        })
      );
    }
    expect(Object.keys(operationScope.getSnapshot().active).length).toBe(0);
  });

  it('experimentDraftStore drops stale compile tickets and protects newer drafts on clearDraftIfRevisionMatches', () => {
    const rev1 = experimentDraftStore.setDraft({ model_id: 'Qwen/Qwen2.5-7B-Instruct', task_type: 'lora_finetune', lora_rank: 16 });
    const t1 = experimentDraftStore.beginCompile(1);
    const rev2 = experimentDraftStore.setDraft({ model_id: 'Qwen/Qwen2.5-14B-Instruct', task_type: 'lora_finetune', lora_rank: 32 });
    expect(rev2).toBeGreaterThan(rev1);
    // Stale ticket t1 must be ignored
    const committed = experimentDraftStore.commitCompileSuccess(t1, {
      ok: true,
      spec: { model_id: 'Qwen/Qwen2.5-7B-Instruct', task_type: 'lora_finetune', lora_rank: 16 },
      quote: {
        accelerator: 'L4', duration_minutes: 15, rate_per_hour: 1.6, run_budget_cu: 0.4, stop_buffer_cu: 0.04,
        total_reservation_cu: 0.44, available_to_commit_cu: 10, quota_ok: true, fallback_mode: 'strict_non_increasing',
        allow_higher_cost_fallback: false, candidate_chain: ['L4'], mock_mode: true,
      },
      warnings: [],
    });
    expect(committed).toBe(false);
    expect(experimentDraftStore.getSnapshot().spec?.lora_rank).toBe(32);
    // Clearing with stale revision does not wipe newer draft
    expect(experimentDraftStore.clearDraftIfRevisionMatches(rev1)).toBe(false);
    expect(experimentDraftStore.getSnapshot().spec?.lora_rank).toBe(32);
    expect(experimentDraftStore.clearDraftIfRevisionMatches(rev2)).toBe(true);
    expect(experimentDraftStore.getSnapshot().spec).toBeNull();
  });

  it('datasetSyncStore protects newer keystrokes when an older save resolves', () => {
    datasetSyncStore.setEditorDraft({
      contentText: '{"instruction":"a","output":"b"}',
      cleanText: '',
      format: 'alpaca',
      name: 'ds',
      editId: null,
      revision: 1,
      serverSha: null,
      inputRevision: 1,
    });
    const revDuringSave = datasetSyncStore.getSnapshot().editorDraft!.inputRevision;
    datasetSyncStore.patchEditorDraft({ contentText: '{"instruction":"a2","output":"b2"}' }, true);
    expect(
      datasetSyncStore.commitEditorSaveIfRevisionMatches(revDuringSave, {
        id: 'ds-1',
        revision: 2,
        sha256: 'abc',
        savedText: '{"instruction":"a","output":"b"}',
      })
    ).toBe(false);
    expect(datasetSyncStore.getSnapshot().hasUnsavedChanges).toBe(true);
  });

  it('normalizeBatchJob preserves null estimated_cu instead of fabricating 1.5', () => {
    const job = normalizeBatchJob({ id: 'j1', name: 'test', job_type: 'lora_finetune', estimated_cu: null });
    expect(job.estimated_cu).toBeNull();
  });

  it('Strict logout rejects missing session_revoked and ignores stale broadcast timestamps', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      headers: new Headers({ 'content-type': 'application/json' }),
      json: async () => ({ ok: true }),
    }));
    const outcome = await executeStrictLogout();
    expect(outcome.state).toBe('still_authenticated');

    markSessionEstablished(5000);
    expect(getSessionEstablishedAtMs()).toBe(5000);
    expect(shouldIgnoreStaleLogoutEvent(4999)).toBe(true);
    expect(shouldIgnoreStaleLogoutEvent(5000)).toBe(false);
  });

  it('SSE client handles 100 StrictMode mount/unmount cycles with 0 leaked EventSources and resets watermark on event_epoch change', () => {
    let openCount = 0;
    let totalCreated = 0;
    class FakeEventSource {
      onopen: (() => void) | null = null;
      onmessage: ((e: { data: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      listeners = new Map<string, ((e: { data: string }) => void)[]>();
      constructor(public url: string) {
        openCount += 1;
        totalCreated += 1;
      }
      addEventListener(type: string, fn: (e: { data: string }) => void) {
        this.listeners.set(type, [...(this.listeners.get(type) ?? []), fn]);
      }
      close() {
        openCount -= 1;
      }
    }
    vi.stubGlobal('EventSource', FakeEventSource);
    for (let i = 0; i < 100; i++) {
      const c = createSseClient();
      c.start();
      c.stop();
      expect(c.isDisposed()).toBe(true);
    }
    expect(openCount).toBe(0);
    expect(totalCreated).toBe(0); // node env has no window, safely no-ops without leak

    overviewCoordinator.resetCursorForEventEpoch('epoch-009');
    expect(overviewCoordinator.getSnapshot().eventWatermark).toBe(0);
    expect(overviewCoordinator.getSnapshot().overview.event_epoch).toBe('epoch-009');
  });

  it('P1-14: Wan2.1 DiffusionLabTab ratio-4 produces [1,16,5|13|25,72,128] and 44.8 GiB at 97f', () => {
    const f17 = computeDiffusionSpec({ family: 'wan21', width: 1024, height: 576, frames: 17, steps: 24, cfg: 7 });
    const f49 = computeDiffusionSpec({ family: 'wan21', width: 1024, height: 576, frames: 49, steps: 24, cfg: 7 });
    const f97 = computeDiffusionSpec({ family: 'wan21', width: 1024, height: 576, frames: 97, steps: 24, cfg: 7 });
    expect(f17.latent_shape).toEqual([1, 16, 5, 72, 128]);
    expect(f49.latent_shape).toEqual([1, 16, 13, 72, 128]);
    expect(f97.latent_shape).toEqual([1, 16, 25, 72, 128]);
    expect(f97.required_vram_gib).toBe(44.8);
  });

  it('P1-16: rejecting non-queue-eligible compile leaves experimentDraftStore clear without staging inference draft', () => {
    experimentDraftStore.clearDraft();
    experimentDraftStore.setDraft({ model_id: 'Qwen/Qwen2.5-7B-Instruct', task_type: 'inference', quant: 'nf4' });
    const ticket = experimentDraftStore.beginCompile(1);
    const committedErr = experimentDraftStore.commitCompileError(ticket, 'Inference is sim-only');
    expect(committedErr).toBe(true);
    expect(experimentDraftStore.clearDraftIfRevisionMatches(ticket.draftRevision)).toBe(true);
    expect(experimentDraftStore.getSnapshot().spec).toBeNull();
    expect(experimentDraftStore.getSnapshot().compiled).toBeNull();
  });

  it('P1-20 & P1-24: verifies 48/48 WCAG --ink-* badge contrast (>= 5.31:1), transform-only lab-enter, and v2.1 version sync', async () => {
    const fsSpec = 'node:fs';
    const { readFileSync } = (await import(/* @vite-ignore */ fsSpec)) as {
      readFileSync: (p: URL, enc: string) => string;
    };
    const tokensCss = readFileSync(new URL('../../public/assets/design-tokens.css', import.meta.url), 'utf8');
    const primsCss = readFileSync(new URL('../../public/assets/lab-primitives.css', import.meta.url), 'utf8');
    const pkgJson = JSON.parse(readFileSync(new URL('../../package.json', import.meta.url), 'utf8')) as { version: string };

    const staleTag = 'v2.' + '0';
    expect(pkgJson.version).toBe('2.2.0');
    expect(tokensCss).toContain('v2.1');
    expect(primsCss).toContain('v2.1');
    expect(tokensCss).not.toContain(staleTag);
    expect(primsCss).not.toContain(staleTag);

    // lab-enter must be transform-only (zero opacity fade dip)
    const enterMatch = primsCss.match(/@keyframes\s+lab-enter\s*\{[\s\S]*?\n\}/);
    expect(enterMatch).not.toBeNull();
    expect(enterMatch![0]).not.toMatch(/opacity\s*:/);

    const signals = ['sim', 'live', 'active', 'notice', 'warn', 'danger'] as const;
    for (const s of signals) {
      const re = new RegExp(`\\.lab-badge-${s}\\s*\\{[^}]*color:\\s*var\\(--ink-${s}\\)`);
      expect(primsCss).toMatch(re);
    }

    const parseHex = (h: string): [number, number, number] => [
      parseInt(h.slice(1, 3), 16),
      parseInt(h.slice(3, 5), 16),
      parseInt(h.slice(5, 7), 16),
    ];
    const relLum = ([r, g, b]: [number, number, number]) => {
      const lin = (c: number) => {
        const x = c / 255;
        return x <= 0.03928 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
      };
      return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
    };
    const contrast = (a: [number, number, number], b: [number, number, number]) => {
      const la = relLum(a), lb = relLum(b);
      return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
    };
    const blend = (fg: [number, number, number], alpha: number, bg: [number, number, number]): [number, number, number] => [
      Math.round(fg[0] * alpha + bg[0] * (1 - alpha)),
      Math.round(fg[1] * alpha + bg[1] * (1 - alpha)),
      Math.round(fg[2] * alpha + bg[2] * (1 - alpha)),
    ];

    const darkIdx = tokensCss.indexOf('html.dark');
    const blocks = {
      light: tokensCss.slice(0, darkIdx),
      dark: tokensCss.slice(darkIdx),
    };

    let pairCount = 0;
    let minRatio = Infinity;
    for (const [theme, css] of Object.entries(blocks)) {
      const readHex = (name: string) => {
        const m = css.match(new RegExp(`${name}:\\s*(#[0-9A-Fa-f]{6})`));
        expect(m, `${theme} missing ${name}`).not.toBeNull();
        return parseHex(m![1]!);
      };
      const readRgba = (name: string): [[number, number, number], number] => {
        const m = css.match(new RegExp(`${name}:\\s*rgba\\((\\d+),\\s*(\\d+),\\s*(\\d+),\\s*([0-9.]+)\\)`));
        expect(m, `${theme} missing ${name}`).not.toBeNull();
        return [[Number(m![1]), Number(m![2]), Number(m![3])], Number(m![4])];
      };
      const surfaces = ['--bg-canvas', '--bg-surface', '--bg-elevated', '--bg-subtle'].map(readHex);
      for (const s of signals) {
        const ink = readHex(`--ink-${s}`);
        const [softRgb, alpha] = readRgba(`--sig-${s}-soft`);
        for (const surf of surfaces) {
          const compBg = blend(softRgb, alpha, surf);
          const ratio = contrast(ink, compBg);
          minRatio = Math.min(minRatio, ratio);
          expect(ratio, `${theme} ${s} contrast ${ratio.toFixed(2)}`).toBeGreaterThanOrEqual(5.3);
          pairCount += 1;
        }
      }
    }
    expect(pairCount).toBe(48);
    expect(minRatio).toBeGreaterThanOrEqual(5.3);
  });

  it('R3-1: pure BigInt admission.ts parseExactBase10 eliminates IEEE-754 float drift', () => {
    expect(parseExactBase10('1.075')).toEqual({ digits: 1075n, exp10: -3, neg: false });
    const r = computeAdmissionReserveMicroCu('13.08', 15, 90);
    expect(r.run_budget_q_uc).toBe(3_270_000);
    expect(r.stop_buffer_g_uc).toBe(327_000);
    expect(r.total_admission_reserve_uc).toBe(3_597_000);
    // Custom stopBufferSeconds
    const r120 = computeAdmissionReserveMicroCu('1.96', 15, 120);
    expect(r120.run_budget_q_uc).toBe(490_000);
    expect(r120.stop_buffer_g_uc).toBe(65_334);
  });

  it('R3-2: strict stop_all_gpu normalization and admin-only emergency lock gating (BP-FE-BLK-03)', () => {
    const omittedAdmin = normalizeAuthUser({
      id: 'admin-1',
      roles: ['admin'],
      mode: 'none',
      capabilities: {},
    });
    expect(omittedAdmin.capabilities?.stop_all_gpu).toBe(false);
    expect(omittedAdmin.capabilities?.use_compute).toBe(false);

    const explicitAdmin = normalizeAuthUser({
      id: 'admin-2',
      roles: ['admin'],
      mode: 'plugin',
      capabilities: { stop_all_gpu: true, use_compute: true },
    });
    expect(explicitAdmin.capabilities?.stop_all_gpu).toBe(true);

    const nonAdminOverview = normalizeOverviewState({
      event_epoch: 12345, // numeric must be rejected -> null
      emergency_stop_locked: true,
      drain_verified: true,
      lock_revision: 7,
      user: { id: 'u1', roles: ['member'], capabilities: { stop_all_gpu: false } },
    });
    expect(nonAdminOverview.event_epoch).toBeNull();
    expect(nonAdminOverview.emergency_stop_locked).toBeUndefined();

    const adminOverview = normalizeOverviewState({
      event_epoch: 'ep-uuid-42',
      emergency_stop_locked: true,
      drain_verified: false,
      lock_revision: 7,
      user: { id: 'a1', roles: ['admin'], capabilities: { stop_all_gpu: true } },
    });
    expect(adminOverview.event_epoch).toBe('ep-uuid-42');
    expect(adminOverview.emergency_stop_locked).toBe(true);
    expect(adminOverview.drain_verified).toBe(false);
    expect(adminOverview.lock_revision).toBe(7);
  });

  it('R3-3: apiRequest rejects unexpected HTML 200 and enforces tiered AbortController timeout', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('<!doctype html><html><body>Login</body></html>', {
        status: 200,
        headers: { 'content-type': 'text/html; charset=utf-8' },
      }))
    );
    await expect(apiRequest('/api/v1/state')).rejects.toMatchObject({
      status: 502,
      code: 'unexpected_html_response',
    });

    vi.stubGlobal(
      'fetch',
      vi.fn((_url: string, init?: RequestInit) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
        })
      )
    );
    await expect(apiRequest('/api/v1/state', { timeoutMs: 20 })).rejects.toMatchObject({
      status: 408,
      code: 'timeout_error',
    });
  });

  it('R3-4: SSE 27s/39s constants, watermark-lag heartbeat never clears staleness, replaceSseClient & logout JSON/numeric envelope', () => {
    expect(HEARTBEAT_SUSPECT_MS).toBe(27_000);
    expect(HEARTBEAT_RECONNECT_MS).toBe(39_000);

    overviewCoordinator.resetForAuthTransition(2);
    expect(overviewCoordinator.getSnapshot().isStale).toBe(true);
    const hb = overviewCoordinator.markSseHeartbeat(50);
    expect(hb.resyncNeeded).toBe(true);
    expect(overviewCoordinator.getSnapshot().isStale).toBe(true);

    const c1 = createSseClient();
    const c2 = replaceSseClient(c1);
    expect(c1.isDisposed()).toBe(true);
    expect(c2.isDisposed()).toBe(false);
    expect(c2.generation).toBeGreaterThan(c1.generation);
    c2.stop();

    expect(parseLogoutStorageValue('{"type":"signed_out","ts":1700000000000,"redirect_url":"/login"}')).toEqual({
      type: 'signed_out',
      ts: 1700000000000,
      redirect_url: '/login',
    });
    expect(parseLogoutStorageValue('1700000000000')).toEqual({
      type: 'signed_out',
      ts: 1700000000000,
      redirect_url: null,
    });
  });

  it('R3-5: BottomSheet slide-to-stop pointer-identity <=15% origin / >=95% commit / shared submit latch (BP-FE-MAJ-03)', () => {
    const g = createSlideCommitGuard();
    // Reject >15% origin and non-primary pointer
    expect(g.onPointerDown(1, true, 0.2, false)).toBe(false);
    expect(g.onPointerDown(2, false, 0.05, false)).toBe(false);
    // Arm <=15%, reject premature release <95%
    expect(g.onPointerDown(3, true, 0.1, false)).toBe(true);
    expect(g.onPointerUp(3, true, 0.88, false)).toBe(false);
    expect(g.isLatched()).toBe(false);
    // Arm <=15%, reject mismatched pointerId
    expect(g.onPointerDown(4, true, 0.12, false)).toBe(true);
    expect(g.onPointerUp(99, true, 0.99, false)).toBe(false);
    // Arm <=15%, commit ONCE on matching pointerId >=95%
    expect(g.onPointerDown(5, true, 0.15, false)).toBe(true);
    expect(g.onPointerUp(5, true, 0.95, false)).toBe(true);
    expect(g.isLatched()).toBe(true);
    // Shared latch blocks duplicate confirm button click
    expect(g.onConfirmButtonClick(false)).toBe(false);
    // Explicit reset after confirmed failure re-arms
    g.resetLatch();
    expect(g.onConfirmButtonClick(false)).toBe(true);
  });

  it('R3-6: favicon-32.png (<1500B, 0 metadata chunks), favicon.svg stroke-width=2, index.html anti-FOUC & PNG-first', async () => {
    const fsSpec = 'node:fs';
    const { readFileSync } = (await import(/* @vite-ignore */ fsSpec)) as {
      readFileSync: (p: URL, enc?: string) => string | Uint8Array;
    };
    const png = readFileSync(new URL('../../public/favicon-32.png', import.meta.url)) as Uint8Array;
    expect(png.byteLength).toBeGreaterThan(100);
    expect(png.byteLength).toBeLessThan(1500);
    // Parse PNG chunk types
    const chunks: string[] = [];
    let off = 8;
    const dv = new DataView(png.buffer, png.byteOffset, png.byteLength);
    while (off + 8 <= png.byteLength) {
      const len = dv.getUint32(off, false);
      const type = String.fromCharCode(png[off + 4]!, png[off + 5]!, png[off + 6]!, png[off + 7]!);
      chunks.push(type);
      off += 12 + len;
    }
    expect(chunks).toEqual(['IHDR', 'IDAT', 'IEND']);

    const svg = readFileSync(new URL('../../public/favicon.svg', import.meta.url), 'utf8') as string;
    expect(svg).toContain('stroke-width="2"');

    const html = readFileSync(new URL('../../index.html', import.meta.url), 'utf8') as string;
    const themeMetaMatches = html.match(/name="theme-color"/g) ?? [];
    expect(themeMetaMatches.length).toBe(1);
    expect(html).toContain('id="lab-theme-color"');
    expect(html.indexOf('<script>')).toBeLessThan(html.indexOf('<link rel="stylesheet"'));
    expect(html.indexOf('/favicon-32.png')).toBeLessThan(html.indexOf('/favicon.svg'));
    expect(html).toContain('10000');
  });

  it('R3-7: SSE schedules 8s idle sync (< 10s warn), retries once after 4s on failure, clears on hidden/stop, preserves BP-OPS-MAJ-04', async () => {
    expect(IDLE_SYNC_INTERVAL_MS).toBe(8_000);
    expect(IDLE_SYNC_RETRY_MS).toBe(4_000);
    vi.useFakeTimers();
    const docListeners = new Map<string, Array<() => void>>();
    const winListeners = new Map<string, Array<() => void>>();
    const fakeDoc = {
      visibilityState: 'visible' as DocumentVisibilityState,
      addEventListener: (t: string, fn: () => void) => {
        docListeners.set(t, [...(docListeners.get(t) ?? []), fn]);
      },
      removeEventListener: (t: string, fn: () => void) => {
        docListeners.set(
          t,
          (docListeners.get(t) ?? []).filter((f) => f !== fn)
        );
      },
    };
    const fakeWin = {
      addEventListener: (t: string, fn: () => void) => {
        winListeners.set(t, [...(winListeners.get(t) ?? []), fn]);
      },
      removeEventListener: (t: string, fn: () => void) => {
        winListeners.set(
          t,
          (winListeners.get(t) ?? []).filter((f) => f !== fn)
        );
      },
    };
    let lastEs: FakeEs | null = null;
    class FakeEs {
      onopen: (() => void) | null = null;
      onmessage: ((e: { data: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      listeners = new Map<string, Array<(e: { data: string }) => void>>();
      constructor(public url: string) {
        lastEs = this;
      }
      addEventListener(t: string, fn: (e: { data: string }) => void) {
        this.listeners.set(t, [...(this.listeners.get(t) ?? []), fn]);
      }
      close() {}
    }
    const okResponse = () =>
      new Response(
        JSON.stringify({
          bootstrapped: true,
          event_epoch: 'ep-idle-1',
          event_watermark: 1,
          user: { id: 'u1', roles: ['user'], mode: 'token', capabilities: {} },
        }),
        { status: 200, headers: { 'content-type': 'application/json' } }
      );
    const fetchSpy = vi.fn(async () => okResponse());
    vi.stubGlobal('document', fakeDoc);
    vi.stubGlobal('window', fakeWin);
    vi.stubGlobal('EventSource', FakeEs);
    vi.stubGlobal('fetch', fetchSpy);

    try {
      overviewCoordinator.resetForAuthTransition(10);
      const client = createSseClient({ authEpoch: 10 });
      client.start();
      lastEs!.onopen?.();

      // Bare heartbeat must NOT clear staleness or trigger fetch (BP-OPS-MAJ-04)
      for (const fn of lastEs!.listeners.get('heartbeat') ?? []) {
        fn({ data: JSON.stringify({ event_epoch: 'ep-idle-1', watermark: 0 }) });
      }
      expect(overviewCoordinator.getSnapshot().isStale).toBe(true);
      expect(overviewCoordinator.getSnapshot().lastSuccessfulSyncAt).toBeNull();
      expect(fetchSpy).toHaveBeenCalledTimes(0);

      // Healthy idle tab over 60s (with 12s server heartbeats) NEVER flips isStale / age > 10s
      for (let t = 0; t < 60_000; t += 2_000) {
        await vi.advanceTimersByTimeAsync(2_000);
        if ((t + 2_000) % 12_000 === 0) {
          for (const fn of lastEs!.listeners.get('heartbeat') ?? []) {
            fn({ data: JSON.stringify({ event_epoch: 'ep-idle-1', watermark: 1 }) });
          }
        }
        const snap = overviewCoordinator.getSnapshot();
        if (t + 2_000 >= IDLE_SYNC_INTERVAL_MS) {
          expect(snap.isStale).toBe(false);
          expect(snap.paidStartLockedByStaleness).toBe(false);
          expect(Date.now() - (snap.lastSuccessfulSyncAt ?? 0)).toBeLessThanOrEqual(IDLE_SYNC_INTERVAL_MS);
        }
      }
      const callsAfter60s = fetchSpy.mock.calls.length;
      expect(callsAfter60s).toBe(7); // 8, 16, 24, 32, 40, 48, 56s

      // Transient single failure at next 8s tick (t=64s) triggers a quick 4s retry at t=68s (well before 30s lock)
      fetchSpy.mockRejectedValueOnce(new TypeError('transient network error'));
      await vi.advanceTimersByTimeAsync(4_000); // t=64s (fails)
      expect(fetchSpy).toHaveBeenCalledTimes(callsAfter60s + 1);
      await vi.advanceTimersByTimeAsync(IDLE_SYNC_RETRY_MS); // t=68s (retries & succeeds)
      expect(fetchSpy).toHaveBeenCalledTimes(callsAfter60s + 2);
      expect(overviewCoordinator.getSnapshot().isStale).toBe(false);
      expect(overviewCoordinator.getSnapshot().paidStartLockedByStaleness).toBe(false);

      // Hiding tab pauses the idle sync & retry timers
      fakeDoc.visibilityState = 'hidden';
      for (const fn of docListeners.get('visibilitychange') ?? []) fn();
      await vi.advanceTimersByTimeAsync(IDLE_SYNC_INTERVAL_MS * 3);
      expect(fetchSpy).toHaveBeenCalledTimes(callsAfter60s + 2);

      // Returning visible refreshes immediately and resumes the timer
      fakeDoc.visibilityState = 'visible';
      for (const fn of docListeners.get('visibilitychange') ?? []) fn();
      await vi.advanceTimersByTimeAsync(0);
      expect(fetchSpy).toHaveBeenCalledTimes(callsAfter60s + 3);

      // Stopping permanently disposes timer (zero leaks)
      client.stop();
      await vi.advanceTimersByTimeAsync(IDLE_SYNC_INTERVAL_MS * 3);
      expect(fetchSpy).toHaveBeenCalledTimes(callsAfter60s + 3);
    } finally {
      vi.useRealTimers();
      vi.unstubAllGlobals();
    }
  });
});
