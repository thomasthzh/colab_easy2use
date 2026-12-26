import { describe, expect, it } from 'vitest';

import goldenFixtureRaw from '../../../tests/fixtures/golden_math_v2.json';
import { hasDuplicateKeys, hasDuplicateKeysInRawLine, parseJsonObjectLine } from '../jsonl';
import {
  CANONICAL_GPUS,
  computeAdmissionReserveMicroCu,
  computeDiffusionEstimate,
  computeLocalVramEstimate,
  divideDecimalFloor,
  divideDecimalHalfUp,
  roundDecimalHalfUp,
} from '../math';
import {
  analyzeDatasetQuality,
  computeFreedmanDiaconisHistogram,
  estimateHeuristicTokens,
} from '../sim/datasetQuality';
import {
  computeDiffusionSpec,
  computeDiffusionVramGib,
  computeVpSnrDb,
  ddimStep,
  DIFFUSION_CFG_MAX,
  DIFFUSION_CFG_MIN,
  formatAdaptiveCu,
} from '../sim/diffusionEngine';
import {
  computeHeterogeneousLora,
  computeMatrixLora4x4,
  computeUniformLora,
} from '../sim/loraEngine';
import {
  computeVramBreakdown,
  isValidQuantModeCombo,
  LAB_GPUS,
  simulateOutlierQuantization,
} from '../sim/vramEngine';
import type { QuantMethod } from '../types';

interface GoldenCase {
  id: string;
  domain: 'lora' | 'vram' | 'diffusion' | 'jsonl' | 'experiment_spec';
  evidence_level: string;
  description: string;
  input: Record<string, unknown>;
  expected: Record<string, unknown>;
  tolerance?: {
    exact_int_fields?: string[];
    abs_tol?: number;
    rel_tol?: number;
  };
}

interface GoldenFixture {
  schema_version: string;
  case_count: number;
  domain_counts: Record<string, number>;
  cases: GoldenCase[];
}

const FIXTURE = goldenFixtureRaw as unknown as GoldenFixture;
const CASE_BY_ID = new Map<string, GoldenCase>(FIXTURE.cases.map((c) => [c.id, c]));

async function sha256Hex(text: string): Promise<string> {
  const data = new TextEncoder().encode(text);
  const hashBuf = await globalThis.crypto.subtle.digest('SHA-256', data);
  return Array.from(new Uint8Array(hashBuf))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

describe('Golden Math v2.1 Cross-Language Fixture Integrity (58 cases)', () => {
  it('loads all 58 unique cases across 5 domains', () => {
    expect(FIXTURE.schema_version).toBe('2.1');
    expect(FIXTURE.case_count).toBe(58);
    expect(FIXTURE.cases).toHaveLength(58);
    expect(CASE_BY_ID.size).toBe(58);
    expect(FIXTURE.domain_counts).toEqual({
      lora: 13,
      vram: 20,
      diffusion: 11,
      jsonl: 7,
      experiment_spec: 7,
    });
  });
});

describe('Domain A — Heterogeneous LoRA / rsLoRA & 4x4 Matrix (9 cases, real loraEngine)', () => {
  const uniformLoraIds = [
    'lora_01_qwen25_7b_qkvo_r64_std',
    'lora_02_qwen25_7b_all7_r64_std',
    'lora_03_qwen25_7b_all7_r16_rslora',
    'lora_04_qwen25_7b_qkvo_r64_rslora',
    'lora_05_llama3_8b_gqa_qkvo_r16',
    'lora_09_small_ratio_true_1to1_scale',
  ];

  for (const id of uniformLoraIds) {
    it(id, () => {
      const c = CASE_BY_ID.get(id)!;
      const inp = c.input;
      const exp = c.expected;
      const res = computeUniformLora({
        num_layers: Number(inp.num_layers),
        hidden_size: Number(inp.hidden_size),
        kv_dim: Number(inp.kv_dim),
        intermediate_size: inp.intermediate_size !== undefined ? Number(inp.intermediate_size) : undefined,
        total_model_params: inp.total_model_params !== undefined ? Number(inp.total_model_params) : null,
        target_modules: inp.target_modules as string[],
        rank: Number(inp.rank),
        alpha: Number(inp.alpha),
        rs_lora: Boolean(inp.rs_lora),
      });

      expect(res.trainable_params).toBe(exp.trainable_params);
      expect(res.target_base_params).toBe(exp.target_base_params);
      expect(res.adapter_bf16_bytes).toBe(exp.adapter_bf16_bytes);
      expect(res.adapter_bf16_mib).toBeCloseTo(Number(exp.adapter_bf16_mib), 5);
      if (exp.adapter_grad_fp32_bytes !== undefined) {
        expect(res.adapter_grad_fp32_bytes).toBe(exp.adapter_grad_fp32_bytes);
      }
      if (exp.adapter_adamw_moments_bytes !== undefined) {
        expect(res.adapter_adamw_moments_bytes).toBe(exp.adapter_adamw_moments_bytes);
      }
      if (exp.scaling_factor !== undefined) {
        expect(res.scaling_factor).toBeCloseTo(Number(exp.scaling_factor), 5);
      }
      if (exp.standard_scaling_factor !== undefined) {
        expect(res.standard_scaling_factor).toBeCloseTo(Number(exp.standard_scaling_factor), 5);
      }
      if (exp.ratio_vs_target_pct !== undefined) {
        expect(res.ratio_vs_target_pct).toBeCloseTo(Number(exp.ratio_vs_target_pct), 5);
      }
      if (exp.ratio_vs_total_pct !== undefined) {
        expect(res.ratio_vs_total_pct).toBeCloseTo(Number(exp.ratio_vs_total_pct), 5);
      }
      if (exp.requires_zoom_window !== undefined) {
        expect(res.requires_zoom_window).toBe(exp.requires_zoom_window);
      }
    });
  }

  it('lora_06_heterogeneous_per_layer_ranks', () => {
    const c = CASE_BY_ID.get('lora_06_heterogeneous_per_layer_ranks')!;
    const layers = c.input.layers as Array<{
      layer: number;
      modules: Array<{ name: string; d_in: number; d_out: number; rank: number }>;
    }>;
    const res = computeHeterogeneousLora({
      layers,
      alpha: Number(c.input.alpha),
      rs_lora: Boolean(c.input.rs_lora),
    });
    expect(res.trainable_params).toBe(c.expected.trainable_params);
    expect(res.target_base_params).toBe(c.expected.target_base_params);
    expect(res.adapter_bf16_bytes).toBe(c.expected.adapter_bf16_bytes);
    expect(res.adapter_bf16_mib).toBeCloseTo(Number(c.expected.adapter_bf16_mib), 5);
    expect(res.ratio_vs_target_pct).toBeCloseTo(Number(c.expected.ratio_vs_target_pct), 5);

    // Deterministic order-independent scaling_factor for multi-rank layers
    const reversed = computeHeterogeneousLora({
      layers: [...layers].reverse(),
      alpha: Number(c.input.alpha),
      rs_lora: Boolean(c.input.rs_lora),
    });
    expect(reversed.scaling_factor).toBe(res.scaling_factor);
  });

  for (const id of ['lora_07_matrix_4x4_standard_lora', 'lora_08_matrix_4x4_rslora_scaling']) {
    it(id, () => {
      const c = CASE_BY_ID.get(id)!;
      const res = computeMatrixLora4x4({
        W0: c.input.W0 as number[][],
        B: c.input.B as number[][],
        A: c.input.A as number[][],
        rank: Number(c.input.rank),
        alpha: Number(c.input.alpha),
        rs_lora: Boolean(c.input.rs_lora),
      });

      expect(res.scaling_factor).toBeCloseTo(Number(c.expected.scaling_factor), 6);
      if (c.expected.standard_scaling_factor !== undefined) {
        expect(res.standard_scaling_factor).toBeCloseTo(Number(c.expected.standard_scaling_factor), 6);
      }
      if (c.expected.w_prime_equals_delta_w !== undefined) {
        expect(res.w_prime_equals_delta_w).toBe(c.expected.w_prime_equals_delta_w);
      }
      const expDw = c.expected.delta_W as number[][];
      const expWp = c.expected.W_prime as number[][];
      for (let i = 0; i < 4; i += 1) {
        for (let j = 0; j < 4; j += 1) {
          expect(res.delta_W[i]![j]!).toBeCloseTo(expDw[i]![j]!, 5);
          expect(res.W_prime[i]![j]!).toBeCloseTo(expWp[i]![j]!, 5);
        }
      }
    });
  }
});

describe('Domain B — GiB Quant, VRAM, GQA & 1% Outlier (10 cases, real vramEngine)', () => {
  it('vram_01_qwen25_7b_gqa_kv_exact_bytes', () => {
    const c = CASE_BY_ID.get('vram_01_qwen25_7b_gqa_kv_exact_bytes')!;
    const inp = c.input;
    const res = computeVramBreakdown({
      params_b: Number(inp.params_b),
      quant: inp.quant as QuantMethod,
      mode: inp.mode as 'inference',
      num_layers: Number(inp.num_layers),
      batch_size: Number(inp.batch_size),
      seq_len: Number(inp.seq_len),
      num_kv_heads: Number(inp.num_kv_heads),
      head_dim: Number(inp.head_dim),
      kv_bytes_per_elem: Number(inp.kv_bytes_per_elem),
      gamma_paged: Number(inp.gamma_paged),
    });
    expect(res.weights_bytes).toBe(c.expected.weights_bytes);
    expect(res.weights_gib).toBeCloseTo(Number(c.expected.weights_gib), 5);
    expect(res.kv_cache_bytes).toBe(c.expected.kv_cache_bytes);
    expect(res.kv_cache_gib).toBeCloseTo(Number(c.expected.kv_cache_gib), 6);
    expect(res.gradients_gib).toBe(0);
    expect(res.optimizer_gib).toBe(0);
    expect(res.quant_evidence_level).toBe(c.expected.quant_evidence_level);
  });

  it('vram_02_training_lora_kv_zero_activations_positive', () => {
    const c = CASE_BY_ID.get('vram_02_training_lora_kv_zero_activations_positive')!;
    const inp = c.input;
    const res = computeVramBreakdown({
      params_b: Number(inp.params_b),
      quant: inp.quant as QuantMethod,
      mode: inp.mode as 'lora',
      use_cache: Boolean(inp.use_cache),
      lora_rank: Number(inp.lora_rank),
      seq_len: Number(inp.seq_len),
      batch_size: Number(inp.batch_size),
      num_layers: Number(inp.num_layers),
      num_kv_heads: Number(inp.num_kv_heads),
      head_dim: Number(inp.head_dim),
    });
    expect(res.bytes_per_param).toBe(c.expected.bytes_per_param);
    expect(res.quant_evidence_level).toBe(c.expected.quant_evidence_level);
    expect(res.weights_gib).toBeCloseTo(Number(c.expected.weights_gib), 5);
    expect(res.kv_cache_bytes).toBe(0);
    expect(res.kv_cache_gib).toBe(0);
    expect(res.activations_gib).toBeGreaterThan(0);
    const byId = Object.fromEntries(res.gpu_assessments.map((g) => [g.id, g.status]));
    expect(byId.T4).toBe(c.expected.t4_status);
    expect(byId.L4).toBe(c.expected.l4_status);
  });

  it('vram_03_t4_sm75_bf16_unsupported', () => {
    const c = CASE_BY_ID.get('vram_03_t4_sm75_bf16_unsupported')!;
    const inp = c.input;
    const res = computeVramBreakdown({
      params_b: Number(inp.params_b),
      quant: inp.quant as QuantMethod,
      mode: inp.mode as 'lora',
      lora_rank: Number(inp.lora_rank),
      seq_len: Number(inp.seq_len),
      batch_size: Number(inp.batch_size),
    });
    expect(res.requires_bf16).toBe(true);
    expect(res.weights_gib).toBeCloseTo(Number(c.expected.weights_gib), 5);
    expect(res.kv_cache_bytes).toBe(0);
    const byId = Object.fromEntries(res.gpu_assessments.map((g) => [g.id, g]));
    const expStatus = c.expected.gpu_status as Record<string, string>;
    for (const [gpu, st] of Object.entries(expStatus)) {
      expect(byId[gpu]?.status).toBe(st);
    }
    expect(byId.T4?.reason_code).toBe(c.expected.t4_reason_code);

    // Delegated legacy helper in src/math.ts stays in parity
    const legacy = computeLocalVramEstimate({
      params_b: 7,
      quant: 'bf16',
      lora_rank: 16,
      seq_len: 2048,
      batch_size: 2,
      mode: 'lora',
    });
    expect(legacy.gpu_compat.find((g) => g.id === 'T4')?.status).toBe('unsupported');
  });

  it('vram_04_g4_catalog_tflops_fp16_null', () => {
    const c = CASE_BY_ID.get('vram_04_g4_catalog_tflops_fp16_null')!;
    const expGpus = c.expected.gpus as Record<
      string,
      {
        vram_gb: number;
        usable_gib: number;
        rate_per_hour: number;
        tflops_fp16: number | null;
        supports_bf16: boolean;
        arch: string;
      }
    >;
    expect(LAB_GPUS.map((g) => g.id)).toEqual(c.input.catalog_ids);
    expect(CANONICAL_GPUS.map((g) => g.id)).toEqual(c.input.catalog_ids);
    for (const gpu of LAB_GPUS) {
      const exp = expGpus[gpu.id]!;
      expect(gpu.vram_gb).toBe(exp.vram_gb);
      expect(gpu.usable_vram_gib).toBe(exp.usable_gib);
      expect(gpu.rate_per_hour).toBe(exp.rate_per_hour);
      expect(gpu.tflops_fp16).toBe(exp.tflops_fp16);
      expect(gpu.supports_bf16).toBe(exp.supports_bf16);
      expect(gpu.arch).toBe(exp.arch);
    }
    const sample = computeVramBreakdown({ params_b: 7, quant: 'nf4', mode: 'lora' });
    const g4 = sample.gpu_assessments.find((g) => g.id === 'G4')!;
    expect(g4.tflops_fp16).toBeNull();
    expect(g4.display_tflops).toBe(c.expected.g4_display_tflops);
  });

  it('vram_05_full_ft_adamw_12b_and_invalid_combos (with omitted seq_len/batch_size regression)', () => {
    const c = CASE_BY_ID.get('vram_05_full_ft_adamw_12b_and_invalid_combos')!;
    // Intentionally omit seq_len and batch_size just like fixture vram_05!
    const res = computeVramBreakdown({
      params_b: Number(c.input.params_b),
      quant: c.input.quant as QuantMethod,
      mode: c.input.mode as 'full',
    });
    expect(Number.isFinite(res.total_gib)).toBe(true);
    expect(Number.isNaN(res.activations_gib)).toBe(false);
    expect(res.weights_gib).toBeCloseTo(Number(c.expected.weights_gib), 5);
    expect(res.gradients_gib).toBeCloseTo(Number(c.expected.gradients_gib), 5);
    expect(res.optimizer_gib).toBeCloseTo(Number(c.expected.optimizer_adamw_12b_gib), 5);
    expect(res.kv_cache_bytes).toBe(0);
    const checks = c.input.combo_checks as Array<{ quant: string; mode: string }>;
    expect(checks.map((x) => isValidQuantModeCombo(x.quant, x.mode))).toEqual(c.expected.combo_valid);
  });

  it('vram_06_q4_k_m_inference_long_context_gqa', () => {
    const c = CASE_BY_ID.get('vram_06_q4_k_m_inference_long_context_gqa')!;
    const inp = c.input;
    const res = computeVramBreakdown({
      params_b: Number(inp.params_b),
      quant: inp.quant as QuantMethod,
      mode: inp.mode as 'inference',
      num_layers: Number(inp.num_layers),
      batch_size: Number(inp.batch_size),
      seq_len: Number(inp.seq_len),
      num_kv_heads: Number(inp.num_kv_heads),
      head_dim: Number(inp.head_dim),
      kv_bytes_per_elem: Number(inp.kv_bytes_per_elem),
      gamma_paged: Number(inp.gamma_paged),
    });
    expect(res.valid_combo).toBe(c.expected.valid_combo);
    expect(res.bytes_per_param).toBe(c.expected.bytes_per_param);
    expect(res.weights_gib).toBeCloseTo(Number(c.expected.weights_gib), 5);
    expect(res.kv_cache_bytes).toBe(c.expected.kv_cache_bytes);
    expect(res.kv_cache_gib).toBeCloseTo(Number(c.expected.kv_cache_gib), 6);
    expect(res.gpu_assessments.find((g) => g.id === 'T4')?.status).toBe(c.expected.t4_status);
  });

  it('vram_07_llama3_70b_nf4_g4_h100_fit', () => {
    const c = CASE_BY_ID.get('vram_07_llama3_70b_nf4_g4_h100_fit')!;
    const inp = c.input;
    const res = computeVramBreakdown({
      params_b: Number(inp.params_b),
      quant: inp.quant as QuantMethod,
      mode: inp.mode as 'inference',
      num_layers: Number(inp.num_layers),
      batch_size: Number(inp.batch_size),
      seq_len: Number(inp.seq_len),
      num_kv_heads: Number(inp.num_kv_heads),
      head_dim: Number(inp.head_dim),
      kv_bytes_per_elem: Number(inp.kv_bytes_per_elem),
      gamma_paged: Number(inp.gamma_paged),
    });
    expect(res.weights_gib).toBeCloseTo(Number(c.expected.weights_gib), 5);
    expect(res.kv_cache_bytes).toBe(c.expected.kv_cache_bytes);
    expect(res.kv_cache_gib).toBeCloseTo(Number(c.expected.kv_cache_gib), 6);
    const byId = Object.fromEntries(res.gpu_assessments.map((g) => [g.id, g.status]));
    for (const [gpu, st] of Object.entries(c.expected.gpu_status as Record<string, string>)) {
      expect(byId[gpu]).toBe(st);
    }
  });

  it('vram_08_outlier_1pct_int8_collapse_vs_nf4', () => {
    const c = CASE_BY_ID.get('vram_08_outlier_1pct_int8_collapse_vs_nf4')!;
    const sim = simulateOutlierQuantization(true, {
      numOutliers: Number(c.input.num_outliers),
      outlierValue: Number(c.input.outlier_value),
      blockSize: Number(c.input.nf4_block_size),
    });
    expect(sim.int8_scale).toBeCloseTo(Number(c.expected.int8_scale), 5);
    expect(sim.int8_normal_unique_levels).toEqual(c.expected.int8_normal_unique_levels);
    expect(sim.int8_normal_level_count).toBe(c.expected.int8_normal_level_count);
    expect(sim.int8_clean960_mse).toBeCloseTo(Number(c.expected.int8_clean960_mse), 4);
    expect(sim.nf4_block64_clean960_mse).toBeCloseTo(Number(c.expected.nf4_block64_clean960_mse), 4);
    expect(sim.nf4_beats_int8_on_clean_blocks).toBe(c.expected.nf4_beats_int8_on_clean_blocks);
    const expRatio = Number(c.expected.mse_reduction_ratio);
    expect(Math.abs(sim.mse_reduction_ratio - expRatio) / expRatio).toBeLessThan(
      c.tolerance?.rel_tol ?? 0.001
    );
  });

  it('vram_09_gib_vs_gb_unit_calibration', () => {
    const c = CASE_BY_ID.get('vram_09_gib_vs_gb_unit_calibration')!;
    const p = Number(c.input.params_b);
    const fp32 = computeVramBreakdown({ params_b: p, quant: 'fp32', mode: 'inference' });
    const fp16 = computeVramBreakdown({ params_b: p, quant: 'fp16', mode: 'inference' });
    const int8 = computeVramBreakdown({ params_b: p, quant: 'int8', mode: 'inference' });
    const nf4 = computeVramBreakdown({ params_b: p, quant: 'nf4', mode: 'inference' });
    expect(fp32.weights_gib).toBeCloseTo(Number(c.expected.fp32_gib), 5);
    expect(fp16.weights_gib).toBeCloseTo(Number(c.expected.fp16_gib), 5);
    expect(int8.weights_gib).toBeCloseTo(Number(c.expected.int8_gib), 5);
    expect(nf4.weights_gib).toBeCloseTo(Number(c.expected.nf4_gib), 5);
    expect(fp16.decimal_gb_weights).toBeCloseTo(Number(c.expected.decimal_gb_fp16), 5);
    expect(fp16.weights_gib).toBeLessThan(fp16.decimal_gb_weights);
  });

  it('vram_10_decimal_floor_and_microcu_stop_buffer', () => {
    const c = CASE_BY_ID.get('vram_10_decimal_floor_and_microcu_stop_buffer')!;
    const divs = c.input.divisions as Array<{ num: string; den: string }>;
    expect(divs.map((d) => divideDecimalFloor(d.num, d.den))).toEqual(c.expected.floor_results);
    expect(divideDecimalHalfUp(1.2, 0.4, 2)).toBe(3);

    const res = computeAdmissionReserveMicroCu(
      String(c.input.l4_rate_cu_hr),
      Number(c.input.duration_minutes),
      Number(c.input.stop_buffer_seconds)
    );
    expect(res.run_budget_q_uc).toBe(c.expected.run_budget_q_uc);
    expect(res.stop_buffer_g_uc).toBe(c.expected.stop_buffer_g_uc);
    expect(res.total_admission_reserve_uc).toBe(c.expected.total_admission_reserve_uc);
    expect(res.total_admission_reserve_cu).toBeCloseTo(Number(c.expected.total_admission_reserve_cu), 6);
  });
});

describe('Domain C — Diffusion Engine (8 cases, real diffusionEngine)', () => {
  it('diff_01_sdxl_latent_and_60_steps_no_truncation', () => {
    const c = CASE_BY_ID.get('diff_01_sdxl_latent_and_60_steps_no_truncation')!;
    const res = computeDiffusionSpec({
      family: 'sdxl',
      width: Number(c.input.width),
      height: Number(c.input.height),
      frames: Number(c.input.frames),
      steps: Number(c.input.steps),
      cfg: Number(c.input.cfg),
      eta: Number(c.input.eta),
    });
    expect(res.latent_channels).toBe(c.expected.latent_channels);
    expect(res.latent_shape).toEqual(c.expected.latent_shape);
    expect(res.steps_min).toBe(c.expected.steps_min);
    expect(res.steps_max).toBe(c.expected.steps_max);
    expect(res.trajectory_point_count).toBe(c.expected.trajectory_point_count);
    expect(res.nfe_per_step).toBe(c.expected.nfe_per_step);
    expect(res.total_nfe).toBe(c.expected.total_nfe);
  });

  it('diff_02_distilled_nfe1_preset', () => {
    const c = CASE_BY_ID.get('diff_02_distilled_nfe1_preset')!;
    const res = computeDiffusionSpec({
      family: 'sdxl',
      width: 1024,
      height: 1024,
      frames: 1,
      steps: Number(c.input.steps),
      cfg: Number(c.input.cfg),
      is_distilled_preset: true,
    });
    expect(res.is_distilled_preset).toBe(true);
    expect(res.nfe_per_step).toBe(c.expected.nfe_per_step);
    expect(res.total_nfe).toBe(c.expected.total_nfe);
    const h100 = res.gpu_quotes.find((q) => q.id === 'H100')!;
    expect(h100.cu_per_image!).toBeCloseTo(Number(c.expected.cu_per_image), 6);
    expect(h100.mcu_per_image!).toBeCloseTo(Number(c.expected.mcu_per_image), 5);
    expect(h100.cu_per_100_images!).toBeCloseTo(Number(c.expected.cu_per_100_images), 5);
    expect(formatAdaptiveCu(h100.cu_per_image)).toContain('mCU');
    expect(roundDecimalHalfUp(h100.cu_per_image!, 6)).toBeGreaterThan(0);
  });

  it('diff_03_vp_snr_db_interior_points', () => {
    const c = CASE_BY_ID.get('diff_03_vp_snr_db_interior_points')!;
    const clamp = Number(c.input.clamp_db);
    const pts = c.expected.points as Array<{ alpha_bar: number; raw_snr_db: number; clamped_snr_db: number }>;
    for (const pt of pts) {
      const res = computeVpSnrDb(pt.alpha_bar, clamp);
      expect(res.is_nan).toBe(false);
      expect(res.raw_snr_db!).toBeCloseTo(pt.raw_snr_db, 4);
      expect(res.clamped_snr_db).toBeCloseTo(pt.clamped_snr_db, 4);
    }
  });

  it('diff_04_vp_snr_db_endpoint_clamping', () => {
    const c = CASE_BY_ID.get('diff_04_vp_snr_db_endpoint_clamping')!;
    const clamp = Number(c.input.clamp_db);
    const pts = c.expected.points as Array<{
      alpha_bar: number;
      raw_snr_db?: number | null;
      clamped_snr_db: number;
      display?: string;
      is_nan: boolean;
    }>;
    for (const pt of pts) {
      const res = computeVpSnrDb(pt.alpha_bar, clamp);
      expect(res.is_nan).toBe(false);
      expect(Number.isNaN(res.clamped_snr_db)).toBe(false);
      expect(res.clamped_snr_db).toBeCloseTo(pt.clamped_snr_db, 4);
      if (pt.raw_snr_db === null) expect(res.raw_snr_db).toBeNull();
      if (pt.display !== undefined) expect(res.display).toBe(pt.display);
    }
  });

  it('diff_05_ddim_eta0_deterministic_step', () => {
    const c = CASE_BY_ID.get('diff_05_ddim_eta0_deterministic_step')!;
    const res = ddimStep(
      Number(c.input.x_t),
      Number(c.input.eps_pred),
      Number(c.input.alpha_bar_t),
      Number(c.input.alpha_bar_prev),
      Number(c.input.eta)
    );
    expect(res.x0_pred).toBeCloseTo(Number(c.expected.x0_pred), 5);
    expect(res.x_prev).toBeCloseTo(Number(c.expected.x_prev), 5);
    expect(res.stochastic_sigma).toBe(c.expected.stochastic_sigma);
  });

  it('diff_06_video_97frames_vram_gate_blocks_t4_l4', () => {
    const c = CASE_BY_ID.get('diff_06_video_97frames_vram_gate_blocks_t4_l4')!;
    const res = computeDiffusionSpec({
      family: 'video',
      width: Number(c.input.width),
      height: Number(c.input.height),
      frames: Number(c.input.frames),
      steps: 24,
      cfg: 7.0,
    });
    expect(res.required_vram_gib).toBe(Number(c.input.required_vram_gib));
    expect(res.latent_channels).toBe(c.expected.latent_channels);
    expect(res.latent_frames).toBe(c.expected.latent_frames);
    expect(res.latent_shape).toEqual(c.expected.latent_shape);
    expect(res.vram_gate_before_quote).toBe(true);
    expect(res.quote_allowed_by_gpu).toEqual(c.expected.quote_allowed_by_gpu);
    for (const q of res.gpu_quotes) {
      if (!q.quote_allowed) {
        expect(q.cu_per_image).toBeNull();
      }
    }
  });

  it('diff_07_flux_16ch_latent_and_vram_gate (exact 26.0 GiB regression)', () => {
    const c = CASE_BY_ID.get('diff_07_flux_16ch_latent_and_vram_gate')!;
    // Direct formula check without override: FLUX 1024x1024 CFG>1 must be exact 26.0 GiB
    expect(computeDiffusionVramGib('flux', 1024, 1024, 1, 7.0)).toBe(26.0);
    const res = computeDiffusionSpec({
      family: 'flux',
      width: Number(c.input.width),
      height: Number(c.input.height),
      frames: Number(c.input.frames),
      steps: 24,
      cfg: 7.0,
    });
    expect(res.required_vram_gib).toBe(26.0);
    expect(res.latent_channels).toBe(c.expected.latent_channels);
    expect(res.latent_shape).toEqual(c.expected.latent_shape);
    expect(res.quote_allowed_by_gpu).toEqual(c.expected.quote_allowed_by_gpu);
    expect(res.gpu_quotes.find((q) => q.id === 'T4')?.status).toBe(c.expected.t4_status);
    expect(res.gpu_quotes.find((q) => q.id === 'L4')?.quote_allowed).toBe(false);

    // Delegated legacy helper in src/math.ts matches exact 26.0 GiB & L4 block
    const legacy = computeDiffusionEstimate({
      family: 'flux',
      width: 1024,
      height: 1024,
      frames: 1,
      steps: 24,
      cfg: 7.0,
    });
    expect(legacy.vramGb).toBe(26.0);
    expect(legacy.cuCostByGpu.L4).toBeNull();
    expect(legacy.cuCostByGpu.T4).toBeNull();
    expect(legacy.cuCostByGpu.A100).not.toBeNull();
  });

  it('diff_08_mcu_precision_and_continuous_cfg', () => {
    const c = CASE_BY_ID.get('diff_08_mcu_precision_and_continuous_cfg')!;
    const cfgs = c.input.cfg_samples as number[];
    const nfeMults = cfgs.map(
      (cfg) => computeDiffusionSpec({ family: 'sdxl', width: 1024, height: 1024, frames: 1, steps: 24, cfg }).nfe_per_step
    );
    expect(nfeMults).toEqual(c.expected.nfe_multipliers);
    expect(DIFFUSION_CFG_MIN).toBe(c.expected.cfg_min);
    expect(DIFFUSION_CFG_MAX).toBe(c.expected.cfg_max);

    const sdxl24 = computeDiffusionSpec({ family: 'sdxl', width: 1024, height: 1024, frames: 1, steps: 24, cfg: 7.5 });
    const l4 = sdxl24.gpu_quotes.find((q) => q.id === 'L4')!;
    expect(l4.est_seconds).toBeCloseTo(Number(c.input.seconds_on_l4), 4);
    expect(l4.cu_per_image!).toBeCloseTo(Number(c.expected.cu_per_image), 6);
    expect(l4.mcu_per_image!).toBeCloseTo(Number(c.expected.mcu_per_image), 5);
    expect(l4.cu_per_100_images!).toBeCloseTo(Number(c.expected.cu_per_100_images), 5);
  });
});

describe('Domain D — JSONL Quality, FD Histogram, Duplicate Keys & Dedup (6 cases + regressions, real datasetQuality)', () => {
  it('jsonl_01_heuristic_tokens_mixed_cjk_ascii', () => {
    const c = CASE_BY_ID.get('jsonl_01_heuristic_tokens_mixed_cjk_ascii')!;
    const res = estimateHeuristicTokens(String(c.input.text));
    expect(res.n_cjk).toBe(c.expected.n_cjk);
    expect(res.n_word).toBe(c.expected.n_word);
    expect(res.n_sym).toBe(c.expected.n_sym);
    expect(res.n_other).toBe(c.expected.n_other);
    expect(res.raw_score).toBeCloseTo(Number(c.expected.raw_score), 5);
    expect(res.estimated_tokens).toBe(c.expected.estimated_tokens);
    expect(res.evidence_level).toBe(c.expected.evidence_level);
  });

  it('jsonl_02_fd_histogram_normal', () => {
    const c = CASE_BY_ID.get('jsonl_02_fd_histogram_normal')!;
    const samples = (c.input.lengths as number[]).map((length, i) => ({ length, source_line_id: i + 1 }));
    const res = computeFreedmanDiaconisHistogram(samples);
    expect(res.n).toBe(c.expected.n);
    expect(res.q1).toBeCloseTo(Number(c.expected.q1), 5);
    expect(res.q3).toBeCloseTo(Number(c.expected.q3), 5);
    expect(res.iqr).toBeCloseTo(Number(c.expected.iqr), 5);
    expect(res.bin_width).toBeCloseTo(Number(c.expected.bin_width), 4);
    expect(res.bin_count).toBe(c.expected.bin_count);
    expect(res.fallback_used).toBe(c.expected.fallback_used);
    expect(res.has_nan).toBe(false);
  });

  it('jsonl_03_fd_histogram_iqr_zero_and_small_n_fallback', () => {
    const c = CASE_BY_ID.get('jsonl_03_fd_histogram_iqr_zero_and_small_n_fallback')!;
    const ident = computeFreedmanDiaconisHistogram(
      (c.input.identical_lengths as number[]).map((length, i) => ({ length, source_line_id: i + 1 }))
    );
    const small = computeFreedmanDiaconisHistogram(
      (c.input.small_n_lengths as number[]).map((length, i) => ({ length, source_line_id: i + 1 }))
    );
    expect(ident.iqr).toBe(0);
    expect(ident.fallback_used).toBe(true);
    expect(ident.bin_count).toBe(1);
    expect(ident.has_nan).toBe(false);
    expect(small.n).toBe(2);
    expect(small.fallback_used).toBe(true);
    expect(small.bin_count).toBeGreaterThanOrEqual(1);
    expect(small.has_nan).toBe(false);
  });

  it('jsonl_04_error_bucket_isolation', () => {
    const c = CASE_BY_ID.get('jsonl_04_error_bucket_isolation')!;
    const doc = (c.input.lines as string[]).join('\n');
    const rep = analyzeDatasetQuality(doc, 'alpaca', 2048);
    expect(rep.total_lines).toBe(c.expected.total_lines);
    expect(rep.valid_count).toBe(c.expected.valid_count);
    expect(rep.blank_count).toBe(c.expected.blank_count);
    expect(rep.malformed_count).toBe(c.expected.malformed_count);
    expect(rep.error_bucket_count).toBe(c.expected.error_bucket_count);
    expect(rep.valid_source_line_ids).toEqual(c.expected.valid_source_line_ids);
    expect(rep.error_source_line_ids).toEqual(c.expected.error_source_line_ids);
    expect(rep.zero_length_in_valid_histogram).toBe(false);
  });

  it('jsonl_05_duplicate_keys_and_loss_mask_truncation', () => {
    const c = CASE_BY_ID.get('jsonl_05_duplicate_keys_and_loss_mask_truncation')!;
    const dupLine = String(c.input.raw_duplicate_key_line);
    const cleanLine = String(c.input.clean_line);
    expect(hasDuplicateKeys(parseJsonObjectLine(dupLine)!)).toBe(true);
    expect(hasDuplicateKeys(parseJsonObjectLine(cleanLine)!)).toBe(false);

    const doc = JSON.stringify({
      instruction: String(c.input.prompt_text),
      output: String(c.input.output_text),
    });
    const rep = analyzeDatasetQuality(doc, 'alpaca', Number(c.input.seq_len));
    const row = rep.rows[0]!;
    expect(row.prompt_tokens).toBe(c.expected.prompt_tokens);
    expect(row.output_tokens).toBe(c.expected.output_tokens);
    expect(row.rho_loss).toBeCloseTo(Number(c.expected.rho_loss), 5);
    expect(row.low_loss_mask_warning).toBe(true);
    expect(row.truncation_warning).toBe(true);
  });

  it('jsonl_06_nfkc_exact_dedup_and_short_strings', async () => {
    const c = CASE_BY_ID.get('jsonl_06_nfkc_exact_dedup_and_short_strings')!;
    const lines = c.input.lines as string[];
    const doc = lines.join('\n');
    const rep = analyzeDatasetQuality(doc, 'alpaca', 2048);
    expect(rep.unique_count).toBe(c.expected.unique_count);
    expect(rep.exact_duplicate_count + rep.normalized_duplicate_count).toBe(c.expected.duplicate_count);
    expect(rep.kept_source_line_ids).toEqual(c.expected.kept_source_line_ids);
    expect(rep.duplicate_source_line_ids).toEqual(c.expected.duplicate_source_line_ids);
    expect(rep.rows[0]?.normalized_key).toBe(c.expected.normalized_key_line1);
    const sha = await sha256Hex(doc);
    expect(sha).toBe(c.expected.snapshot_sha256);
  });

  it('regression: POSIX trailing newline produces zero phantom blank errors, double newline catches real blank', () => {
    const posixDoc =
      '{"instruction":"q1","output":"a1"}\n{"instruction":"q2","output":"a2"}\n';
    const repPosix = analyzeDatasetQuality(posixDoc, 'alpaca', 2048);
    expect(repPosix.total_lines).toBe(2);
    expect(repPosix.valid_count).toBe(2);
    expect(repPosix.blank_count).toBe(0);
    expect(repPosix.error_bucket_count).toBe(0);

    const crlfPosix = '{"instruction":"q1","output":"a1"}\r\n';
    const repCrlf = analyzeDatasetQuality(crlfPosix, 'alpaca', 2048);
    expect(repCrlf.total_lines).toBe(1);
    expect(repCrlf.error_bucket_count).toBe(0);

    const trailingBlank = '{"instruction":"q1","output":"a1"}\n\n';
    const repBlank = analyzeDatasetQuality(trailingBlank, 'alpaca', 2048);
    expect(repBlank.total_lines).toBe(2);
    expect(repBlank.blank_count).toBe(1);
    expect(repBlank.error_bucket_count).toBe(1);
  });

  it('regression: detects nested duplicate JSON keys inside nested objects and arrays', () => {
    const nestedObj = '{"instruction":"a","output":"b","meta":{"k":1,"k":2}}';
    const nestedArr = '{"conversations":[{"from":"human","value":"hi","value":"dup"},{"from":"gpt","value":"ok"}]}';
    const cleanNested = '{"conversations":[{"from":"human","value":"hi"},{"from":"gpt","value":"ok"}]}';

    expect(hasDuplicateKeysInRawLine(nestedObj)).toBe(true);
    expect(hasDuplicateKeysInRawLine(nestedArr)).toBe(true);
    expect(hasDuplicateKeysInRawLine(cleanNested)).toBe(false);

    const repObj = analyzeDatasetQuality(nestedObj, 'alpaca', 2048);
    expect(repObj.duplicate_key_count).toBe(1);
    expect(repObj.rows[0]?.has_duplicate_keys).toBe(true);

    const repArr = analyzeDatasetQuality(nestedArr, 'sharegpt', 2048);
    expect(repArr.valid_count).toBe(1);
    expect(repArr.duplicate_key_count).toBe(1);
    expect(repArr.rows[0]?.has_duplicate_keys).toBe(true);
  });

  it('regression: enforces Alpaca, ShareGPT, and JSONL schema parity in analyzeDatasetQuality', () => {
    const badAlpaca = '{"instruction":"only_instr"}\n{"instruction":"ok","output":"good"}\n';
    const repAlpaca = analyzeDatasetQuality(badAlpaca, 'alpaca', 2048);
    expect(repAlpaca.valid_count).toBe(1);
    expect(repAlpaca.malformed_count).toBe(1);
    expect(repAlpaca.rows[0]?.error_reason).toBe('missing_output');

    const badSharegpt = '{"conversations":[{"from":"human","value":"only_one"}]}\n';
    const repSg = analyzeDatasetQuality(badSharegpt, 'sharegpt', 2048);
    expect(repSg.valid_count).toBe(0);
    expect(repSg.malformed_count).toBe(1);

    const emptyJsonl = '{}\n{"prompt":"p","completion":"c"}\n';
    const repJl = analyzeDatasetQuality(emptyJsonl, 'jsonl', 2048);
    expect(repJl.valid_count).toBe(1);
    expect(repJl.malformed_count).toBe(1);
  });
});

describe('Domain E — ExperimentSpec Round-Trip Hyperparams (4 cases, real engines)', () => {
  it('spec_01_qlora_r32_rslora_all7_roundtrip', () => {
    const c = CASE_BY_ID.get('spec_01_qlora_r32_rslora_all7_roundtrip')!;
    const inp = c.input;
    const lora = computeUniformLora({
      num_layers: 28,
      hidden_size: 3584,
      kv_dim: 512,
      intermediate_size: 18944,
      total_model_params: 7_615_616_512,
      target_modules: inp.target_modules as string[],
      rank: Number(inp.lora_rank),
      alpha: Number(inp.lora_alpha),
      rs_lora: Boolean(inp.rs_lora),
    });
    expect(lora.trainable_params).toBe(c.expected.expected_trainable_params);
    expect(isValidQuantModeCombo(String(inp.quant), 'lora')).toBe(true);
  });

  it('spec_02_bf16_lora_t4_rejected_l4_selected', () => {
    const c = CASE_BY_ID.get('spec_02_bf16_lora_t4_rejected_l4_selected')!;
    const inp = c.input;
    const vram = computeVramBreakdown({
      params_b: 7.0,
      quant: inp.quant as QuantMethod,
      mode: 'lora',
      lora_rank: Number(inp.lora_rank),
      seq_len: Number(inp.seq_len),
      batch_size: Number(inp.batch_size),
    });
    expect(vram.requires_bf16).toBe(c.expected.require_bf16);
    expect(vram.gpu_assessments.find((g) => g.id === 'T4')?.status).toBe(c.expected.t4_status);
    expect(vram.recommended_gpu).toBe(c.expected.recommended_gpu);
  });

  it('spec_03_comfy_diffusion_spec_roundtrip', () => {
    const c = CASE_BY_ID.get('spec_03_comfy_diffusion_spec_roundtrip')!;
    const inp = c.input;
    const preset = c.expected.comfy_preset as Record<string, unknown>;
    const diff = computeDiffusionSpec({
      family: 'sdxl',
      width: Number(inp.width),
      height: Number(inp.height),
      frames: Number(inp.frames),
      steps: Number(inp.diffusion_steps),
      cfg: Number(inp.diffusion_cfg),
    });
    expect(diff.steps).toBe(preset.steps);
    expect(diff.cfg).toBe(preset.cfg);
    expect(diff.latent_channels).toBe(preset.latent_channels);
    expect(diff.quote_allowed_by_gpu.L4).toBe(c.expected.vram_gate_passed_on_l4);
  });

  it('spec_04_invalid_quant_full_ft_rejected', () => {
    const c = CASE_BY_ID.get('spec_04_invalid_quant_full_ft_rejected')!;
    const vram = computeVramBreakdown({
      params_b: 7.0,
      quant: c.input.quant as QuantMethod,
      mode: 'full',
      seq_len: Number(c.input.seq_len),
      batch_size: Number(c.input.batch_size),
    });
    expect(vram.valid_combo).toBe(c.expected.valid);
    expect(vram.invalid_combo_code).toBe(c.expected.error_code);
    expect(vram.recommended_gpu).toBeNull();
  });
});
