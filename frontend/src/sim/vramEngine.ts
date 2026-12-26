import type { AcceleratorId, EvidenceLevel, QuantMethod, VramFitStatusV2 } from '../types';
import { MODEL_CATALOG, type CanonicalModelSpec } from './modelCatalog';

export const GIB_BYTES = 1073741824;

export interface LabGpuSpec {
  id: AcceleratorId;
  name: string;
  vram_gb: number;
  usable_vram_gib: number;
  rate_per_hour: number;
  tflops_fp16: number | null;
  supports_bf16: boolean;
  supports_fp8: boolean;
  arch: string;
}

const GPU_ROWS: readonly [AcceleratorId, string, number, number, number, number | null, boolean, boolean, string][] = [
  ['T4', 'NVIDIA T4', 16, 15, 1.1, 65, false, false, 'sm_75'],
  ['L4', 'NVIDIA L4', 24, 22.5, 1.6, 121, true, true, 'sm_89'],
  ['A100', 'NVIDIA A100', 40, 39, 7.5, 312, true, false, 'sm_80'],
  ['G4', 'RTX PRO 6000 (G4)', 96, 94.5, 10, null, true, true, 'sm_120'],
  ['H100', 'NVIDIA H100', 80, 79, 12.5, 989, true, true, 'sm_90'],
];

export const LAB_GPUS: readonly LabGpuSpec[] = GPU_ROWS.map(
  ([id, name, vram_gb, usable_vram_gib, rate_per_hour, tflops_fp16, supports_bf16, supports_fp8, arch]) => ({
    id,
    name,
    vram_gb,
    usable_vram_gib,
    rate_per_hour,
    tflops_fp16,
    supports_bf16,
    supports_fp8,
    arch,
  })
);

export interface QuantSpec {
  id: QuantMethod;
  label: string;
  bytesPerParam: number;
  evidence: EvidenceLevel;
  requiresBf16: boolean;
  requiresFp8: boolean;
}

const QUANT_ROWS: readonly [QuantMethod, string, number, EvidenceLevel, boolean, boolean][] = [
  ['fp32', 'FP32', 4, 'exact', false, false],
  ['fp16', 'FP16', 2, 'exact', false, false],
  ['bf16', 'BF16', 2, 'exact', true, false],
  ['fp8', 'FP8', 1.04, 'heuristic', false, true],
  ['int8', 'INT8', 1.04, 'heuristic', false, false],
  ['nf4', 'NF4 (4-bit)', 0.54, 'heuristic', false, false],
  ['q4_k_m', 'Q4_K_M', 0.62, 'heuristic', false, false],
];

export const QUANT_SPECS = Object.fromEntries(
  QUANT_ROWS.map(([id, label, bytesPerParam, evidence, requiresBf16, requiresFp8]) => [
    id,
    { id, label, bytesPerParam, evidence, requiresBf16, requiresFp8 },
  ])
) as Record<QuantMethod, QuantSpec>;

export type VramWorkloadMode = 'lora' | 'inference' | 'full';

export type VramModelPreset = CanonicalModelSpec;

export const VRAM_MODEL_PRESETS: readonly VramModelPreset[] = MODEL_CATALOG;

export function isValidQuantModeCombo(quant: QuantMethod | string, mode: VramWorkloadMode | string): boolean {
  const q = quant.toLowerCase();
  const m = mode.toLowerCase();
  if (m === 'full' && (q === 'nf4' || q === 'int8' || q === 'q4_k_m')) return false;
  return !(m === 'lora' && q === 'q4_k_m');
}

export interface VramGpuAssessment {
  id: AcceleratorId;
  name: string;
  vram_gb: number;
  usable_gib: number;
  rate_per_hour: number;
  tflops_fp16: number | null;
  display_tflops: string;
  supports_bf16: boolean;
  supports_fp8: boolean;
  arch: string;
  status: VramFitStatusV2;
  headroom_gib: number;
  comfort_margin_gib: number;
  reason_code: string | null;
}

export interface VramBreakdownInput {
  params_b: number;
  total_model_params?: number | null;
  trainable_params?: number | null;
  quant: QuantMethod;
  mode: VramWorkloadMode;
  lora_rank?: number;
  seq_len?: number;
  batch_size?: number;
  num_layers?: number;
  num_kv_heads?: number;
  head_dim?: number;
  kv_bytes_per_elem?: number;
  gamma_paged?: number;
  use_cache?: boolean;
  measured_gpu_id?: AcceleratorId | null;
}

export interface VramBreakdownResult {
  valid_combo: boolean;
  invalid_combo_code: string | null;
  bytes_per_param: number;
  quant_evidence_level: EvidenceLevel;
  kv_evidence_level: EvidenceLevel;
  requires_bf16: boolean;
  weights_bytes: number;
  weights_gib: number;
  kv_cache_bytes: number;
  kv_cache_gib: number;
  gradients_gib: number;
  optimizer_gib: number;
  activations_gib: number;
  total_gib: number;
  fp16_baseline_weights_gib: number;
  fp16_baseline_total_gib: number;
  decimal_gb_weights: number;
  training_kv_disabled: boolean;
  gpu_assessments: VramGpuAssessment[];
  recommended_gpu: AcceleratorId | null;
}

const ARCH_THRESH: readonly [number, number, number][] = [
  [4, 36, 2],
  [7.5, 28, 4],
  [10, 32, 8],
  [20, 48, 8],
  [40, 64, 8],
];

export function computeVramBreakdown(input: VramBreakdownInput): VramBreakdownResult {
  const exactTotal = input.total_model_params && input.total_model_params > 0 ? Math.round(input.total_model_params) : null;
  const paramsB = exactTotal !== null ? exactTotal / 1e9 : Math.max(0.1, Number(input.params_b));
  const totalParams = exactTotal ?? paramsB * 1e9;
  const qSpec = QUANT_SPECS[input.quant] ?? QUANT_SPECS.nf4;
  const mode = input.mode;
  const seqLen = Math.max(128, Math.trunc(Number.isFinite(input.seq_len) ? input.seq_len! : 2048));
  const batchSize = Math.max(1, Math.trunc(Number.isFinite(input.batch_size) ? input.batch_size! : 2));
  const rank = Math.max(1, Math.trunc(input.lora_rank ?? 16));
  const validCombo = isValidQuantModeCombo(input.quant, mode);

  const arch = ARCH_THRESH.find(([maxB]) => paramsB <= maxB);
  const numLayers = input.num_layers ?? arch?.[1] ?? 80;
  const numKvHeads = input.num_kv_heads ?? arch?.[2] ?? 8;
  const headDim = input.head_dim ?? 128;

  const trainingKvDisabled = mode !== 'inference' || input.use_cache === false;
  const kvBytes = trainingKvDisabled
    ? 0
    : Math.round(2 * numLayers * batchSize * seqLen * numKvHeads * headDim * (input.kv_bytes_per_elem ?? 2) * (input.gamma_paged ?? 1));
  const kvGib = kvBytes / GIB_BYTES;

  const weightsBytes = Math.round(totalParams * qSpec.bytesPerParam);
  const weightsGib = weightsBytes / GIB_BYTES;

  const scaleSqrt = Math.sqrt(paramsB / 7);
  const sbFactor = scaleSqrt * (seqLen / 2048) * (batchSize / 2);
  let gradGib = 0;
  let optGib = 0;
  let actGib = 0;

  if (mode === 'inference') {
    actGib = 0.4 + 0.25 * sbFactor;
  } else if (mode === 'lora') {
    if (input.trainable_params && input.trainable_params > 0) {
      gradGib = (input.trainable_params * 4) / GIB_BYTES;
      optGib = (input.trainable_params * 8) / GIB_BYTES;
    } else {
      const trainP = totalParams * 0.002 * (rank / 16);
      gradGib = (trainP * 4) / GIB_BYTES + 0.08 * scaleSqrt;
      optGib = (trainP * 8) / GIB_BYTES + 0.18 * scaleSqrt;
    }
    actGib = 1 + (qSpec.bytesPerParam >= 2 ? 1.25 : 1) * sbFactor;
  } else {
    const isFp32 = input.quant === 'fp32';
    gradGib = (totalParams * (isFp32 ? 4 : 2)) / GIB_BYTES;
    optGib = (totalParams * (isFp32 ? 8 : 12)) / GIB_BYTES;
    actGib = 1.5 + 2.2 * sbFactor;
  }

  const totalGib = weightsGib + kvGib + gradGib + optGib + actGib;
  const fp16BaseW = (totalParams * 2) / GIB_BYTES;

  let firstFits: AcceleratorId | null = null;
  let firstTight: AcceleratorId | null = null;
  // LAB_GPUS is already ordered by ascending rate_per_hour (1.1, 1.6, 7.5, 10.0, 12.5)
  const assessments: VramGpuAssessment[] = LAB_GPUS.map((gpu) => {
    const usable = gpu.usable_vram_gib;
    const comfort = Math.max(2, usable * 0.15);
    const headroom = usable - totalGib;
    let status: VramFitStatusV2;
    let reason: string | null = null;

    if (!validCombo) {
      status = 'unsupported';
      reason = 'invalid_quant_mode_combination';
    } else if (qSpec.requiresBf16 && !gpu.supports_bf16) {
      status = 'unsupported';
      reason = 'bf16_unsupported_sm75';
    } else if (qSpec.requiresFp8 && !gpu.supports_fp8) {
      status = 'unsupported';
      reason = 'fp8_unsupported';
    } else if (input.measured_gpu_id === gpu.id && headroom >= 0) {
      status = 'measured';
      firstFits ??= gpu.id;
    } else if (headroom >= comfort) {
      status = 'fits';
      firstFits ??= gpu.id;
    } else if (headroom >= 0) {
      status = 'tight';
      firstTight ??= gpu.id;
    } else if (headroom >= -0.5 && qSpec.evidence === 'heuristic') {
      status = 'uncertain';
      reason = 'near_boundary_heuristic';
    } else {
      status = 'insufficient';
    }

    return {
      id: gpu.id,
      name: gpu.name,
      vram_gb: gpu.vram_gb,
      usable_gib: usable,
      rate_per_hour: gpu.rate_per_hour,
      tflops_fp16: gpu.tflops_fp16,
      display_tflops: gpu.tflops_fp16 === null ? '—' : gpu.tflops_fp16.toFixed(0),
      supports_bf16: gpu.supports_bf16,
      supports_fp8: gpu.supports_fp8,
      arch: gpu.arch,
      status,
      headroom_gib: headroom,
      comfort_margin_gib: comfort,
      reason_code: reason,
    };
  });

  return {
    valid_combo: validCombo,
    invalid_combo_code: validCombo ? null : 'invalid_quant_mode_combination',
    bytes_per_param: qSpec.bytesPerParam,
    quant_evidence_level: qSpec.evidence,
    kv_evidence_level: 'exact',
    requires_bf16: qSpec.requiresBf16,
    weights_bytes: weightsBytes,
    weights_gib: weightsGib,
    kv_cache_bytes: kvBytes,
    kv_cache_gib: kvGib,
    gradients_gib: gradGib,
    optimizer_gib: optGib,
    activations_gib: actGib,
    total_gib: totalGib,
    fp16_baseline_weights_gib: fp16BaseW,
    fp16_baseline_total_gib: fp16BaseW + kvGib + gradGib + optGib + actGib,
    decimal_gb_weights: paramsB * qSpec.bytesPerParam,
    training_kv_disabled: trainingKvDisabled,
    gpu_assessments: assessments,
    recommended_gpu: validCombo ? (firstFits ?? firstTight) : null,
  };
}

export const NF4_CODEBOOK: readonly number[] = [
  -1, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
  -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0,
  0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
  0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1,
];

export interface OutlierQuantSimulation {
  injectOutliers: boolean;
  weights: number[];
  deqInt8: number[];
  deqNf4: number[];
  int8_scale: number;
  int8_normal_unique_levels: number[];
  int8_normal_level_count: number;
  int8_clean960_mse: number;
  nf4_block64_clean960_mse: number;
  nf4_beats_int8_on_clean_blocks: boolean;
  mse_reduction_ratio: number;
}

export function simulateOutlierQuantization(
  injectOutliers: boolean,
  opts?: { numOutliers?: number; outlierValue?: number; blockSize?: number }
): OutlierQuantSimulation {
  const N = 1024;
  const nOut = injectOutliers ? (opts?.numOutliers ?? 10) : 0;
  const outVal = opts?.outlierValue ?? 64;
  const blk = opts?.blockSize ?? 64;
  const nNorm = N - nOut;

  const weights: number[] = Array.from({ length: N }, (_, i) =>
    i < nNorm ? Number((nNorm > 1 ? -1 + (2 * i) / (nNorm - 1) : 0).toFixed(6)) : outVal
  );

  let gMax = 0;
  for (const w of weights) gMax = Math.max(gMax, Math.abs(w));
  const scale = (gMax || 1) / 127;

  const deqInt8 = new Array<number>(N);
  const lvls = new Set<number>();
  for (let i = 0; i < N; i++) {
    const q = Math.max(-127, Math.min(127, Math.round(weights[i]! / scale)));
    deqInt8[i] = q * scale;
    if (i < nNorm) lvls.add(q);
  }

  const deqNf4 = new Array<number>(N);
  for (let s = 0; s < N; s += blk) {
    const e = Math.min(N, s + blk);
    let bMax = 0;
    for (let i = s; i < e; i++) bMax = Math.max(bMax, Math.abs(weights[i]!));
    const sm = bMax || 1;
    for (let i = s; i < e; i++) {
      const xn = weights[i]! / sm;
      let best = NF4_CODEBOOK[0]!;
      let bestE = Math.abs(best - xn);
      for (let c = 1; c < 16; c++) {
        const l = NF4_CODEBOOK[c]!;
        const err = Math.abs(l - xn);
        if (err < bestE) {
          best = l;
          bestE = err;
        }
      }
      deqNf4[i] = best * sm;
    }
  }

  let sq8 = 0;
  let sq4 = 0;
  for (let i = 0; i < 960; i++) {
    const w = weights[i]!;
    sq8 += (w - deqInt8[i]!) ** 2;
    sq4 += (w - deqNf4[i]!) ** 2;
  }
  const mse8 = sq8 / 960;
  const mse4 = sq4 / 960;
  const uniq = [...lvls].sort((a, b) => a - b);

  return {
    injectOutliers,
    weights,
    deqInt8,
    deqNf4,
    int8_scale: scale,
    int8_normal_unique_levels: uniq,
    int8_normal_level_count: uniq.length,
    int8_clean960_mse: mse8,
    nf4_block64_clean960_mse: mse4,
    nf4_beats_int8_on_clean_blocks: mse4 < mse8,
    mse_reduction_ratio: mse4 > 0 ? mse8 / mse4 : 1,
  };
}
