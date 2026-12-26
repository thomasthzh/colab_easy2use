import type { EvidenceLevel, LoraTargetModule } from '../types';
import { MODEL_CATALOG, type CanonicalModelSpec } from './modelCatalog';

export const MIB_BYTES = 1048576;

export type LoraModelPreset = CanonicalModelSpec;

export const LORA_MODEL_PRESETS: readonly LoraModelPreset[] = MODEL_CATALOG;

export const ATTENTION_MODULES: readonly LoraTargetModule[] = ['q_proj', 'k_proj', 'v_proj', 'o_proj'];
export const ALL_LORA_MODULES: readonly LoraTargetModule[] = [...ATTENTION_MODULES, 'gate_proj', 'up_proj', 'down_proj'];

export interface HeterogeneousModuleSpec { name: string; d_in: number; d_out: number; rank: number; }
export interface HeterogeneousLayerSpec { layer: number; modules: HeterogeneousModuleSpec[]; }
export interface ModuleBreakdownEntry extends HeterogeneousModuleSpec { trainable_params: number; target_base_params: number; }

export interface LoraCalculationResult {
  trainable_params: number;
  target_base_params: number;
  total_model_params: number | null;
  scaling_factor: number;
  standard_scaling_factor: number;
  adapter_bf16_bytes: number;
  adapter_bf16_mib: number;
  adapter_grad_fp32_bytes: number;
  adapter_adamw_moments_bytes: number;
  ratio_vs_target_pct: number;
  ratio_vs_total_pct: number | null;
  requires_zoom_window: boolean;
  rs_lora: boolean;
  evidence_level: EvidenceLevel;
  per_module_breakdown: ModuleBreakdownEntry[];
}

export function resolveModuleDims(name: string, h: number, kv: number, ff: number): [number, number] {
  return name === 'k_proj' || name === 'v_proj' ? [h, kv] : name === 'gate_proj' || name === 'up_proj' ? [h, ff] : name === 'down_proj' ? [ff, h] : [h, h];
}

export function computeLoraScaling(rank: number, alpha: number, rsLora: boolean) {
  const r = Math.max(1, rank);
  const std = alpha / r;
  return { scaling_factor: rsLora ? alpha / Math.sqrt(r) : std, standard_scaling_factor: std };
}

function buildResult(
  trainable: number,
  targetBase: number,
  rank: number,
  alpha: number,
  rsLora: boolean,
  totalIn: number | null | undefined,
  breakdown: ModuleBreakdownEntry[]
): LoraCalculationResult {
  const sc = computeLoraScaling(rank, alpha, rsLora);
  const bf16 = trainable * 2;
  const total = totalIn && totalIn > 0 ? totalIn : null;
  const rTgt = targetBase > 0 ? (trainable / targetBase) * 100 : 0;
  const rTot = total !== null ? (trainable / total) * 100 : null;
  return {
    trainable_params: trainable,
    target_base_params: targetBase,
    total_model_params: total,
    ...sc,
    adapter_bf16_bytes: bf16,
    adapter_bf16_mib: bf16 / MIB_BYTES,
    adapter_grad_fp32_bytes: trainable * 4,
    adapter_adamw_moments_bytes: trainable * 8,
    ratio_vs_target_pct: rTgt,
    ratio_vs_total_pct: rTot,
    requires_zoom_window: (rTot ?? rTgt) < 10,
    rs_lora: rsLora,
    evidence_level: 'exact',
    per_module_breakdown: breakdown,
  };
}

export function computeHeterogeneousLora(p: {
  layers: HeterogeneousLayerSpec[];
  alpha: number;
  rank?: number;
  rs_lora?: boolean;
  total_model_params?: number | null;
}): LoraCalculationResult {
  let train = 0, base = 0, maxR = 0;
  const agg = new Map<string, ModuleBreakdownEntry>();
  for (const l of p.layers) {
    for (const m of l.modules) {
      const r = Math.max(0, Math.trunc(m.rank)), di = Math.max(1, Math.trunc(m.d_in)), do_ = Math.max(1, Math.trunc(m.d_out));
      if (r > maxR) maxR = r;
      const pt = r * (di + do_), pb = di * do_;
      train += pt; base += pb;
      const prev = agg.get(m.name);
      if (prev) { prev.trainable_params += pt; prev.target_base_params += pb; }
      else agg.set(m.name, { name: m.name, d_in: di, d_out: do_, rank: r, trainable_params: pt, target_base_params: pb });
    }
  }
  const refR = p.rank && p.rank > 0 ? Math.trunc(p.rank) : Math.max(1, maxR);
  return buildResult(train, base, refR, p.alpha, Boolean(p.rs_lora), p.total_model_params, [...agg.values()]);
}

export function computeUniformLora(p: {
  num_layers: number;
  hidden_size: number;
  kv_dim: number;
  intermediate_size?: number;
  total_model_params?: number | null;
  target_modules: readonly string[];
  rank: number;
  alpha: number;
  rs_lora?: boolean;
}): LoraCalculationResult {
  const L = Math.max(1, Math.trunc(p.num_layers));
  const h = Math.max(64, Math.trunc(p.hidden_size));
  const kv = Math.max(64, Math.trunc(p.kv_dim));
  const ff = Math.max(64, Math.trunc(p.intermediate_size ?? h * 4));
  const r = Math.max(1, Math.trunc(p.rank));
  let train = 0, base = 0;
  const bd: ModuleBreakdownEntry[] = p.target_modules.map((name) => {
    const [d_in, d_out] = resolveModuleDims(name, h, kv, ff);
    const trainable_params = L * r * (d_in + d_out);
    const target_base_params = L * d_in * d_out;
    train += trainable_params; base += target_base_params;
    return { name, d_in, d_out, rank: r, trainable_params, target_base_params };
  });
  return buildResult(train, base, r, p.alpha, Boolean(p.rs_lora), p.total_model_params, bd);
}

export const DEFAULT_W0_4X4: number[][] = [[1, -0.5, 0.25, 0], [0.5, 1, -0.25, 0.75], [-0.5, 0.25, 1, -0.5], [0, -0.75, 0.5, 1]];
export const DEFAULT_B_4X4: number[][] = [[0.5, -0.25, 0.25, 0], [0.25, 0.5, 0, -0.25], [-0.5, 0.25, 0.5, 0.25], [0, -0.5, 0.25, 0.5]];
export const DEFAULT_A_4X4: number[][] = [[1, 0, -0.5, 0.5], [-0.5, 1, 0.5, 0], [0.25, -0.25, 1, 0.25], [0, 0.5, -0.25, 1]];

export interface MacTerm { k: number; bVal: number; aVal: number; product: number; }
export interface CellMacTrace {
  row: number; col: number; terms: MacTerm[]; rawSum: number; scalingFactor: number; deltaVal: number; w0Val: number; wPrimeVal: number;
}
export interface MatrixLora4x4Result {
  rank: number; scaling_factor: number; standard_scaling_factor: number;
  delta_W: number[][]; W_prime: number[][]; w_prime_equals_delta_w: boolean; outer_products: number[][][]; max_abs_val: number;
}

export function computeMatrixLora4x4(p: { W0: number[][]; B: number[][]; A: number[][]; rank: number; alpha: number; rs_lora?: boolean }): MatrixLora4x4Result {
  const { W0, B, A } = p;
  const n = W0.length, r = Math.max(1, Math.min(4, Math.trunc(p.rank)));
  const sc = computeLoraScaling(r, p.alpha, Boolean(p.rs_lora));
  const outer = Array.from({ length: r }, (_, k) =>
    Array.from({ length: n }, (__, i) => Array.from({ length: n }, (___, j) => sc.scaling_factor * (B[i]?.[k] ?? 0) * (A[k]?.[j] ?? 0)))
  );
  let maxAbs = 0.001, allEq = true;
  const delta_W: number[][] = [], W_prime: number[][] = [];
  for (let i = 0; i < n; i++) {
    const dr: number[] = [], wr: number[] = [];
    for (let j = 0; j < n; j++) {
      let dw = 0;
      for (let k = 0; k < r; k++) dw += outer[k]![i]![j]!;
      const w0 = W0[i]?.[j] ?? 0, wp = w0 + dw;
      dr.push(dw); wr.push(wp);
      if (Math.abs(wp - dw) > 1e-9) allEq = false;
      maxAbs = Math.max(maxAbs, Math.abs(w0), Math.abs(dw), Math.abs(wp));
    }
    delta_W.push(dr); W_prime.push(wr);
  }
  return { rank: r, ...sc, delta_W, W_prime, w_prime_equals_delta_w: allEq, outer_products: outer, max_abs_val: maxAbs };
}

export function traceMatrixCellMac(W0: number[][], B: number[][], A: number[][], rank: number, alpha: number, rsLora: boolean, row: number, col: number): CellMacTrace {
  const r = Math.max(1, Math.min(4, Math.trunc(rank)));
  const sf = computeLoraScaling(r, alpha, rsLora).scaling_factor;
  let rawSum = 0;
  const terms: MacTerm[] = Array.from({ length: r }, (_, k) => {
    const bVal = B[row]?.[k] ?? 0, aVal = A[k]?.[col] ?? 0, product = bVal * aVal;
    rawSum += product;
    return { k, bVal, aVal, product };
  });
  const deltaVal = sf * rawSum, w0Val = W0[row]?.[col] ?? 0;
  return { row, col, terms, rawSum, scalingFactor: sf, deltaVal, w0Val, wPrimeVal: w0Val + deltaVal };
}
