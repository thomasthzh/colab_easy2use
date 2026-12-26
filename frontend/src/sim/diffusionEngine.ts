import { LAB_GPUS } from './vramEngine';
import type { AcceleratorId, VramFitStatusV2 } from '../types';

export type DiffusionFamily = 'sdxl' | 'flux' | 'video' | 'wan21';
export type GeometricTargetId = 'rings' | 'grid' | 'prism';

export const DIFFUSION_STEPS_MIN = 4;
export const DIFFUSION_STEPS_MAX = 60;
export const DIFFUSION_CFG_MIN = 1;
export const DIFFUSION_CFG_MAX = 16;
export const DIFFUSION_CANVAS_SIZE = 128;

export interface VpSnrPoint {
  alpha_bar: number; raw_snr_db: number | null; clamped_snr_db: number; display: string; is_nan: boolean;
}

export function computeVpSnrDb(ab: number, clamp = 40): VpSnrPoint {
  if (!Number.isFinite(ab) || ab >= 1) return { alpha_bar: 1, raw_snr_db: null, clamped_snr_db: clamp, display: '+∞ dB', is_nan: false };
  if (ab <= 0) return { alpha_bar: 0, raw_snr_db: null, clamped_snr_db: -clamp, display: '-∞ dB', is_nan: false };
  const raw = 10 * Math.log10(ab / (1 - ab));
  const c = Math.max(-clamp, Math.min(clamp, raw));
  return {
    alpha_bar: ab,
    raw_snr_db: raw,
    clamped_snr_db: c,
    display: Math.abs(raw) >= clamp ? `${raw > 0 ? '+' : '-'}${clamp.toFixed(0)} dB` : `${raw >= 0 ? '+' : ''}${raw.toFixed(1)} dB`,
    is_nan: false,
  };
}

export function cosineAlphaBar(t: number): number {
  if (t <= 0) return 1;
  if (t >= 1) return 0;
  const f = Math.cos(((t + 0.008) / 1.008) * (Math.PI / 2));
  return Math.max(0, Math.min(1, f * f));
}

export interface DdimStepResult { x0_pred: number; x_prev: number; stochastic_sigma: number; }

export function ddimStep(xT: number, eps: number, abT: number, abP: number, eta = 0, z = 0): DdimStepResult {
  const aT = Math.max(1e-8, Math.min(1 - 1e-8, abT));
  const aP = Math.max(0, Math.min(1, abP));
  const e = Math.max(0, Math.min(1, eta));
  const x0 = (xT - Math.sqrt(1 - aT) * eps) / Math.sqrt(aT);
  const sig = e > 0 && aP > 0 && aP < 1 ? e * Math.sqrt(Math.max(0, ((1 - aP) / (1 - aT)) * Math.max(0, 1 - aT / aP))) : 0;
  return { x0_pred: x0, x_prev: Math.sqrt(aP) * x0 + Math.sqrt(Math.max(0, 1 - aP - sig * sig)) * eps + sig * z, stochastic_sigma: sig };
}

export interface DiffusionTrajectoryPoint {
  step: number; t: number; alpha_bar: number; raw_snr_db: number | null; clamped_snr_db: number; snr_display: string;
}

export interface DiffusionGpuQuote {
  id: AcceleratorId; name: string; usable_gib: number; rate_per_hour: number; status: VramFitStatusV2;
  quote_allowed: boolean; est_seconds: number | null; cu_per_image: number | null; mcu_per_image: number | null;
  cu_per_100_images: number | null; formatted_per_item: string; formatted_per_100: string; reason_code: string | null;
}

export interface DiffusionSpecInput {
  family: DiffusionFamily; width: number; height: number; frames: number; steps: number; cfg: number;
  eta?: number; is_distilled_preset?: boolean; required_vram_gib_override?: number; temporal_ratio?: number;
}

export interface DiffusionSpecResult {
  family: DiffusionFamily; is_distilled_preset: boolean; steps: number; steps_min: number; steps_max: number;
  cfg: number; eta: number; latent_channels: number; latent_frames: number; latent_shape: number[]; latent_shape_text: string;
  nfe_per_step: number; total_nfe: number; required_vram_gib: number; requires_bf16: boolean; vram_gate_before_quote: true;
  trajectory: DiffusionTrajectoryPoint[]; trajectory_point_count: number; gpu_quotes: DiffusionGpuQuote[];
  quote_allowed_by_gpu: Record<AcceleratorId, boolean>; recommended_gpu: AcceleratorId | null;
}

const BASE_SEC: Record<AcceleratorId, number> = { T4: 32, L4: 16, A100: 5.5, G4: 4, H100: 2.8 };

export const formatAdaptiveCu = (cu: number | null) =>
  cu === null || !Number.isFinite(cu) ? '—' : cu < 0.01 ? `${(cu * 1000).toFixed(2)} mCU` : `${cu.toFixed(4)} CU`;

export function computeDiffusionVramGib(family: DiffusionFamily, w: number, h: number, frames: number, cfg: number): number {
  const px = (w * h) / 1048576;
  const v = family === 'flux' ? 23.6 + 2.4 * px * (cfg > 1 ? 1 : 0.85)
    : family === 'video' || family === 'wan21' ? 14 + 30.8 * (Math.max(1, frames) / 97) * ((w * h) / 589824)
    : 9.6 + 2.2 * px * (cfg > 1 ? 1 : 0.65);
  return Number(v.toFixed(1));
}

export function validateDistilledDiffusion(steps: number, cfg: number, isDistilled: boolean) {
  const nfePer = cfg > 1 ? 2 : 1;
  return { nfe_per_step: nfePer, total_nfe: Math.max(1, Math.trunc(steps)) * nfePer, distilled_cfg_valid: !isDistilled || cfg <= 1 };
}

export function computeDiffusionSpec(inp: DiffusionSpecInput): DiffusionSpecResult {
  const dist = Boolean(inp.is_distilled_preset);
  const steps = dist ? 1 : Math.max(4, Math.min(60, Math.trunc(inp.steps)));
  const cfg = dist ? 1 : Math.max(1, Math.min(16, Number(inp.cfg)));
  const eta = Math.max(0, Math.min(1, Number(inp.eta ?? 0)));
  const isWan = inp.family === 'wan21';
  const fam = isWan ? 'video' : inp.family;
  const frames = fam === 'video' ? Math.max(1, Math.trunc(inp.frames)) : 1;

  const ch = fam === 'sdxl' ? 4 : 16;
  const lh = Math.max(1, Math.round(inp.height / 8)), lw = Math.max(1, Math.round(inp.width / 8));
  const tRatio = inp.temporal_ratio ?? (isWan ? 4 : 8);
  const lf = frames <= 1 ? 1 : Math.max(1, Math.ceil((frames - 1) / tRatio) + 1);
  const shape = fam === 'video' && frames > 1 ? [1, ch, lf, lh, lw] : [1, ch, lh, lw];

  const nfePer = dist ? 1 : cfg > 1 ? 2 : 1;
  const totalNfe = steps * nfePer;
  const reqGib = inp.required_vram_gib_override ?? computeDiffusionVramGib(fam, inp.width, inp.height, frames, cfg);
  const reqBf16 = fam === 'flux';

  const trajectory: DiffusionTrajectoryPoint[] = Array.from({ length: steps + 1 }, (_, i) => {
    const t = steps ? 1 - i / steps : 0;
    const snr = computeVpSnrDb(cosineAlphaBar(t), 40);
    return { step: i, t, alpha_bar: snr.alpha_bar, raw_snr_db: snr.raw_snr_db, clamped_snr_db: snr.clamped_snr_db, snr_display: snr.display };
  });

  const px = (inp.width * inp.height) / 1048576;
  const mult = fam === 'video' ? 1 + (frames - 1) * 0.14 : fam === 'flux' ? 1.45 : 1;
  const quoteAllowed = {} as Record<AcceleratorId, boolean>;
  let firstFits: AcceleratorId | null = null;
  let firstTight: AcceleratorId | null = null;

  const gpuQuotes: DiffusionGpuQuote[] = LAB_GPUS.map((g) => {
    const u = g.usable_vram_gib;
    const noBf16 = reqBf16 && !g.supports_bf16;
    const ok = !noBf16 && reqGib <= u;
    quoteAllowed[g.id] = ok;
    const status = noBf16 ? 'unsupported' : !ok ? 'insufficient' : u - reqGib >= Math.max(2, u * 0.15) ? 'fits' : 'tight';
    if (status === 'fits') firstFits ??= g.id;
    else if (status === 'tight') firstTight ??= g.id;
    const secs = ok
      ? Math.max(dist ? 0.25 : 0.2, BASE_SEC[g.id] * px * (dist ? 0.089 : (totalNfe / 48) * mult))
      : null;
    const cu = secs !== null ? (secs / 3600) * g.rate_per_hour : null;
    const cu100 = cu !== null ? cu * 100 : null;
    return {
      id: g.id, name: g.name, usable_gib: u, rate_per_hour: g.rate_per_hour,
      status,
      quote_allowed: ok, est_seconds: secs, cu_per_image: cu, mcu_per_image: cu !== null ? cu * 1000 : null, cu_per_100_images: cu100,
      formatted_per_item: formatAdaptiveCu(cu),
      formatted_per_100: cu100 !== null ? `${cu100.toFixed(cu100 < 1 ? 3 : 2)} CU` : '—',
      reason_code: noBf16 ? 'bf16_unsupported_sm75' : ok ? null : 'vram_gate_blocked',
    };
  });
  const rec: AcceleratorId | null = firstFits ?? firstTight;

  return {
    family: fam, is_distilled_preset: dist, steps, steps_min: 4, steps_max: 60, cfg, eta,
    latent_channels: ch, latent_frames: lf, latent_shape: shape, latent_shape_text: `[${shape.join(', ')}]`,
    nfe_per_step: nfePer, total_nfe: totalNfe, required_vram_gib: reqGib, requires_bf16: reqBf16,
    vram_gate_before_quote: true, trajectory, trajectory_point_count: trajectory.length,
    gpu_quotes: gpuQuotes, quote_allowed_by_gpu: quoteAllowed, recommended_gpu: rec,
  };
}

const TARGET_CACHE = new Map<GeometricTargetId, Float32Array>();
const NOISE_CACHE = new Map<number, Float32Array>();

export function getGeometricTarget(id: GeometricTargetId): Float32Array {
  const c = TARGET_CACHE.get(id);
  if (c) return c;
  const buf = new Float32Array(49152);
  let k = 0;
  for (let y = 0; y < 128; y++) {
    const ny = (y - 64) / 64;
    for (let x = 0; x < 128; x++) {
      const nx = (x - 64) / 64;
      let r = -0.82, g = -0.8, b = -0.76;
      if (id === 'rings') {
        const d = Math.hypot(nx, ny);
        if (d < 0.18) { r = 0.96; g = 0.45; b = 0.1; }
        else if (d < 0.88) {
          if (Math.cos(d * 22) > 0) { r = 0.25; g = 0.65; b = 0.92; } else { r = -0.65; g = -0.45; b = -0.1; }
        }
      } else if (id === 'grid') {
        if (Math.abs(nx) < 0.03 || Math.abs(ny) < 0.03) { r = 0.92; g = 0.68; b = 0.25; }
        else if (Math.abs(((x % 16) - 8) / 8) > 0.82 || Math.abs(((y % 16) - 8) / 8) > 0.82) { r = g = 0.85; b = 0.88; }
        else if (((x >> 4) + (y >> 4)) & 1) { r = -0.35; g = 0.1; b = 0.55; }
        else { r = -0.78; g = -0.65; b = -0.45; }
      } else {
        const m = Math.abs(nx) + Math.abs(ny);
        if (m < 0.72) { r = 0.15 + 0.55 * (nx * 0.5 + 0.5); g = 0.3 + 0.4 * Math.sin((nx - ny) * 14); b = 0.88 - 0.35 * m; }
        else if (m < 0.82) { r = 0.95; g = 0.52; b = 0.18; }
      }
      buf[k++] = r; buf[k++] = g; buf[k++] = b;
    }
  }
  TARGET_CACHE.set(id, buf);
  return buf;
}

export function getSeededGaussianNoise(seed: number): Float32Array {
  const k = seed >>> 0;
  const c = NOISE_CACHE.get(k);
  if (c) return c;
  let a = k;
  const rnd = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const len = 49152, out = new Float32Array(len);
  for (let i = 0; i < len; i += 2) {
    const m = Math.sqrt(-2 * Math.log(Math.max(1e-7, rnd()))), ang = 2 * Math.PI * rnd();
    out[i] = m * Math.cos(ang);
    out[i + 1] = m * Math.sin(ang);
  }
  if (NOISE_CACHE.size > 8) NOISE_CACHE.clear();
  NOISE_CACHE.set(k, out);
  return out;
}

export function renderDiffusionRgbaFrame(p: {
  targetId: GeometricTargetId; stepIndex: number; totalSteps: number; eta: number; cfg: number;
  isDistilled: boolean; seed: number; peekX0: boolean; outRgba?: Uint8ClampedArray;
}): Uint8ClampedArray {
  const rgba = p.outRgba ?? new Uint8ClampedArray(65536);
  const tgt = getGeometricTarget(p.targetId);
  const eps = p.peekX0 ? null : getSeededGaussianNoise(p.seed);
  const tot = p.isDistilled ? 1 : Math.max(1, p.totalSteps);
  const st = Math.max(0, Math.min(tot, p.stepIndex));
  const ab = p.peekX0 ? 1 : cosineAlphaBar(1 - st / tot);
  const sAb = Math.sqrt(ab), s1Ab = Math.sqrt(Math.max(0, 1 - ab));
  const gain = p.peekX0 ? 1 : 0.88 + 0.12 * Math.log2(Math.max(1, p.cfg) + 1);
  const stoch = !p.peekX0 && p.eta > 0 && st > 0 && st < tot ? getSeededGaussianNoise((p.seed + st * 7919) >>> 0) : null;
  const eAmp = p.eta * 0.18 * s1Ab * sAb;
  for (let i = 0; i < 16384; i++) {
    const i3 = i * 3, i4 = i * 4;
    for (let c = 0; c < 3; c++) {
      const v = sAb * tgt[i3 + c]! * gain + (eps ? s1Ab * eps[i3 + c]! : 0) + (stoch ? stoch[i3 + c]! * eAmp : 0);
      rgba[i4 + c] = Math.max(0, Math.min(255, Math.round((v * 0.5 + 0.5) * 255)));
    }
    rgba[i4 + 3] = 255;
  }
  return rgba;
}
