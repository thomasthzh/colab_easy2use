import { computeAdmissionReserveMicroCu, parseExactBase10 } from './math/admission';
import { computeDiffusionSpec } from './sim/diffusionEngine';
import { computeVramBreakdown } from './sim/vramEngine';
export { computeAdmissionReserveMicroCu };
import type {
  AcceleratorId,
  AcceleratorSpec,
  AppSettings,
  DatasetFormat,
  DatasetValidationError,
  DatasetValidationResult,
  GpuCompatEntry,
  JuicerMode,
  JuicerOutcome,
  Lang,
  LoraMathRequest,
  LoraMathResponse,
  RecipeItem,
  TelemetrySample,
  VramEstimateRequest,
  VramEstimateResponse,
  VramFitStatus,
} from './types';

/**
 * Exact base-10 ROUND_HALF_UP matching Python's:
 * `float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))`
 * Eliminates IEEE-754 binary `.toFixed()` boundary drift (e.g. 0.015 -> 0.02, 1.075 -> 1.08, 40.005 -> 40.01).
 */
export function roundDecimalHalfUp(value: number, digits = 2): number {
  if (!Number.isFinite(value)) return 0;
  if (value === 0) return 0;

  const neg = value < 0;
  const str = String(Math.abs(value));
  const [mantissa = '0', expPart] = str.split(/[eE]/);
  const exp = expPart ? parseInt(expPart, 10) : 0;
  const [intStr = '0', fracStr = ''] = mantissa.split('.');
  const rawDigits = (intStr + fracStr).replace(/^0+/, '') || '0';
  if (rawDigits === '0') return 0;

  // Value = BigInt(rawDigits) * 10^(exp - fracStr.length)
  // Scaled by 10^(digits + 1) to inspect the rounding digit:
  const shift = exp - fracStr.length + digits + 1;
  let scaledPlusOne: bigint;
  if (shift >= 0) {
    scaledPlusOne = BigInt(rawDigits + '0'.repeat(shift));
  } else {
    const drop = -shift;
    if (drop > rawDigits.length) {
      scaledPlusOne = 0n;
    } else {
      scaledPlusOne = BigInt(rawDigits.slice(0, rawDigits.length - drop) || '0');
    }
  }

  const quotient = scaledPlusOne / 10n;
  const rem = scaledPlusOne % 10n;
  const roundedInt = rem >= 5n ? quotient + 1n : quotient;

  const divisor = 10 ** Math.max(0, digits);
  const result = Number(roundedInt) / divisor;
  return neg ? -result : result;
}

/**
 * Exact base-10 ROUND_FLOOR division matching Python's:
 * `int((Decimal(str(num)) / Decimal(str(den))).to_integral_value(rounding=ROUND_FLOOR))`
 * Eliminates IEEE-754 drift (e.g. 1.2 / 0.4 === 3, 0.3 / 0.1 === 3).
 */
export function divideDecimalFloor(numerator: number | string, denominator: number | string): number {
  const numVal = typeof numerator === 'number' ? numerator : Number(numerator);
  const denVal = typeof denominator === 'number' ? denominator : Number(denominator);
  if (!Number.isFinite(numVal) || !Number.isFinite(denVal) || denVal === 0) {
    return 0;
  }
  const num = parseExactBase10(numerator);
  const den = parseExactBase10(denominator);
  if (num.digits === 0n || den.digits === 0n) return 0;

  const shift = num.exp10 - den.exp10;
  let scaledNum = num.digits;
  let scaledDen = den.digits;
  if (shift >= 0) {
    scaledNum *= 10n ** BigInt(shift);
  } else {
    scaledDen *= 10n ** BigInt(-shift);
  }

  const q = scaledNum / scaledDen;
  const rem = scaledNum % scaledDen;
  const neg = num.neg !== den.neg;
  if (!neg) return Number(q);
  return -Number(rem > 0n ? q + 1n : q);
}

export function resolveFallbackChain(
  requested: AcceleratorId,
  serverDefault: readonly AcceleratorId[],
  opts: {
    auto_fallback?: boolean;
    fallback_chain?: readonly AcceleratorId[] | null;
    allow_higher?: boolean;
    max_rate_per_hour?: number | null;
  } = {}
): AcceleratorId[] {
  const rateOf = (id: AcceleratorId) => CANONICAL_GPUS.find((g) => g.id === id)?.rate_per_hour ?? Infinity;
  const reqRate = rateOf(requested);
  if (opts.auto_fallback === false) return [requested];
  const rawList = opts.fallback_chain === null || opts.fallback_chain === undefined ? serverDefault : opts.fallback_chain;
  if (rawList.length === 0) return [requested];
  if (opts.allow_higher) {
    if (opts.max_rate_per_hour == null || !Number.isFinite(opts.max_rate_per_hour)) {
      throw new Error('allow_higher requires explicit max_rate_per_hour');
    }
    const maxRate = opts.max_rate_per_hour;
    const out: AcceleratorId[] = [requested];
    for (const cand of rawList) {
      if (out.includes(cand)) continue;
      if (rateOf(cand) <= maxRate) out.push(cand);
    }
    return out;
  }
  const out: AcceleratorId[] = [requested];
  let prevRate = reqRate;
  for (const cand of rawList) {
    if (out.includes(cand)) continue;
    const candRate = rateOf(cand);
    if (candRate <= prevRate) {
      out.push(cand);
      prevRate = candRate;
    }
  }
  return out;
}

/**
 * Exact base-10 rational division + ROUND_HALF_UP matching Python's:
 * `float((Decimal(str(num)) / Decimal(str(den))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))`
 * Eliminates pre-rounding binary float division drift (e.g. 0.35 / 10.0 -> 0.04, 1.16 / 1.6 -> 0.73).
 */
export function divideDecimalHalfUp(numerator: number, denominator: number, digits = 2): number {
  if (!Number.isFinite(numerator) || !Number.isFinite(denominator) || denominator === 0) {
    return 0;
  }
  if (numerator === 0) return 0;

  const neg = (numerator < 0) !== (denominator < 0);
  const num = parseExactBase10(numerator);
  const den = parseExactBase10(denominator);
  if (num.digits === 0n || den.digits === 0n) return 0;

  // Compute floor((num.digits * 10^(num.exp10 - den.exp10 + digits + 1)) / den.digits)
  const shift = num.exp10 - den.exp10 + digits + 1;
  let scaledNum = num.digits;
  let scaledDen = den.digits;
  if (shift >= 0) {
    scaledNum *= 10n ** BigInt(shift);
  } else {
    scaledDen *= 10n ** BigInt(-shift);
  }

  const quotient = scaledNum / scaledDen;
  const rem = scaledNum % scaledDen;
  // Half-up check on next decimal digit (or exact rational midpoint >= 0.5 of 10^-digits):
  // Since quotient already includes the (digits + 1)-th decimal digit:
  const qMain = quotient / 10n;
  const tenthDigit = quotient % 10n;
  const roundedInt = tenthDigit >= 5n ? qMain + 1n : qMain;
  void rem;

  const divisor = 10 ** Math.max(0, digits);
  const result = Number(roundedInt) / divisor;
  return neg ? -result : result;
}

/** Canonical two-decimal CU formatter per ARCHITECTURE.md Section 3. */
export function formatCu(value: number | null | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return '—';
  }
  return roundDecimalHalfUp(value, 2).toFixed(2);
}

export function normalizeTsMs(ts: number | null | undefined): number {
  if (typeof ts !== 'number' || !Number.isFinite(ts) || ts <= 0) {
    return 0;
  }
  return ts < 1e12 ? ts * 1000 : ts;
}

/**
 * Rejects missing (<=0), stale (> maxAgeMs), and implausibly future (< -maxFutureSkewMs) sensor timestamps.
 */
export function isFreshSensorTimestamp(
  rawTs: number | null | undefined,
  nowMs = Date.now(),
  maxAgeMs = 15_000,
  maxFutureSkewMs = 2_000
): boolean {
  const tsMs = normalizeTsMs(rawTs);
  if (tsMs <= 0) return false;
  const ageMs = nowMs - tsMs;
  return ageMs >= -maxFutureSkewMs && ageMs <= maxAgeMs;
}

export const CANONICAL_GPUS: AcceleratorSpec[] = [
  {
    id: 'T4',
    name: 'NVIDIA T4',
    vram_gb: 16,
    usable_vram_gib: 15.0,
    rate_per_hour: 1.1,
    tier: 'Economy',
    tier_zh: '经济档',
    tflops_fp16: 65.0,
    supports_bf16: false,
    arch: 'sm_75',
  },
  {
    id: 'L4',
    name: 'NVIDIA L4',
    vram_gb: 24,
    usable_vram_gib: 22.5,
    rate_per_hour: 1.6,
    tier: 'Balanced',
    tier_zh: '均衡主力',
    tflops_fp16: 121.0,
    supports_bf16: true,
    arch: 'sm_89',
  },
  {
    id: 'A100',
    name: 'NVIDIA A100',
    vram_gb: 40,
    usable_vram_gib: 39.0,
    rate_per_hour: 7.5,
    tier: 'Fast',
    tier_zh: '高速计算',
    tflops_fp16: 312.0,
    supports_bf16: true,
    arch: 'sm_80',
  },
  {
    id: 'G4',
    name: 'RTX PRO 6000 (G4)',
    vram_gb: 96,
    usable_vram_gib: 94.5,
    rate_per_hour: 10.0,
    tier: 'Flagship VRAM',
    tier_zh: '超大显存旗舰',
    tflops_fp16: null,
    supports_bf16: true,
    arch: 'sm_120',
  },
  {
    id: 'H100',
    name: 'NVIDIA H100',
    vram_gb: 80,
    usable_vram_gib: 79.0,
    rate_per_hour: 12.5,
    tier: 'Flagship Speed',
    tier_zh: '极速算力旗舰',
    tflops_fp16: 989.0,
    supports_bf16: true,
    arch: 'sm_90',
  },
];

export const VALID_GPU_IDS: ReadonlySet<AcceleratorId> = new Set<AcceleratorId>([
  'T4',
  'L4',
  'A100',
  'G4',
  'H100',
]);

export const GPU_MAP: Record<AcceleratorId, AcceleratorSpec> = {
  T4: CANONICAL_GPUS[0]!,
  L4: CANONICAL_GPUS[1]!,
  A100: CANONICAL_GPUS[2]!,
  G4: CANONICAL_GPUS[3]!,
  H100: CANONICAL_GPUS[4]!,
};

export function getGpuSpec(id: string | null | undefined): AcceleratorSpec {
  const upper = (id ?? 'L4').toUpperCase() as AcceleratorId;
  return GPU_MAP[upper] ?? GPU_MAP.L4;
}

export function gpuSupportsAcceleratorConstraints(
  gpuId: AcceleratorId,
  opts?: { minVramGb?: number | null; requireBf16?: boolean }
): boolean {
  const spec = getGpuSpec(gpuId);
  if (opts?.requireBf16 && gpuId === 'T4') {
    return false;
  }
  if (opts?.minVramGb && opts.minVramGb > 0 && spec.vram_gb < opts.minVramGb) {
    return false;
  }
  return true;
}

/**
 * Single authoritative fallback chain resolver shared across Cockpit, Cost-Preview Modal, and POST /api/v1/gpu/start.
 * Strictly honors explicitly empty `settings.fallback_chain = []` without inventing defaults.
 */
export function resolveConfiguredFallbackChain(settings: AppSettings | null): AcceleratorId[] {
  const rawList = settings !== null ? settings.fallback_chain : ['L4', 'A100', 'T4'];
  const out: AcceleratorId[] = [];
  for (const item of rawList) {
    const upper = String(item).toUpperCase() as AcceleratorId;
    if (VALID_GPU_IDS.has(upper) && !out.includes(upper)) {
      out.push(upper);
    }
  }
  return out;
}

export function resolveEffectiveFallbackChain(
  requestedGpu: AcceleratorId | null,
  settings: AppSettings | null,
  opts?: { minVramGb?: number | null; requireBf16?: boolean }
): AcceleratorId[] {
  if (!requestedGpu) return [];
  const autoFallback = settings !== null ? settings.auto_fallback : true;
  if (!autoFallback) {
    return [requestedGpu];
  }
  const configured = resolveConfiguredFallbackChain(settings);
  const merged: AcceleratorId[] = [requestedGpu];
  for (const candidate of configured) {
    if (!merged.includes(candidate) && gpuSupportsAcceleratorConstraints(candidate, opts)) {
      merged.push(candidate);
    }
  }
  return merged;
}

export function computeVramFitForValues(
  minVramGb: number,
  recVramGb: number,
  requiresGpu: boolean,
  gpuVramGb: number | null
): { fit: VramFitStatus; reason_zh: string; reason_en: string } {
  if (!requiresGpu || minVramGb <= 0) {
    return {
      fit: 'fits',
      reason_zh: '本地 0-CU 运行，无需云端 GPU 显存',
      reason_en: 'Runs locally at 0 CU — no cloud GPU VRAM required',
    };
  }
  if (gpuVramGb === null || gpuVramGb <= 0) {
    return {
      fit: 'unknown',
      reason_zh: `请先选择 GPU（最低需要 ${minVramGb} GB，推荐 ${recVramGb} GB）`,
      reason_en: `Select a GPU first (min ${minVramGb} GB, recommended ${recVramGb} GB)`,
    };
  }
  if (gpuVramGb >= recVramGb) {
    return {
      fit: 'fits',
      reason_zh: `显存充裕（当前 ${gpuVramGb} GB，推荐 ${recVramGb} GB）`,
      reason_en: `Fits comfortably (${gpuVramGb} GB available, recommended ${recVramGb} GB)`,
    };
  }
  if (gpuVramGb >= minVramGb) {
    return {
      fit: 'tight',
      reason_zh: `可运行但较紧凑（满足最低 ${minVramGb} GB，建议开启 4-bit 量化或升级至 ${recVramGb} GB+）`,
      reason_en: `Tight VRAM (meets ${minVramGb} GB min; enable 4-bit quant or upgrade to ${recVramGb} GB+)`,
    };
  }
  return {
    fit: 'insufficient',
    reason_zh: `显存不足（当前 ${gpuVramGb} GB，最低要求 ${minVramGb} GB）`,
    reason_en: `Insufficient VRAM (${gpuVramGb} GB available; requires at least ${minVramGb} GB)`,
  };
}

export const CANONICAL_RECIPES: RecipeItem[] = [
  {
    id: 'marimo',
    name: 'Marimo AI Lab',
    stars: '12.8k',
    category: 'notebook',
    min_vram_gb: 0,
    recommended_vram_gb: 0,
    description_zh: '本地 0-CU 交互式 AI 原理实验室：滑块直观体验 LoRA、量化与扩散采样。',
    description_en: 'Local 0-CU reactive notebooks to explore LoRA, quantization, and diffusion interactively.',
    proxy_path: '/marimo/',
    port_key: 'marimo',
    requires_gpu: false,
    status: 'idle',
    stage: 'idle',
    progress_pct: 0,
    stage_message: '',
    vram_fit: 'fits',
    vram_reason_zh: '本地 0-CU 运行，无需云端 GPU 显存',
    vram_reason_en: 'Runs locally at 0 CU — no cloud GPU VRAM required',
    install_eta_s: 5,
  },
  {
    id: 'llama',
    name: 'LLaMA-Factory',
    stars: '46.5k',
    category: 'finetune',
    min_vram_gb: 16,
    recommended_vram_gb: 24,
    description_zh: '零代码大模型微调面板：可视化配置 QLoRA / LoRA、数据集与训练损失曲线。',
    description_en: 'Zero-code LLM fine-tuning WebUI for QLoRA/LoRA training, dataset inspection, and eval.',
    proxy_path: '/llama/',
    port_key: 'llama',
    requires_gpu: true,
    status: 'idle',
    stage: 'idle',
    progress_pct: 0,
    stage_message: '',
    vram_fit: 'fits',
    vram_reason_zh: '显存充裕（推荐 24 GB）',
    vram_reason_en: 'Fits comfortably on 24 GB+ VRAM',
    install_eta_s: 95,
  },
  {
    id: 'comfy',
    name: 'ComfyUI',
    stars: '72.0k',
    category: 'media',
    min_vram_gb: 12,
    recommended_vram_gb: 24,
    description_zh: '节点式扩散图像与视频工作流引擎，支持 Flux / SDXL 与自定义节点管线。',
    description_en: 'Node-based diffusion studio for Flux, SDXL, ControlNet, and video workflow pipelines.',
    proxy_path: '/comfy/',
    port_key: 'comfy',
    requires_gpu: true,
    status: 'idle',
    stage: 'idle',
    progress_pct: 0,
    stage_message: '',
    vram_fit: 'fits',
    vram_reason_zh: '适配扩散图像与视频生成工作流',
    vram_reason_en: 'Ready for diffusion image and video pipelines',
    install_eta_s: 110,
  },
  {
    id: 'webui',
    name: 'Open WebUI',
    stars: '88.0k',
    category: 'inference',
    min_vram_gb: 16,
    recommended_vram_gb: 24,
    description_zh: '现代化私有大模型对话与知识库 RAG 界面，直连远端 Colab 推理服务。',
    description_en: 'Modern self-hosted LLM chat & RAG workspace connected directly to your Colab runtime.',
    proxy_path: '/webui/',
    port_key: 'webui',
    requires_gpu: true,
    status: 'idle',
    stage: 'idle',
    progress_pct: 0,
    stage_message: '',
    vram_fit: 'fits',
    vram_reason_zh: '24 GB 适配主流对话与量化推理模型',
    vram_reason_en: '24 GB fits standard chat and quantized inference models',
    install_eta_s: 85,
  },
  {
    id: 'files',
    name: 'FileBrowser',
    stars: '28.4k',
    category: 'ops',
    min_vram_gb: 1,
    recommended_vram_gb: 1,
    description_zh: '可视化管理云端 Colab 文件、权重 Checkpoint 与 LoRA 产物，支持上传下载。',
    description_en: 'Visual web file manager for Colab datasets, checkpoints, and LoRA adapters.',
    proxy_path: '/files/',
    port_key: 'files',
    requires_gpu: true,
    status: 'idle',
    stage: 'idle',
    progress_pct: 0,
    stage_message: '',
    vram_fit: 'fits',
    vram_reason_zh: '轻量运维文件服务，几乎不占用显存',
    vram_reason_en: 'Lightweight file manager sidecar with minimal VRAM footprint',
    install_eta_s: 20,
  },
  {
    id: 'tb',
    name: 'TensorBoard',
    stars: '7.2k',
    category: 'ops',
    min_vram_gb: 1,
    recommended_vram_gb: 1,
    description_zh: '实时追踪训练 Loss、学习率调度与梯度分布的可视化实验看板。',
    description_en: 'Real-time training loss, learning rate schedule, and scalar experiment tracker.',
    proxy_path: '/tb/',
    port_key: 'tb',
    requires_gpu: true,
    status: 'idle',
    stage: 'idle',
    progress_pct: 0,
    stage_message: '',
    vram_fit: 'fits',
    vram_reason_zh: 'CPU 旁路采集指标，不挤占显存',
    vram_reason_en: 'CPU-side telemetry reader with negligible VRAM overhead',
    install_eta_s: 25,
  },
];

const JUICER_MODE_CONFIG: Record<
  JuicerMode,
  { recommended_gpu: AcceleratorId; cu_per_lora: number; cu_per_video: number; cu_per_image: number }
> = {
  economy: {
    recommended_gpu: 'T4',
    cu_per_lora: 9.8,
    cu_per_video: 7.5,
    cu_per_image: 0.4,
  },
  balanced: {
    recommended_gpu: 'L4',
    cu_per_lora: 13.8,
    cu_per_video: 10.0,
    cu_per_image: 0.555,
  },
  fastest: {
    recommended_gpu: 'H100',
    cu_per_lora: 22.0,
    cu_per_video: 16.0,
    cu_per_image: 0.9,
  },
};

export function computeLocalJuicer(balanceInput: number, mode: JuicerMode): JuicerOutcome {
  const safeBalance = Math.max(0, Number.isFinite(balanceInput) ? balanceInput : 0);
  const cfg = JUICER_MODE_CONFIG[mode] ?? JUICER_MODE_CONFIG.balanced;
  const hours_by_gpu: Record<string, number> = {};
  for (const gpu of CANONICAL_GPUS) {
    hours_by_gpu[gpu.id] = divideDecimalHalfUp(safeBalance, gpu.rate_per_hour, 2);
  }

  return {
    lora_runs: safeBalance > 0 ? divideDecimalFloor(safeBalance, cfg.cu_per_lora) : 0,
    video_clips: safeBalance > 0 ? divideDecimalFloor(safeBalance, cfg.cu_per_video) : 0,
    image_gens: safeBalance > 0 ? divideDecimalFloor(safeBalance, cfg.cu_per_image) : 0,
    hours_by_gpu,
    recommended_gpu: cfg.recommended_gpu,
    mode,
  };
}

const DEFAULT_MODULE_NAMES_4 = ['q_proj', 'k_proj', 'v_proj', 'o_proj'] as const;
const DEFAULT_MODULE_NAMES_7 = [
  'q_proj',
  'k_proj',
  'v_proj',
  'o_proj',
  'gate_proj',
  'up_proj',
  'down_proj',
] as const;

export function computeLocalLoraMath(req: LoraMathRequest): LoraMathResponse {
  const h = Math.max(64, Math.trunc(req.hidden_size));
  const layers = Math.max(1, Math.trunc(req.num_layers));
  const r = Math.max(1, Math.trunc(req.rank));
  const a = Math.max(0.01, Number(req.alpha));
  const rsLora = Boolean(req.rs_lora);

  const inferredKv =
    req.kv_dim ?? (h === 3584 ? 512 : h === 4096 || h === 5120 || h === 8192 ? 1024 : h);
  const inferredFf =
    req.ffn_dim ??
    (h === 3584 ? 18944 : h === 4096 ? 14336 : h === 5120 ? 13824 : h === 8192 ? 28672 : h * 4);

  const names =
    req.target_module_names && req.target_module_names.length > 0
      ? req.target_module_names
      : req.target_modules === 7
        ? [...DEFAULT_MODULE_NAMES_7]
        : req.target_modules === 4
          ? [...DEFAULT_MODULE_NAMES_4]
          : null;

  let base_params = 0;
  let trainable_params = 0;

  if (names) {
    for (const name of names) {
      let dIn = h;
      let dOut = h;
      if (name === 'k_proj' || name === 'v_proj') {
        dOut = inferredKv;
      } else if (name === 'gate_proj' || name === 'up_proj') {
        dOut = inferredFf;
      } else if (name === 'down_proj') {
        dIn = inferredFf;
        dOut = h;
      }
      base_params += layers * dIn * dOut;
      trainable_params += layers * r * (dIn + dOut);
    }
  } else {
    const modules = Math.max(1, Math.trunc(req.target_modules));
    base_params = layers * modules * h * h;
    trainable_params = layers * modules * (2 * h * r);
  }

  const ratioOfTarget = base_params > 0 ? (trainable_params / base_params) * 100 : 0;
  const totalModel = req.total_model_params && req.total_model_params > 0 ? req.total_model_params : undefined;
  const ratioOfModel = totalModel ? (trainable_params / totalModel) * 100 : undefined;
  const reduction_pct = roundDecimalHalfUp(Math.max(0, 100 - ratioOfTarget), 4);
  const adapter_mib = roundDecimalHalfUp((trainable_params * 2) / (1024 * 1024), 4);
  const scaling_factor = roundDecimalHalfUp(rsLora ? a / Math.sqrt(r) : a / r, 6);

  return {
    base_params,
    total_model_params: totalModel,
    trainable_params,
    reduction_pct,
    ratio_of_target_pct: roundDecimalHalfUp(ratioOfTarget, 6),
    ratio_of_model_pct: ratioOfModel !== undefined ? roundDecimalHalfUp(ratioOfModel, 6) : undefined,
    adapter_mb: roundDecimalHalfUp(adapter_mib, 2),
    adapter_mib,
    scaling_factor,
    rs_lora: rsLora,
    evidence_level: 'exact',
  };
}

/**
 * Calibrated GiB (2^30) VRAM estimator delegated directly to src/sim/vramEngine.ts
 * so legacy helpers stay strictly in parity with the 0-CU Lab engine.
 */
export function computeLocalVramEstimate(req: VramEstimateRequest): VramEstimateResponse {
  const numKvHeads =
    req.kv_dim !== undefined && Number.isFinite(req.kv_dim)
      ? Math.max(1, Math.round(req.kv_dim / 128))
      : undefined;
  const res = computeVramBreakdown({
    params_b: req.params_b,
    quant: req.quant,
    mode: req.mode,
    lora_rank: req.lora_rank,
    seq_len: req.seq_len,
    batch_size: req.batch_size,
    num_layers: req.num_layers,
    num_kv_heads: numKvHeads,
    head_dim: numKvHeads !== undefined ? 128 : undefined,
  });

  const weights_gb = roundDecimalHalfUp(res.weights_gib, 2);
  const kv_cache_gb = roundDecimalHalfUp(res.kv_cache_gib, 2);
  const gradients_gb = roundDecimalHalfUp(res.gradients_gib, 2);
  const optimizer_gb = roundDecimalHalfUp(res.optimizer_gib, 2);
  const activations_gb = roundDecimalHalfUp(res.activations_gib, 2);
  const total_gb = roundDecimalHalfUp(res.total_gib, 2);

  const gpu_compat: GpuCompatEntry[] = res.gpu_assessments.map((g) => ({
    id: g.id,
    name: g.name,
    vram_gb: g.vram_gb,
    usable_vram_gib: g.usable_gib,
    status: g.status,
    headroom_gb: roundDecimalHalfUp(g.headroom_gib, 2),
    reason: g.reason_code,
    tflops_fp16: g.tflops_fp16,
  }));

  return {
    weights_gb,
    kv_cache_gb,
    gradients_gb,
    optimizer_gb,
    activations_gb,
    total_gb,
    gpu_compat,
    recommended_gpu: res.recommended_gpu,
  };
}

export interface DiffusionLabResult {
  curve: { step: number; alphaBar: number; snrDb: number }[];
  vramGb: number;
  estSecondsL4: number;
  cuCostByGpu: Record<AcceleratorId, number | null>;
  latentShape: string;
}

/**
 * Diffusion trajectory & VRAM-gated cost helper delegated directly to src/sim/diffusionEngine.ts.
 */
export function computeDiffusionEstimate(params: {
  steps: number;
  cfg: number;
  width: number;
  height: number;
  frames: number;
  family?: 'sdxl' | 'flux' | 'video';
}): DiffusionLabResult {
  const family = params.family ?? (params.frames > 1 ? 'video' : 'sdxl');
  const spec = computeDiffusionSpec({
    family,
    width: params.width,
    height: params.height,
    frames: params.frames,
    steps: params.steps,
    cfg: params.cfg,
    is_distilled_preset: params.steps === 1 && params.cfg <= 1,
  });

  const cuCostByGpu = {} as Record<AcceleratorId, number | null>;
  let estSecondsL4 = 0.2;
  for (const q of spec.gpu_quotes) {
    cuCostByGpu[q.id] = q.cu_per_image !== null ? roundDecimalHalfUp(q.cu_per_image, 6) : null;
    if (q.id === 'L4' && q.est_seconds !== null) {
      estSecondsL4 = roundDecimalHalfUp(q.est_seconds, 2);
    }
  }

  return {
    curve: spec.trajectory.map((pt) => ({
      step: pt.step,
      alphaBar: pt.alpha_bar,
      snrDb: pt.clamped_snr_db,
    })),
    vramGb: spec.required_vram_gib,
    estSecondsL4,
    cuCostByGpu,
    latentShape: spec.latent_shape_text,
  };
}

export const STARTER_ALPACA_RECORDS_EN = [
  {
    instruction: 'Explain how LoRA reduces trainable optimizer VRAM during LLM fine-tuning.',
    input: 'Target model: 7B parameters in 4-bit NF4 precision (QLoRA).',
    output:
      'QLoRA stores the 7B base weights frozen in compact 4-bit NF4 and trains only rank-r adapter matrices A and B, slashing gradient and AdamW optimizer state memory by over 99%.',
  },
  {
    instruction: 'Write a Python helper to inspect available CUDA GPU memory headroom safely.',
    input: '',
    output:
      'import torch\nfree_bytes, total_bytes = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)\nprint(f"Free VRAM: {free_bytes / 1024**3:.2f} GB")',
  },
  {
    instruction: 'Summarize why dual-signal idle watchdogs prevent wasted Colab Compute Units.',
    input: 'Signals: HTTP gateway activity + remote nvidia-smi GPU utilization.',
    output:
      'Checking both signals stops forgotten idle notebooks automatically while vetoing shutdown whenever an unattended training job keeps GPU utilization above threshold.',
  },
];

export const STARTER_ALPACA_RECORDS_ZH = [
  {
    instruction: '解释 QLoRA 如何在大模型微调过程中显著降低可训练优化器显存占用。',
    input: '目标模型：4-bit NF4 精度下的 7B 参数基座模型。',
    output:
      'QLoRA 将 7B 基座模型权重冻结在紧凑的 4-bit NF4 格式中，仅训练低秩适配器矩阵 A 与 B，从而将梯度与 AdamW 一阶/二阶动量显存开销削减 99% 以上。',
  },
  {
    instruction: '编写一段 Python 辅助函数，用于安全查询当前 CUDA 显卡剩余可用显存。',
    input: '',
    output:
      'import torch\nfree_bytes, total_bytes = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)\nprint(f"可用显存: {free_bytes / 1024**3:.2f} GB")',
  },
  {
    instruction: '总结为什么双信号防空转看门狗能够避免 Colab 计算单元 (CU) 浪费。',
    input: '检测信号：本地网关交互活跃度 + 远端 nvidia-smi 核心利用率。',
    output:
      '同时校验双信号既能在忘记关闭空闲环境时自动释放计费实例，又能在后台无人值守跑训使 GPU 保持忙碌时主动拦截关机。',
  },
];

export function buildStarterJsonl(format: DatasetFormat, lang: Lang = 'zh'): string {
  const records = lang === 'zh' ? STARTER_ALPACA_RECORDS_ZH : STARTER_ALPACA_RECORDS_EN;
  if (format === 'sharegpt') {
    const rows = records.map((r) => ({
      conversations: [
        { from: 'human', value: r.input ? `${r.instruction}\n\n${r.input}` : r.instruction },
        { from: 'gpt', value: r.output },
      ],
    }));
    return rows.map((row) => JSON.stringify(row)).join('\n');
  }
  if (format === 'jsonl') {
    const genericRows = records.map((r, idx) => ({
      id: idx + 1,
      verified: true,
      prompt: r.instruction,
      completion: r.output,
    }));
    return genericRows.map((row) => JSON.stringify(row)).join('\n');
  }
  return records.map((row) => JSON.stringify(row)).join('\n');
}

export function localizeRemoteValidationMessage(msg: string, lineNo: number, lang: Lang): string {
  if (lang !== 'zh') return msg;
  if (/[\u4e00-\u9fff]/.test(msg)) return msg;

  const lower = msg.toLowerCase();

  // 1. Turn-specific ShareGPT errors MUST be matched BEFORE row-level object checks!
  const turnMatch = /conversations\[(\d+)\]/i.exec(msg);
  if (turnMatch) {
    const turnIdx = turnMatch[1];
    if (lower.includes('must be an object')) {
      return `第 ${lineNo} 行：conversations[${turnIdx}] 必须是 JSON 对象 {...}`;
    }
    if (lower.includes("'from'") || lower.includes("'role'")) {
      return `第 ${lineNo} 行：conversations[${turnIdx}] 缺少非空角色字段 "from" 或 "role"`;
    }
    if (lower.includes("'value'") || lower.includes("'content'")) {
      return `第 ${lineNo} 行：conversations[${turnIdx}] 缺少非空内容字段 "value" 或 "content"`;
    }
    return `第 ${lineNo} 行：conversations[${turnIdx}] 对话轮次结构不合法`;
  }

  // 2. JSON syntax / non-finite constants (zero English text leaked in Chinese mode)
  const colMatch = /col\s+(\d+)/i.exec(msg);
  if (lower.includes('invalid json') || lower.includes('expecting') || lower.includes('jsondecodeerror')) {
    return colMatch
      ? `第 ${lineNo} 行（第 ${colMatch[1]} 列）：JSON 语法解析错误，请检查引号、逗号或括号闭合`
      : `第 ${lineNo} 行：JSON 语法解析错误，请检查引号、逗号或括号闭合`;
  }
  if (lower.includes('non-finite') || lower.includes('nan') || lower.includes('infinity')) {
    return `第 ${lineNo} 行：不支持非有限数值常量 (NaN / Infinity)`;
  }

  // 3. Row-level non-object type mismatch: `Expected a JSON object on line X, got list.`
  if (
    lower.includes('expected a json object') ||
    lower.includes('must be a json object') ||
    lower.includes('row must be a json object')
  ) {
    const gotMatch = /got\s+([a-zA-Z0-9_]+)/i.exec(msg);
    const typeMap: Record<string, string> = {
      list: '数组 []',
      array: '数组 []',
      int: '整数',
      float: '浮点数',
      number: '数值',
      str: '字符串',
      string: '字符串',
      bool: '布尔值',
      boolean: '布尔值',
      nonetype: '空值 null',
      null: '空值 null',
    };
    const rawGot = gotMatch?.[1]?.toLowerCase() ?? '';
    const zhGot = typeMap[rawGot];
    return zhGot
      ? `第 ${lineNo} 行：每一行必须是一个 JSON 对象 {...}（当前为 ${zhGot}）`
      : `第 ${lineNo} 行：每一行必须是一个 JSON 对象 {...}`;
  }

  // 4. Alpaca / ShareGPT / Generic JSONL schema errors
  if (lower.includes("'instruction'")) {
    return `第 ${lineNo} 行：Alpaca 格式缺少非空字符串字段 "instruction"`;
  }
  if (lower.includes("'output'")) {
    return `第 ${lineNo} 行：Alpaca 格式缺少非空字符串字段 "output"`;
  }
  if (lower.includes("'input'")) {
    return `第 ${lineNo} 行：Alpaca 可选字段 "input" 必须为字符串`;
  }
  if (lower.includes('at least 2') || lower.includes('conversations')) {
    return `第 ${lineNo} 行：ShareGPT 格式要求 "conversations" 数组至少包含 2 个有效对话轮次`;
  }
  if (lower.includes('cannot be empty') || lower.includes('is empty')) {
    return `第 ${lineNo} 行：JSON 对象不能为空 {}`;
  }
  if (lower.includes('unsupported format')) {
    return `第 ${lineNo} 行：不支持的数据集格式`;
  }
  return `第 ${lineNo} 行：数据记录结构未通过格式校验`;
}

export function localizeValidationResult(
  result: DatasetValidationResult,
  lang: Lang
): DatasetValidationResult {
  if (lang !== 'zh') return result;
  return {
    ...result,
    errors: (result.errors ?? []).map((e) => ({
      line: e.line,
      message: localizeRemoteValidationMessage(e.message, e.line, lang),
    })),
  };
}

/**
 * Exact parity with backend/colab_easy2use/services/datasets.py:_validate_row_schema
 * Including ShareGPT >= 2 turns rule, exact field selection ('from' in turn ? turn.from : turn.role),
 * and full ZH / EN localized validation messages.
 */
export function validateDatasetLocally(
  format: DatasetFormat,
  contentText: string,
  lang: Lang = 'zh'
): DatasetValidationResult {
  const isZh = lang === 'zh';
  const lines = contentText.split(/\r?\n/);
  const errors: DatasetValidationError[] = [];
  let total_rows = 0;
  let valid_rows = 0;

  lines.forEach((rawLine, idx) => {
    const lineNo = idx + 1;
    const trimmed = rawLine.trim();
    if (!trimmed) {
      return;
    }
    total_rows += 1;
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'syntax error';
      errors.push({
        line: lineNo,
        message: isZh
          ? `第 ${lineNo} 行：JSON 语法解析错误，请检查引号、逗号或括号闭合`
          : `Line ${lineNo}: Invalid JSON (${msg})`,
      });
      return;
    }

    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      errors.push({
        line: lineNo,
        message: isZh
          ? `第 ${lineNo} 行：每一行必须是一个 JSON 对象 {...}`
          : `Line ${lineNo}: Row must be a JSON object {...}`,
      });
      return;
    }

    const obj = parsed as Record<string, unknown>;
    if (format === 'alpaca') {
      if (typeof obj.instruction !== 'string' || !obj.instruction.trim()) {
        errors.push({
          line: lineNo,
          message: isZh
            ? `第 ${lineNo} 行：Alpaca 格式缺少非空字符串字段 "instruction"`
            : `Line ${lineNo}: Alpaca row requires a non-empty string 'instruction'.`,
        });
        return;
      }
      if (typeof obj.output !== 'string' || !obj.output.trim()) {
        errors.push({
          line: lineNo,
          message: isZh
            ? `第 ${lineNo} 行：Alpaca 格式缺少非空字符串字段 "output"`
            : `Line ${lineNo}: Alpaca row requires a non-empty string 'output'.`,
        });
        return;
      }
      if (obj.input !== undefined && obj.input !== null && typeof obj.input !== 'string') {
        errors.push({
          line: lineNo,
          message: isZh
            ? `第 ${lineNo} 行：Alpaca 可选字段 "input" 必须为字符串`
            : `Line ${lineNo}: Alpaca 'input' field must be a string.`,
        });
        return;
      }
    } else if (format === 'sharegpt') {
      if (!Array.isArray(obj.conversations) || obj.conversations.length < 2) {
        errors.push({
          line: lineNo,
          message: isZh
            ? `第 ${lineNo} 行：ShareGPT 格式要求 "conversations" 数组至少包含 2 个对话轮次`
            : `Line ${lineNo}: ShareGPT row requires a 'conversations' array with at least 2 turns.`,
        });
        return;
      }
      for (let tIdx = 0; tIdx < obj.conversations.length; tIdx++) {
        const turn = obj.conversations[tIdx];
        if (!turn || typeof turn !== 'object' || Array.isArray(turn)) {
          errors.push({
            line: lineNo,
            message: isZh
              ? `第 ${lineNo} 行：conversations[${tIdx}] 必须是 JSON 对象`
              : `Line ${lineNo}: conversations[${tIdx}] must be an object.`,
          });
          return;
        }
        const t = turn as Record<string, unknown>;
        const role = 'from' in t ? t.from : t.role;
        const val = 'value' in t ? t.value : t.content;
        if (typeof role !== 'string' || !role.trim()) {
          errors.push({
            line: lineNo,
            message: isZh
              ? `第 ${lineNo} 行：conversations[${tIdx}] 缺少非空角色字段 "from" 或 "role"`
              : `Line ${lineNo}: conversations[${tIdx}] requires non-empty string 'from' or 'role'.`,
          });
          return;
        }
        if (typeof val !== 'string' || !val.trim()) {
          errors.push({
            line: lineNo,
            message: isZh
              ? `第 ${lineNo} 行：conversations[${tIdx}] 缺少非空内容字段 "value" 或 "content"`
              : `Line ${lineNo}: conversations[${tIdx}] requires non-empty string 'value' or 'content'.`,
          });
          return;
        }
      }
    } else {
      if (Object.keys(obj).length === 0) {
        errors.push({
          line: lineNo,
          message: isZh
            ? `第 ${lineNo} 行：JSON 对象不能为空 {}`
            : `Line ${lineNo}: JSON object cannot be empty.`,
        });
        return;
      }
    }

    valid_rows += 1;
  });

  if (total_rows === 0) {
    errors.push({
      line: 1,
      message: isZh
        ? '数据集为空，请至少添加 1 条 JSONL 记录。'
        : 'Dataset is empty; add at least 1 JSONL record.',
    });
  }

  return {
    valid: total_rows > 0 && errors.length === 0,
    total_rows,
    valid_rows,
    invalid_rows: total_rows - valid_rows,
    errors,
  };
}

export interface SparklineGeometry {
  linePaths: string[];
  areaPaths: string[];
  dots: { x: number; y: number; value: number }[];
  gapSegments: { x1: number; x2: number }[];
  latestValue: number | null;
  hasAnyData: boolean;
}

export function buildTimeWindowSparkline(
  samples: TelemetrySample[],
  extractor: (s: TelemetrySample) => number | null | undefined,
  width: number,
  height: number,
  minBound = 0,
  maxBound?: number,
  nowMs = Date.now()
): SparklineGeometry {
  const padX = 4;
  const padY = 6;
  const innerW = Math.max(10, width - padX * 2);
  const innerH = Math.max(10, height - padY * 2);
  const windowMs = 60_000;
  const maxStepGapMs = 12_500;
  const maxFutureSkewMs = 2_000;

  if (samples.length === 0) {
    return {
      linePaths: [],
      areaPaths: [],
      dots: [],
      gapSegments: [{ x1: padX, x2: width - padX }],
      latestValue: null,
      hasAnyData: false,
    };
  }

  // Strictly reject missing/invalid (ts <= 0) and implausibly future (> now + 2s) timestamps!
  const normalized = samples
    .map((s) => ({ ts: normalizeTsMs(s.ts), val: extractor(s) }))
    .filter((s) => s.ts > 0 && s.ts <= nowMs + maxFutureSkewMs)
    .sort((a, b) => a.ts - b.ts);

  if (normalized.length === 0) {
    return {
      linePaths: [],
      areaPaths: [],
      dots: [],
      gapSegments: [{ x1: padX, x2: width - padX }],
      latestValue: null,
      hasAnyData: false,
    };
  }

  const anchorMs = nowMs;
  const startMs = anchorMs - windowMs;
  const inWindow = normalized.filter((s) => s.ts >= startMs);

  const validNums = inWindow
    .map((s) => s.val)
    .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));

  if (validNums.length === 0) {
    return {
      linePaths: [],
      areaPaths: [],
      dots: [],
      gapSegments: [{ x1: padX, x2: width - padX }],
      latestValue: null,
      hasAnyData: false,
    };
  }

  const computedMax = Math.max(...validNums, minBound + 1);
  const hi = maxBound !== undefined ? Math.max(maxBound, computedMax) : computedMax * 1.1;
  const lo = minBound;
  const span = Math.max(1e-6, hi - lo);
  const baselineY = padY + innerH;

  const xForTs = (ts: number) => {
    const ratio = Math.min(1, Math.max(0, (ts - startMs) / windowMs));
    return padX + ratio * innerW;
  };
  const yForVal = (val: number) => {
    const clamped = Math.min(hi, Math.max(lo, val));
    return padY + innerH - ((clamped - lo) / span) * innerH;
  };

  const linePaths: string[] = [];
  const areaPaths: string[] = [];
  const dots: { x: number; y: number; value: number }[] = [];
  const gapSegments: { x1: number; x2: number }[] = [];

  let currentRun: { x: number; y: number; value: number; ts: number }[] = [];
  let lastValidX: number | null = null;

  const flushRun = () => {
    if (currentRun.length === 0) return;
    if (currentRun.length === 1) {
      const pt = currentRun[0]!;
      dots.push(pt);
      linePaths.push(
        `M ${Math.max(padX, pt.x - 2).toFixed(1)} ${pt.y.toFixed(1)} L ${Math.min(
          width - padX,
          pt.x + 2
        ).toFixed(1)} ${pt.y.toFixed(1)}`
      );
    } else {
      const d = currentRun
        .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`)
        .join(' ');
      linePaths.push(d);
      const first = currentRun[0]!;
      const last = currentRun[currentRun.length - 1]!;
      areaPaths.push(
        `${d} L ${last.x.toFixed(1)} ${baselineY.toFixed(1)} L ${first.x.toFixed(1)} ${baselineY.toFixed(1)} Z`
      );
      dots.push(last);
    }
    lastValidX = currentRun[currentRun.length - 1]!.x;
    currentRun = [];
  };

  let pendingNullGapStartX: number | null = null;

  for (const pt of inWindow) {
    const x = xForTs(pt.ts);
    const v = pt.val;
    if (typeof v === 'number' && Number.isFinite(v)) {
      const prevInRun = currentRun[currentRun.length - 1];
      if (prevInRun && pt.ts - prevInRun.ts > maxStepGapMs) {
        flushRun();
        gapSegments.push({ x1: prevInRun.x, x2: x });
      } else if (pendingNullGapStartX !== null) {
        gapSegments.push({ x1: pendingNullGapStartX, x2: x });
        pendingNullGapStartX = null;
      }
      currentRun.push({ x, y: yForVal(v), value: v, ts: pt.ts });
    } else {
      if (currentRun.length > 0) {
        const prevX = currentRun[currentRun.length - 1]!.x;
        flushRun();
        pendingNullGapStartX = prevX;
      } else if (pendingNullGapStartX === null) {
        pendingNullGapStartX = lastValidX ?? x;
      }
    }
  }
  flushRun();

  if (pendingNullGapStartX !== null) {
    gapSegments.push({ x1: pendingNullGapStartX, x2: width - padX });
  }

  const tail = inWindow[inWindow.length - 1];
  const latestValue =
    tail &&
    typeof tail.val === 'number' &&
    Number.isFinite(tail.val) &&
    isFreshSensorTimestamp(tail.ts, nowMs, 15_000)
      ? tail.val
      : null;

  return {
    linePaths,
    areaPaths,
    dots,
    gapSegments,
    latestValue,
    hasAnyData: true,
  };
}
