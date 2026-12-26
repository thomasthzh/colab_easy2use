import React, { useMemo, useState } from 'react';
import { ATTENTION_MODULES, computeUniformLora } from '../../sim/loraEngine';
import {
  computeVramBreakdown, isValidQuantModeCombo, QUANT_SPECS, simulateOutlierQuantization, VRAM_MODEL_PRESETS, type VramWorkloadMode,
} from '../../sim/vramEngine';
import type { AcceleratorId, ExperimentSpec, Lang, QuantMethod, VramFitStatusV2 } from '../../types';
import { QuantOutlierCanvas } from '../../viz/QuantOutlierCanvas';
import { VramCapacityBar, type VramSegmentKey } from '../../viz/VramCapacityBar';
import { LabBadge, LabBtn, LabHandoffBar, LabPanelHead, LabRow, LabSlider, LabTable, tx, type LearnCfg } from './labUi';

export interface VramLabTabProps {
  lang: Lang;
  cfg: LearnCfg;
  patch: (p: Partial<LearnCfg>) => void;
  onEmitSpec: (partial: Partial<ExperimentSpec>, target: 'queue' | 'tools') => void;
}

const QUANTS: QuantMethod[] = ['nf4', 'q4_k_m', 'int8', 'bf16', 'fp16', 'fp32'];
const MODES: [VramWorkloadMode, string, string][] = [['lora', 'LoRA', 'LoRA'], ['inference', '推理', 'Infer'], ['full', '全量', 'Full FT']];
const ST: Record<VramFitStatusV2, [string, string]> = {
  fits: ['充裕', 'Fits'], measured: ['实测', 'Measured'], tight: ['紧凑', 'Tight'],
  uncertain: ['待测', 'Uncertain'], insufficient: ['不足', 'OOM'], unsupported: ['不支持', 'N/A'],
};

export const VramLabTab: React.FC<VramLabTabProps> = ({ lang, cfg, patch, onEmitSpec }) => {
  const zh = lang === 'zh';
  const { modelId, quant, mode, rank, seqLen, batchSize } = cfg;
  const [gpuId, setGpuId] = useState<AcceleratorId>('L4');
  const [activeSeg, setActiveSeg] = useState<VramSegmentKey | null>(null);
  const [outliers, setOutliers] = useState(true);

  const preset = VRAM_MODEL_PRESETS.find((p) => p.id === modelId) ?? VRAM_MODEL_PRESETS[1]!;
  const res = useMemo(() => {
    const trainable_params = mode === 'lora'
      ? computeUniformLora({ ...preset, target_modules: cfg.mods.length ? cfg.mods : ATTENTION_MODULES, rank, alpha: cfg.alpha, rs_lora: cfg.rsLora }).trainable_params
      : null;
    return computeVramBreakdown({ ...preset, trainable_params, quant, mode, lora_rank: rank, seq_len: seqLen, batch_size: batchSize });
  }, [preset, cfg.mods, cfg.alpha, cfg.rsLora, quant, mode, rank, seqLen, batchSize]);
  const oSim = useMemo(() => simulateOutlierQuantization(outliers), [outliers]);
  const selGpu = res.gpu_assessments.find((g) => g.id === gpuId) ?? res.gpu_assessments[1]!;
  const hl = activeSeg === 'kv' || activeSeg === 'activations';
  const stTone = (s: VramFitStatusV2) => (s === 'fits' || s === 'measured' ? 'live' : s === 'tight' || s === 'uncertain' ? 'warn' : 'danger');
  const stTxt = (s: VramFitStatusV2, rc: string | null) => rc === 'bf16_unsupported_sm75' ? 'No BF16' : ST[s][zh ? 0 : 1];

  return (
    <div className="space-y-4" data-testid="vram-lab-tab">
      <div className="lab-panel p-4 space-y-4">
        <LabPanelHead
          title={tx(zh, 'GiB 量化 / KV / 显存', 'GiB Quant & VRAM')}
          sub="W=P·B/2³⁰ · KV=2·L·B·T·H_kv·D_h·b/2³⁰"
          monoSub
          right={<LabBadge mono>{QUANT_SPECS[quant].bytesPerParam} B/p ({res.quant_evidence_level})</LabBadge>}
        />

        <div className="flex flex-wrap gap-2">
          {VRAM_MODEL_PRESETS.map((p) => <LabBtn key={p.id} active={p.id === preset.id} onClick={() => patch({ modelId: p.id })}>{p.label} ({p.params_b.toFixed(1)}B)</LabBtn>)}
        </div>

        <div className="grid gap-4 md:grid-cols-2 border-t pt-3">
          <div className="space-y-2">
            <span className="text-xs font-medium text-lab-secondary">{tx(zh, '模式', 'Mode')}</span>
            <div className="flex flex-wrap gap-2">
              {MODES.map(([m, lz, le]) => (
                <LabBtn key={m} active={mode === m} onClick={() => patch(m === 'full' && !isValidQuantModeCombo(quant, 'full') ? { mode: m, quant: 'bf16' } : { mode: m })}>{tx(zh, lz, le)}</LabBtn>
              ))}
            </div>
            {mode === 'full' && <p className="text-xs text-lab-muted">AdamW 12 B/p; NF4/INT8/Q4_K_M N/A.</p>}
          </div>

          <div className="space-y-2">
            <span className="text-xs font-medium text-lab-secondary">{tx(zh, '精度', 'Precision')}</span>
            <div className="flex flex-wrap gap-2">
              {QUANTS.map((q) => {
                const ok = isValidQuantModeCombo(q, mode), sp = QUANT_SPECS[q];
                return <LabBtn key={q} active={quant === q} mono disabled={!ok} title={`${sp.bytesPerParam} B/p`} onClick={() => patch({ quant: q })}>{sp.label}</LabBtn>;
              })}
            </div>
          </div>
        </div>

        {!res.valid_combo && <div className="lab-alert lab-alert-danger" role="alert">{quant.toUpperCase()} + {mode.toUpperCase()} N/A</div>}
        {res.training_kv_disabled && <div className="lab-alert lab-alert-notice text-xs">use_cache=False → KV=0 GiB · Act: {res.activations_gib.toFixed(2)} GiB</div>}

        <div className="grid gap-4 sm:grid-cols-3 border-t pt-3">
          <LabSlider id="vram-seq-range" label="SeqLen (T)" readout={seqLen} min={512} max={32768} step={512} value={seqLen} onChange={(v) => patch({ seqLen: v })} highlight={hl} />
          <LabSlider id="vram-bs-range" label="Batch (B)" readout={batchSize} min={1} max={16} step={1} value={batchSize} onChange={(v) => patch({ batchSize: v })} highlight={hl} />
          <LabSlider id="vram-rank-range" label="LoRA (r)" readout={`r=${rank}`} min={1} max={128} step={1} disabled={mode !== 'lora'} value={rank} onChange={(v) => patch({ rank: v })} highlight={false} />
        </div>

        <div className="border-t pt-2">
          <VramCapacityBar
            lang={lang} result={res} selectedGpuGib={selGpu.usable_gib} selectedGpuLabel={selGpu.id}
            selectedGpuStatus={selGpu.status} selectedGpuHeadroomGib={selGpu.headroom_gib}
            activeSegment={activeSeg} onSelectSegment={setActiveSeg}
          />
        </div>

        <LabTable headers={['GPU', tx(zh, '可用', 'Usable'), 'FP16', tx(zh, '费率', 'Rate'), tx(zh, '余量', 'Headroom'), tx(zh, '状态', 'Status')]}>
          {res.gpu_assessments.map((g) => (
            <tr key={g.id} onClick={() => setGpuId(g.id)} className="border-b cursor-pointer" style={{ backgroundColor: g.id === gpuId ? 'var(--bg-elevated)' : undefined }}>
              <td className="py-2 pr-3 font-semibold lab-mono text-lab-primary">{g.id} <span className="font-normal text-lab-muted">({g.arch})</span></td>
              {[`${g.usable_gib.toFixed(1)}G`, g.display_tflops, `${g.rate_per_hour.toFixed(2)}/h`, `${g.headroom_gib >= 0 ? '+' : ''}${g.headroom_gib.toFixed(2)}G`].map((v, i) => (
                <td key={i} className="py-2 pr-3 lab-mono lab-tabular">{v}</td>
              ))}
              <td className="py-2"><LabBadge tone={stTone(g.status)}>{stTxt(g.status, g.reason_code)}</LabBadge></td>
            </tr>
          ))}
        </LabTable>
      </div>

      <div className="lab-panel p-4 space-y-3">
        <LabRow>
          <div>
            <h3 className="text-sm font-semibold text-lab-primary">{tx(zh, '离群值：INT8 vs NF4', 'Outliers: INT8 vs NF4')}</h3>
            <p className="text-xs mt-0.5 text-lab-muted lab-mono">INT8: {oSim.int8_normal_level_count} lvl · MSE {oSim.mse_reduction_ratio.toPrecision(3)}×</p>
          </div>
          <LabBtn active={outliers} onClick={() => setOutliers((v) => !v)}>{outliers ? tx(zh, '去 1%', 'Drop 1%') : tx(zh, '注 1%', 'Add 1%')}</LabBtn>
        </LabRow>
        <QuantOutlierCanvas lang={lang} sim={oSim} />
      </div>

      <LabHandoffBar
        zh={zh}
        disabled={!res.valid_combo}
        summary={`${res.total_gib.toFixed(2)} GiB · ${res.recommended_gpu ?? '—'} (0 CU)`}
        onEmit={(t) => {
          if (!res.valid_combo) return;
          const { id: model_id, params_b, num_layers, num_kv_heads, head_dim, kv_dim } = preset;
          onEmitSpec({
            model_id, task_type: mode === 'full' ? 'full_finetune' : mode === 'inference' ? 'inference' : 'lora_finetune',
            params_b, num_layers, num_kv_heads, head_dim, kv_dim, quant,
            ...(mode === 'lora' ? { lora_rank: rank } : {}),
            seq_len: seqLen, batch_size: batchSize, recommended_accelerator: res.recommended_gpu,
          }, t);
        }}
      />
    </div>
  );
};
