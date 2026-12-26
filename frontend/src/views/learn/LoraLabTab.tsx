import React, { useMemo, useState } from 'react';
import {
  ALL_LORA_MODULES, ATTENTION_MODULES, computeUniformLora, DEFAULT_A_4X4, DEFAULT_B_4X4, DEFAULT_W0_4X4, LORA_MODEL_PRESETS,
} from '../../sim/loraEngine';
import type { ExperimentSpec, Lang, LoraTargetModule } from '../../types';
import { LoraMatrixCanvas } from '../../viz/LoraMatrixCanvas';
import { KpiTile, LabBtn, LabHandoffBar, LabPanelHead, LabRow, LabSlider, type LearnCfg } from './labUi';

export interface LoraLabTabProps {
  lang: Lang;
  cfg: LearnCfg;
  patch: (p: Partial<LearnCfg>) => void;
  onEmitSpec: (partial: Partial<ExperimentSpec>, target: 'queue' | 'tools') => void;
}

const clone = (m: number[][]) => m.map((r) => [...r]);
const R_CHIPS = [1, 8, 16, 32, 64, 128];
const A_CHIPS = [8, 16, 32, 64, 128];
const MIB = 1048576;
const BAR_ST = { backgroundColor: 'var(--bg-subtle)', border: '1px solid var(--border-default)' };

export const LoraLabTab: React.FC<LoraLabTabProps> = ({ lang, cfg, patch, onEmitSpec }) => {
  const zh = lang === 'zh';
  const { modelId, rank, alpha, rsLora, mods } = cfg;
  const preset = LORA_MODEL_PRESETS.find((p) => p.id === modelId) ?? LORA_MODEL_PRESETS[0]!;
  const { id, label, num_layers, hidden_size, kv_dim, intermediate_size, total_model_params, params_b } = preset;
  const [toyRank, setToyRank] = useState(2);
  const [matW0] = useState(() => clone(DEFAULT_W0_4X4));
  const [matB, setMatB] = useState(() => clone(DEFAULT_B_4X4));
  const [matA, setMatA] = useState(() => clone(DEFAULT_A_4X4));

  const res = useMemo(
    () => computeUniformLora({ num_layers, hidden_size, kv_dim, intermediate_size, total_model_params, target_modules: mods.length ? mods : ATTENTION_MODULES, rank, alpha, rs_lora: rsLora }),
    [num_layers, hidden_size, kv_dim, intermediate_size, total_model_params, mods, rank, alpha, rsLora]
  );

  const toggleMod = (m: LoraTargetModule) => {
    if (mods.includes(m)) { if (mods.length > 1) patch({ mods: mods.filter((x) => x !== m) }); }
    else patch({ mods: [...mods, m] });
  };

  const rTot = res.ratio_vs_total_pct ?? 0;
  const trueW = Math.max(0, Math.min(100, rTot));
  const edit = (set: React.Dispatch<React.SetStateAction<number[][]>>) => (r: number, c: number, v: number) =>
    set((prev) => prev.map((row, ri) => row.map((cell, ci) => (ri === r && ci === c ? v : cell))));

  return (
    <div className="space-y-4" data-testid="lora-lab-tab">
      <div className="lab-panel p-4 space-y-4">
        <LabPanelHead
          title={zh ? '异构 LoRA / rsLoRA 计算器' : 'LoRA / rsLoRA Calculator'}
          sub="P_lora = Σ_l Σ_m r_lm·(d_in + d_out) · ΔW = s(r)BA · W′ = W₀ + ΔW"
          monoSub
          right={<span className="lab-badge lab-badge-live">{zh ? '精确' : 'exact'}</span>}
        />

        <div className="grid gap-4 md:grid-cols-2">
          <div className="space-y-2">
            <span className="block text-xs font-medium text-lab-secondary">{zh ? '基座预设 (GQA/SwiGLU)' : 'Base Preset'}</span>
            <div className="flex flex-wrap gap-2">
              {LORA_MODEL_PRESETS.map((p) => <LabBtn key={p.id} active={p.id === preset.id} onClick={() => patch({ modelId: p.id })}>{p.label}</LabBtn>)}
            </div>
            <div className="text-xs lab-mono text-lab-muted">L={num_layers} · h={hidden_size} · d_kv={kv_dim} · d_ff={intermediate_size} · {(total_model_params / 1e9).toFixed(2)}B</div>
          </div>

          <div className="space-y-2">
            <span className="block text-xs font-medium text-lab-secondary">{zh ? '缩放公式' : 'Scaling'}</span>
            <div className="flex flex-wrap gap-2">
              <LabBtn active={!rsLora} onClick={() => patch({ rsLora: false })}>Standard (α/r)</LabBtn>
              <LabBtn active={rsLora} onClick={() => patch({ rsLora: true })}>rsLoRA (α/√r)</LabBtn>
            </div>
            <div className="text-xs lab-mono text-lab-muted">
              s({rank}) = <strong className="text-lab-primary">{res.scaling_factor.toFixed(4)}</strong>
              {rsLora && ` (Std ${res.standard_scaling_factor.toFixed(4)})`}
            </div>
          </div>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 border-t pt-3">
          <LabSlider id="lora-rank-range" label="Rank (r)" readout={`r=${rank}`} min={1} max={128} step={1} value={rank} onChange={(v) => patch({ rank: v })} chips={R_CHIPS} chipPrefix="r=" />
          <LabSlider id="lora-alpha-range" label="Alpha (α)" readout={`α=${alpha}`} min={1} max={256} step={1} value={alpha} onChange={(v) => patch({ alpha: v })} chips={A_CHIPS} chipPrefix="α=" />
        </div>

        <div className="space-y-2 border-t pt-3">
          <LabRow>
            <span className="text-xs font-medium text-lab-secondary">{zh ? '目标模块' : 'Target Modules'}</span>
            <div className="flex gap-2">
              <LabBtn onClick={() => patch({ mods: [...ATTENTION_MODULES] })}>Q/K/V/O (4)</LabBtn>
              <LabBtn onClick={() => patch({ mods: [...ALL_LORA_MODULES] })}>{zh ? '全 7' : 'All 7'}</LabBtn>
            </div>
          </LabRow>
          <div className="flex flex-wrap gap-2">
            {ALL_LORA_MODULES.map((m) => {
              const on = mods.includes(m);
              return <LabBtn key={m} active={on} mono aria-pressed={on} onClick={() => toggleMod(m)}>{m}</LabBtn>;
            })}
          </div>
        </div>

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4 border-t pt-3">
          {([
            [zh ? '可训练参数' : 'Trainable', res.trainable_params.toLocaleString('en-US'), `BF16 ${res.adapter_bf16_mib.toFixed(2)} MiB`],
            [zh ? '占全模型' : 'Vs Total', `${rTot.toFixed(4)}%`, `/ ${(total_model_params / 1e9).toFixed(3)}B`, 'text-accent-primary'],
            [zh ? '占目标层' : 'Vs Target', `${res.ratio_vs_target_pct.toFixed(4)}%`, `/ ${(res.target_base_params / 1e6).toFixed(1)}M`],
            [zh ? '梯度+AdamW' : 'Grad+AdamW', `${((res.adapter_grad_fp32_bytes + res.adapter_adamw_moments_bytes) / MIB).toFixed(1)} MiB`, `G ${(res.adapter_grad_fp32_bytes / MIB).toFixed(1)} + O ${(res.adapter_adamw_moments_bytes / MIB).toFixed(1)}`],
          ] as [string, string, string, string?][]).map(([l, v, s, c]) => <KpiTile key={l} label={l} value={v} sub={s} valCls={c} />)}
        </div>

        <div className="space-y-3 border-t pt-3">
          {([
            ['lora-true-scale-bar', zh ? '1:1 真实比例 (0–100%)' : '1:1 Scale (0–100%)', `${rTot.toFixed(4)}%`, trueW, 'var(--viz-1)', true],
            ['lora-zoom-bar', zh ? '0–10% 放大窗 (10×)' : '0–10% Zoom (10×)', '0 · 2.5 · 5 · 7.5 · 10%', Math.min(100, rTot * 10), 'var(--sig-sim)', false],
          ] as const).map(([tid, lbl, right, pct, col, isTrue]) => (
            <div key={tid} className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-lab-secondary">{lbl}</span>
                <span className={`lab-mono ${isTrue ? 'text-lab-primary' : 'text-lab-muted'}`}>{right}</span>
              </div>
              <div className="relative h-4 w-full overflow-hidden rounded-[4px]" style={BAR_ST} data-testid={tid}>
                <div style={{ width: `${pct}%`, height: '100%', backgroundColor: col }} />
              </div>
              {isTrue && pct < 0.6 && <div className="text-xs lab-mono text-lab-muted">{rTot.toFixed(4)}% · {zh ? '见下方 0–10% 放大窗' : 'see 0–10% zoom'}</div>}
            </div>
          ))}
        </div>
      </div>

      <div className="lab-panel p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-lab-primary">{zh ? '4×4 低秩矩阵实验室' : '4×4 Low-Rank Matrix Lab'}</h3>
          <div className="flex flex-wrap items-center gap-3">
            <label className="flex items-center gap-2 text-xs lab-mono text-lab-secondary">
              <span>4×4 r={toyRank}</span>
              <div className="w-24">
                <input type="range" className="lab-range" min={1} max={4} step={1} value={toyRank} onChange={(e) => setToyRank(Number(e.target.value))} aria-label="4x4 toy matrix rank" />
              </div>
            </label>
            <LabBtn onClick={() => { setMatB(clone(DEFAULT_B_4X4)); setMatA(clone(DEFAULT_A_4X4)); setToyRank(2); }}>
              {zh ? '重置' : 'Reset'}
            </LabBtn>
          </div>
        </div>

        <LoraMatrixCanvas
          lang={lang} W0={matW0} B={matB} A={matA} rank={toyRank} alpha={Math.min(16, Math.max(1, alpha / 8))} rsLora={rsLora}
          realModelLabel={label} realHiddenSize={hidden_size} realNumLayers={num_layers}
          onEditB={edit(setMatB)} onEditA={edit(setMatA)}
        />
      </div>

      <LabHandoffBar
        zh={zh}
        mono={false}
        summary={zh ? '编译 LoRA 超参 (0 CU)' : 'Compile LoRA spec (0 CU)'}
        onEmit={(t) => onEmitSpec({
          model_id: id, task_type: 'lora_finetune', params_b, num_layers, hidden_size, kv_dim, intermediate_size,
          lora_rank: rank, lora_alpha: alpha, rs_lora: rsLora, target_modules: [...mods],
          quant: cfg.quant === 'q4_k_m' ? 'nf4' : cfg.quant,
        }, t)}
      />
    </div>
  );
};
