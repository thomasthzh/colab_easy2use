import React, { useEffect, useMemo, useState } from 'react';
import { Pause, Play } from 'lucide-react';
import {
  computeDiffusionSpec, DIFFUSION_CFG_MAX, DIFFUSION_CFG_MIN, DIFFUSION_STEPS_MAX, DIFFUSION_STEPS_MIN,
  type DiffusionFamily, type GeometricTargetId,
} from '../../sim/diffusionEngine';
import type { ExperimentSpec, Lang } from '../../types';
import { DiffusionCanvas } from '../../viz/DiffusionCanvas';
import { LabBtn, LabHandoffBar, LabRow, LabSlider, LabTable } from './labUi';

export interface DiffusionLabTabProps {
  lang: Lang;
  onEmitSpec: (partial: Partial<ExperimentSpec>, target: 'queue' | 'tools') => void;
}

const RES = [512, 768, 1024] as const;
const FRAMES = [17, 49, 97] as const;
const TARGETS: readonly [GeometricTargetId, string, string][] = [['rings', '同心环', 'Rings'], ['grid', '测试栅格', 'Grid'], ['prism', '棱镜靶标', 'Prism']];
const FAMS: readonly [DiffusionFamily, string, string][] = [
  ['sdxl', 'SDXL (4ch)', 'stabilityai/sdxl-base-1.0'],
  ['flux', 'FLUX (16ch)', 'black-forest-labs/FLUX.1-dev'],
  ['wan21', 'Video (16ch)', 'Wan-AI/Wan2.1-T2V-14B'],
];

export const DiffusionLabTab: React.FC<DiffusionLabTabProps> = ({ lang, onEmitSpec }) => {
  const zh = lang === 'zh';
  const [family, setFamily] = useState<DiffusionFamily>('sdxl');
  const [resIdx, setResIdx] = useState(2);
  const [frames, setFrames] = useState(97);
  const [steps, setSteps] = useState(24);
  const [dist, setDist] = useState(false);
  const [cfg, setCfg] = useState(7);
  const [eta, setEta] = useState(0);
  const [targetId, setTargetId] = useState<GeometricTargetId>('rings');
  const [seed, setSeed] = useState(42);
  const [stepIndex, setStepIndex] = useState(12);
  const [playing, setPlaying] = useState(false);
  const [peekX0, setPeekX0] = useState(false);

  const isVid = family === 'wan21' || family === 'video';
  const sq = RES[resIdx] ?? 1024;
  const width = isVid ? 1024 : sq;
  const height = isVid ? 576 : sq;

  const spec = useMemo(
    () => computeDiffusionSpec({ family, width, height, frames: isVid ? frames : 1, steps, cfg, eta, is_distilled_preset: dist }),
    [family, isVid, width, height, frames, steps, cfg, eta, dist]
  );

  useEffect(() => { setStepIndex((c) => Math.min(c, spec.steps)); }, [spec.steps]);
  useEffect(() => {
    if (!playing) return;
    const onVis = () => { if (document.visibilityState === 'hidden') setPlaying(false); };
    document.addEventListener('visibilitychange', onVis);
    const id = window.setInterval(() => {
      setStepIndex((c) => {
        if (c >= spec.steps) { setPlaying(false); return spec.steps; }
        return c + 1;
      });
    }, spec.steps <= 8 ? 320 : spec.steps <= 24 ? 140 : 85);
    return () => { window.clearInterval(id); document.removeEventListener('visibilitychange', onVis); };
  }, [playing, spec.steps]);

  const stopPeek = () => setPeekX0(false);
  const modelId = FAMS.find(([id]) => id === family)![2];

  return (
    <div className="space-y-4" data-testid="diffusion-lab-tab">
      <div className="lab-panel p-4 space-y-4">
        <LabRow>
          <div className="flex flex-wrap gap-2">
            {TARGETS.map(([id, lz, le]) => <LabBtn key={id} active={targetId === id} onClick={() => setTargetId(id)}>{zh ? lz : le}</LabBtn>)}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <LabBtn v="p" onClick={() => setPlaying((p) => !p)}>
              {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {playing ? (zh ? '暂停' : 'Pause') : zh ? '播放' : 'Play'}
            </LabBtn>
            <LabBtn onClick={() => { setPlaying(false); setStepIndex((c) => (c >= spec.steps ? 0 : c + 1)); }}>{zh ? '单步' : 'Step'}</LabBtn>
            <LabBtn onPointerDown={() => setPeekX0(true)} onPointerUp={stopPeek} onPointerLeave={stopPeek} onPointerCancel={stopPeek} onBlur={stopPeek} onKeyDown={(e) => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); setPeekX0(true); } }} onKeyUp={stopPeek}>
              {zh ? '看 x₀' : 'Peek x₀'}
            </LabBtn>
          </div>
        </LabRow>

        <DiffusionCanvas
          lang={lang} targetId={targetId} stepIndex={stepIndex} totalSteps={spec.steps} eta={spec.eta} cfg={spec.cfg}
          isDistilled={dist} seed={seed} peekX0={peekX0} trajectory={spec.trajectory} onScrubStep={(s) => { setPlaying(false); setStepIndex(s); }}
        />

        <LabSlider
          id="diff-scrub-range" label={zh ? `时间步 (${stepIndex}/${spec.steps})` : `Scrub (${stepIndex}/${spec.steps})`} min={0} max={spec.steps} step={1} value={stepIndex}
          onChange={(v) => { setPlaying(false); setStepIndex(v); }}
          extraRight={<button type="button" className="lab-badge lab-badge-neutral cursor-pointer" onClick={() => setSeed((s) => (s + 17) % 997)}>{zh ? `种子 #${seed}` : `Seed #${seed}`}</button>}
        />
      </div>

      <div className="lab-panel p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-2">{FAMS.map(([id, lbl]) => <LabBtn key={id} active={family === id} onClick={() => setFamily(id)}>{lbl}</LabBtn>)}</div>
          <LabBtn active={dist} onClick={() => setDist((d) => !d)}>{zh ? '蒸馏 NFE=1' : 'Distilled NFE=1'}</LabBtn>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            {isVid
              ? FRAMES.map((fr) => <LabBtn key={fr} active={frames === fr} mono onClick={() => setFrames(fr)}>{fr}f</LabBtn>)
              : RES.map((s, i) => <LabBtn key={s} active={resIdx === i} mono onClick={() => setResIdx(i)}>{s}×{s}</LabBtn>)}
          </div>
          <div className="lab-mono flex flex-wrap gap-3 text-lab-muted">
            <span>{spec.latent_shape_text}</span>
            <span>NFE {spec.total_nfe}</span>
            <span>{spec.required_vram_gib.toFixed(1)} GiB</span>
          </div>
        </div>

        <div className="grid gap-4 sm:grid-cols-3 border-t pt-3">
          <LabSlider id="diff-steps-range" label="Steps (4..60)" readout={dist ? '1 (NFE=1)' : steps} min={DIFFUSION_STEPS_MIN} max={DIFFUSION_STEPS_MAX} step={1} disabled={dist} value={steps} onChange={setSteps} />
          <LabSlider id="diff-cfg-range" label="CFG (1..16)" readout={`${spec.cfg.toFixed(1)} (${spec.nfe_per_step}×)`} min={DIFFUSION_CFG_MIN} max={DIFFUSION_CFG_MAX} step={0.5} disabled={dist} value={cfg} onChange={setCfg} />
          <LabSlider id="diff-eta-range" label="DDIM η" readout={eta.toFixed(2)} min={0} max={1} step={0.05} disabled={dist} value={eta} onChange={setEta} />
        </div>

        <LabTable headers={['GPU', zh ? '门禁' : 'Gate', zh ? '耗时' : 'Time', zh ? '单次' : 'Cost/1', zh ? '100次' : 'Cost/100']}>
          {spec.gpu_quotes.map((q) => (
            <tr key={q.id} className="border-b">
              <td className="py-2 pr-3 font-semibold lab-mono text-lab-primary">{q.id} <span className="font-normal text-lab-muted">({q.usable_gib} GiB)</span></td>
              <td className="py-2 pr-3">
                <span className={`lab-badge lab-badge-${q.quote_allowed ? (q.status === 'fits' ? 'live' : 'warn') : 'danger'}`}>
                  {q.quote_allowed ? (q.status === 'fits' ? (zh ? '通过' : 'Pass') : zh ? '紧凑' : 'Tight') : q.reason_code === 'bf16_unsupported_sm75' ? 'No BF16' : `${spec.required_vram_gib} GiB`}
                </span>
              </td>
              {[q.est_seconds !== null ? `${q.est_seconds.toFixed(2)}s` : '—', q.formatted_per_item, q.formatted_per_100].map((v, i) => (
                <td key={i} className="py-2 pr-3 lab-mono lab-tabular">{v}</td>
              ))}
            </tr>
          ))}
        </LabTable>
      </div>

      <LabHandoffBar
        zh={zh}
        summary={`${family.toUpperCase()} · ${width}×${height}${isVid ? `×${frames}f` : ''} · ${spec.steps}st · CFG ${spec.cfg.toFixed(1)}`}
        toolsLabel="ComfyUI"
        onEmit={(t) => onEmitSpec({ model_id: modelId, task_type: 'comfy_batch', diffusion_model_family: family, diffusion_steps: spec.steps, diffusion_cfg: spec.cfg, diffusion_eta: spec.eta, diffusion_seed: seed, diffusion_width: width, diffusion_height: height, diffusion_frames: isVid ? frames : 1, nfe_one_distilled: dist, recommended_accelerator: spec.recommended_gpu }, t)}
      />
    </div>
  );
};
