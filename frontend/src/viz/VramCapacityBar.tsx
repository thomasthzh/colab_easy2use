import React from 'react';
import type { VramBreakdownResult } from '../sim/vramEngine';
import type { Lang } from '../types';
import { useVizPalette } from './useVizPalette';

export type VramSegmentKey = 'weights' | 'kv' | 'gradients' | 'optimizer' | 'activations';

export interface VramCapacityBarProps {
  lang: Lang; result: VramBreakdownResult; selectedGpuGib: number; selectedGpuLabel: string;
  selectedGpuStatus?: string; selectedGpuHeadroomGib?: number;
  activeSegment: VramSegmentKey | null; onSelectSegment: (seg: VramSegmentKey | null) => void;
}

const SEGS: readonly [VramSegmentKey, string, string, string][] = [
  ['weights', '①', '权重', 'Weights'],
  ['kv', '②', 'KV', 'KV Cache'],
  ['gradients', '③', '梯度', 'Grads'],
  ['optimizer', '④', '优化器', 'Optimizer'],
  ['activations', '⑤', '激活', 'Activations'],
];

export const VramCapacityBar: React.FC<VramCapacityBarProps> = ({
  lang, result, selectedGpuGib, selectedGpuLabel, selectedGpuStatus, selectedGpuHeadroomGib, activeSegment, onSelectSegment,
}) => {
  const pal = useVizPalette();
  const zh = lang === 'zh';
  const maxGib = Math.max(selectedGpuGib * 1.12, result.total_gib * 1.08, result.fp16_baseline_total_gib * 1.05, 16);
  const gibs = [result.weights_gib, result.kv_cache_gib, result.gradients_gib, result.optimizer_gib, result.activations_gib];
  const L = 108, W = 650;
  const gpuX = L + Math.min(1, Math.max(0, selectedGpuGib / maxGib)) * W;
  const headroom = selectedGpuHeadroomGib ?? (selectedGpuGib - result.total_gib);
  const gpuCol = selectedGpuStatus === 'unsupported' || selectedGpuStatus === 'insufficient' || headroom < 0
    ? pal.sigDanger : selectedGpuStatus === 'tight' || selectedGpuStatus === 'uncertain' ? pal.sigWarn : pal.sigLive;

  let cx = L;
  const items = SEGS.map(([key, idx, lZh, lEn], i) => {
    const gib = gibs[i]!, w = (Math.max(0, gib) / maxGib) * W, x = cx;
    cx += w;
    return { key, idx, label: zh ? lZh : lEn, gib, color: pal.viz[i]!, pat: i ? `url(#vp${i})` : pal.viz[0]!, x, w };
  });
  const fp16W = (Math.min(result.fp16_baseline_total_gib, maxGib) / maxGib) * W;
  const hrX = Math.min(cx, gpuX), hrW = Math.max(0, gpuX - hrX);

  return (
    <div className="space-y-3">
      <div className="overflow-x-auto">
        <svg viewBox="0 0 800 142" className="w-full min-w-[560px]" fontFamily="var(--font-mono)" fontSize={12} role="img" aria-label="VRAM bar">
          <defs>
            <pattern id="vh" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line y2="8" stroke={pal.sigLive} strokeWidth="2" opacity="0.35" />
            </pattern>
            {([1, 2, 3, 4] as const).map((id) => (
              <pattern key={id} id={`vp${id}`} width={id === 4 ? 5 : 6} height={id === 4 ? 5 : 6} patternUnits="userSpaceOnUse" patternTransform={id === 1 ? 'rotate(45)' : id === 3 ? 'rotate(-45)' : undefined}>
                <rect width={6} height={6} fill={pal.viz[id]} />
                {id === 2 ? <circle cx="3" cy="3" r="1" fill={pal.bgSurface} opacity="0.32" />
                  : id === 4 ? <line y1="2.5" x2="5" y2="2.5" stroke={pal.bgSurface} opacity="0.25" />
                  : <line y2={6} stroke={pal.bgSurface} strokeWidth="1.2" opacity="0.28" />}
              </pattern>
            ))}
          </defs>

          <text x={4} y={33} fill={pal.textMuted}>{zh ? 'FP16 基线' : 'FP16 Base'}</text>
          <rect x={L} y={18} width={W} height={22} rx={4} fill={pal.bgSubtle} stroke={pal.borderDefault} />
          <rect x={L} y={18} width={fp16W} height={22} rx={4} fill={pal.borderControl} opacity={0.45} />
          <text x={Math.min(L + W - 6, L + fp16W + 6)} y={33} textAnchor={fp16W > W - 80 ? 'end' : 'start'} fill={pal.textSecondary}>{result.fp16_baseline_total_gib.toFixed(2)} GiB</text>

          <text x={4} y={76} fill={pal.textPrimary} fontWeight={600}>{zh ? '当前' : 'Current'}</text>
          <rect x={L} y={56} width={W} height={30} rx={4} fill={pal.bgSubtle} stroke={pal.borderDefault} />
          {hrW > 1 && <rect x={hrX} y={57} width={hrW} height={28} fill="url(#vh)" />}

          {items.map((s) => s.w <= 0 ? null : (
            <g key={s.key} className="cursor-pointer" onClick={() => onSelectSegment(activeSegment === s.key ? null : s.key)}>
              <rect x={s.x} y={56} width={s.w} height={30} fill={s.pat} stroke={activeSegment === s.key ? pal.textPrimary : pal.bgSurface} strokeWidth={activeSegment === s.key ? 2 : 0.8} />
              {s.w > 22 && <text x={s.x + s.w / 2} y={75} textAnchor="middle" fill={pal.theme === 'dark' ? '#090A0B' : '#FFF'} fontWeight={700}>{s.idx}</text>}
            </g>
          ))}

          <line x1={gpuX} y1={10} x2={gpuX} y2={106} stroke={gpuCol} strokeWidth={2} strokeDasharray="4 3" />
          <text x={Math.min(792, Math.max(L + 40, gpuX))} y={12} textAnchor={gpuX > 700 ? 'end' : 'middle'} fill={gpuCol} fontWeight={600}>
            {selectedGpuLabel} ({selectedGpuGib.toFixed(1)} GiB)
          </text>

          <line x1={L} y1={108} x2={L + W} y2={108} stroke={pal.borderControl} />
          {[0, 0.25, 0.5, 0.75, 1].map((p, i) => (
            <g key={i} transform={`translate(${L + p * W},108)`}>
              <line y2={5} stroke={pal.borderControl} />
              <text y={20} textAnchor="middle" fill={pal.textMuted}>{(p * maxGib).toFixed(0)} GiB</text>
            </g>
          ))}
        </svg>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        {items.map((s) => {
          const sel = activeSegment === s.key;
          return (
            <button key={s.key} type="button" aria-pressed={sel} className={`lab-badge lab-tabular cursor-pointer text-lab-primary ${sel ? 'lab-subtle' : 'lab-elevated'}`} style={sel ? { borderColor: 'var(--accent-primary)' } : undefined} onClick={() => onSelectSegment(sel ? null : s.key)}>
              <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: s.color }} />
              <span>{s.idx} {s.label}</span>
              <span className="lab-mono text-lab-secondary">{s.gib.toFixed(2)} GiB</span>
            </button>
          );
        })}
        <span className={`lab-badge lab-mono ${headroom < 0 ? 'lab-badge-danger' : 'lab-badge-neutral'}`}>
          {headroom < 0 ? `${zh ? '超出' : 'Over'} ${Math.abs(headroom).toFixed(2)} GiB` : `${zh ? '余量' : 'Headroom'}: ${headroom.toFixed(2)} GiB`}
        </span>
      </div>
    </div>
  );
};
