import React from 'react';
import type { HistogramResult } from '../sim/datasetQuality';
import type { Lang } from '../types';
import { useVizPalette } from './useVizPalette';

export interface DatasetHistogramSvgProps {
  lang: Lang; histogram: HistogramResult; errorLineIds: number[]; seqLenLimit: number;
  selectedBucketKey: string | null; onSelectBucket: (key: string | null, lineIds: number[] | null) => void;
}

const W = 680, H = 166, PL = 36, PR = 14, PT = 18, PH = 118;

export const DatasetHistogramSvg: React.FC<DatasetHistogramSvgProps> = ({
  lang, histogram, errorLineIds, seqLenLimit, selectedBucketKey, onSelectBucket,
}) => {
  const pal = useVizPalette();
  const zh = lang === 'zh';
  const bins = histogram.bins;
  const maxC = Math.max(1, errorLineIds.length, ...bins.map((b) => b.count));
  const hasErr = errorLineIds.length > 0;
  const errW = hasErr ? 58 : 0, errG = hasErr ? 14 : 0;
  const mainW = W - PL - PR - errW - errG;
  const barW = bins.length ? Math.max(8, (mainW - 4 * Math.max(0, bins.length - 1)) / bins.length) : mainW;
  const errX = PL + mainW + errG, errH = (errorLineIds.length / maxC) * PH, errY = PT + PH - errH;
  const errSel = selectedBucketKey === 'error-bucket';

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-semibold text-lab-primary">{zh ? 'Token 分布 (FD)' : 'Token Histogram (FD)'}</span>
        <div className="flex items-center gap-2 lab-mono text-lab-muted">
          <span>n={histogram.n}</span>
          <span>IQR={histogram.iqr.toFixed(1)}</span>
          {histogram.fallback_used && <span className="lab-badge lab-badge-warn">Sturges</span>}
          {selectedBucketKey && <button type="button" className="lab-btn lab-btn-sm lab-btn-ghost" onClick={() => onSelectBucket(null, null)}>{zh ? '清除' : 'Clear'}</button>}
        </div>
      </div>

      <div className="overflow-x-auto">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full min-w-[460px]" fontFamily="var(--font-mono)" fontSize={11} role="img" aria-label="Token histogram">
          <line x1={PL} y1={PT + PH} x2={W - PR} y2={PT + PH} stroke={pal.borderControl} />
          <text x={PL - 6} y={PT + 8} textAnchor="end" fill={pal.textMuted}>{maxC}</text>
          <text x={PL - 6} y={PT + PH} textAnchor="end" fill={pal.textMuted}>0</text>

          {bins.map((b, i) => {
            const x = PL + i * (barW + 4), h = (b.count / maxC) * PH, y = PT + PH - h;
            const k = `bin-${i}`, sel = selectedBucketKey === k;
            const show = bins.length <= 8 || i === 0 || i === bins.length - 1 || i % Math.ceil(bins.length / 6) === 0;
            return (
              <g key={k} className="cursor-pointer" onClick={() => onSelectBucket(sel ? null : k, sel ? null : b.source_line_ids)}>
                <rect x={x} y={y} width={barW} height={h} rx={3} fill={b.max > seqLenLimit ? pal.sigWarn : pal.viz[0]} opacity={selectedBucketKey && !sel ? 0.35 : 0.92} stroke={sel ? pal.textPrimary : 'none'} strokeWidth={sel ? 2 : 0} />
                {b.count > 0 && <text x={x + barW / 2} y={Math.max(12, y - 4)} textAnchor="middle" fill={pal.textSecondary}>{b.count}</text>}
                {show && <text x={x + barW / 2} y={PT + PH + 16} textAnchor="middle" fill={pal.textMuted}>{bins.length <= 6 ? `${Math.round(b.min)}–${Math.round(b.max)}` : Math.round(b.min)}</text>}
              </g>
            );
          })}

          {hasErr && (
            <g className="cursor-pointer" onClick={() => onSelectBucket(errSel ? null : 'error-bucket', errSel ? null : errorLineIds)}>
              <line x1={PL + mainW + 7} y1={PT} x2={PL + mainW + 7} y2={PT + PH + 6} stroke={pal.borderDefault} strokeDasharray="3 3" />
              <rect x={errX} y={errY} width={errW} height={errH} rx={3} fill={pal.sigDanger} opacity={selectedBucketKey && !errSel ? 0.35 : 0.9} stroke={errSel ? pal.textPrimary : 'none'} strokeWidth={errSel ? 2 : 0} />
              <text x={errX + 29} y={Math.max(12, errY - 4)} textAnchor="middle" fill={pal.sigDanger} fontWeight={700}>{errorLineIds.length}</text>
              <text x={errX + 29} y={PT + PH + 16} textAnchor="middle" fill={pal.sigDanger}>ERR</text>
            </g>
          )}
        </svg>
      </div>
    </div>
  );
};
