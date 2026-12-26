import React, { useMemo, useState } from 'react';
import { computeMatrixLora4x4, traceMatrixCellMac } from '../sim/loraEngine';
import type { Lang } from '../types';
import { useVizPalette } from './useVizPalette';

export interface LoraMatrixCanvasProps {
  lang: Lang; W0: number[][]; B: number[][]; A: number[][]; rank: number; alpha: number; rsLora: boolean;
  realModelLabel: string; realHiddenSize: number; realNumLayers: number;
  onEditB: (row: number, col: number, value: number) => void;
  onEditA: (row: number, col: number, value: number) => void;
}

const STEPS = [-1, -0.5, -0.25, 0, 0.25, 0.5, 1];
const C = 44, G = 3, SPAN = 185;

function mixHex(a: string, b: string, t: number): string {
  const u = Math.max(0, Math.min(1, t)), n1 = parseInt(a.slice(1), 16) || 0x808080, n2 = parseInt(b.slice(1), 16) || 0x808080;
  return `rgb(${[16, 8, 0].map((s) => Math.round(((n1 >> s) & 255) * (1 - u) + ((n2 >> s) & 255) * u)).join(',')})`;
}

export const LoraMatrixCanvas: React.FC<LoraMatrixCanvasProps> = ({
  lang, W0, B, A, rank, alpha, rsLora, realModelLabel, realHiddenSize, realNumLayers, onEditB, onEditA,
}) => {
  const pal = useVizPalette();
  const zh = lang === 'zh';
  const [locked, setLocked] = useState({ row: 0, col: 0 });
  const [showOuter, setShowOuter] = useState(false);

  const mat = useMemo(() => computeMatrixLora4x4({ W0, B, A, rank, alpha, rs_lora: rsLora }), [W0, B, A, rank, alpha, rsLora]);
  const tr = useMemo(() => traceMatrixCellMac(W0, B, A, rank, alpha, rsLora, locked.row, locked.col), [W0, B, A, rank, alpha, rsLora, locked]);

  const norm = (v: number) => Math.min(1, Math.abs(v) / Math.max(0.5, mat.max_abs_val));
  const fill = (v: number) => {
    const n = norm(v);
    return n < 0.02 ? pal.divZero : mixHex(pal.divZero, v > 0 ? pal.divPos : pal.divNeg, 0.2 + 0.72 * n);
  };
  const fg = (v: number) => {
    const n = norm(v);
    return pal.theme === 'light' && n > 0.55 ? '#FFF' : pal.theme === 'dark' && n > 0.72 ? '#090A0B' : pal.textPrimary;
  };
  const nextVal = (cur: number) => STEPS[(STEPS.findIndex((s) => Math.abs(s - cur) < 0.05) + 1) % 7] ?? 0.5;

  const grid = (
    title: string, m: number[][], rows: number, cols: number, ox: number, oy: number,
    onCell: (r: number, c: number, v: number) => void,
    h?: { r?: number; c?: number; cell?: { row: number; col: number } }
  ) => (
    <g transform={`translate(${ox},${oy})`}>
      <text y={-10} fill={pal.textSecondary} fontSize={12} fontWeight={600}>{title}</text>
      {Array.from({ length: rows }, (_, i) =>
        Array.from({ length: cols }, (__, j) => {
          const v = m[i]?.[j] ?? 0;
          const lk = h?.cell?.row === i && h?.cell?.col === j;
          const fc = h?.r === i || h?.c === j;
          const act = () => onCell(i, j, v);
          return (
            <g
              key={`${i}-${j}`}
              transform={`translate(${j * (C + G)},${i * (C + G)})`}
              className="cursor-pointer"
              role="button"
              tabIndex={0}
              aria-label={`${title}[${i},${j}]=${v.toFixed(2)}`}
              onClick={act}
              onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); act(); } }}
            >
              <rect width={C} height={C} rx={4} fill={fill(v)} stroke={lk ? pal.accentPrimary : fc ? pal.textPrimary : pal.borderDefault} strokeWidth={lk ? 2.5 : fc ? 1.5 : 1} />
              <text x={22} y={26} textAnchor="middle" fill={fg(v)} fontSize={12} fontWeight={lk ? 700 : 500}>{v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2)}</text>
            </g>
          );
        })
      )}
    </g>
  );

  const bW = mat.rank * C + Math.max(0, mat.rank - 1) * G;
  const pick = (row: number, col: number) => setLocked({ row, col });
  const op = (x: number, y: number, s: string) => <text x={x} y={y} textAnchor="middle" fill={pal.textSecondary} fontSize={20} fontWeight={700}>{s}</text>;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-lab-secondary">
        <span className="lab-mono">4×4 ({realModelLabel}: L={realNumLayers}, d={realHiddenSize})</span>
        <div className="flex items-center gap-3">
          {([[pal.divPos, '+'], [pal.divZero, '0'], [pal.divNeg, '−']] as const).map(([bg, l]) => (
            <span key={l} className="inline-flex items-center gap-1">
              <span className="inline-block h-3 w-3 rounded-sm" style={{ backgroundColor: bg, border: l === '0' ? '1px solid var(--border-control)' : undefined }} />{l}
            </span>
          ))}
          <button type="button" className="lab-btn lab-btn-sm lab-btn-secondary" onClick={() => setShowOuter((v) => !v)}>
            {showOuter ? (zh ? '隐藏外积' : 'Hide Outer') : zh ? `外积 (r=${mat.rank})` : `Outer (r=${mat.rank})`}
          </button>
        </div>
      </div>

      <div className="overflow-x-auto pb-1">
        <svg viewBox="0 0 880 236" className="w-full min-w-[660px]" fontFamily="var(--font-mono)" role="img" aria-label="4x4 LoRA">
          {grid('W₀ (4×4)', W0, 4, 4, 12, 28, pick, { cell: locked })}
          {op(216, 128, '+')}
          {grid(`ΔW = ${mat.scaling_factor.toFixed(2)}·B·A`, mat.delta_W, 4, 4, 235, 28, pick, { cell: locked })}
          {op(439, 128, '=')}
          {grid("W' = W₀+ΔW", mat.W_prime, 4, 4, 458, 28, pick, { cell: locked })}
        </svg>
      </div>

      <div className="grid gap-4 lg:grid-cols-[auto_1fr]">
        <div className="overflow-x-auto">
          <svg viewBox={`0 0 ${Math.max(460, bW + SPAN + 80)} 228`} className="h-[220px] w-auto" fontFamily="var(--font-mono)" role="img" aria-label="B and A">
            {grid(`B (4×${mat.rank})`, B, 4, mat.rank, 12, 24, (r, c, v) => onEditB(r, c, nextVal(v)), { r: locked.row })}
            {op(34 + bW, 116, '×')}
            {grid(`A (${mat.rank}×4)`, A, mat.rank, 4, 56 + bW, 24, (r, c, v) => onEditA(r, c, nextVal(v)), { c: locked.col })}
          </svg>
          <p className="mt-1 text-xs text-lab-muted">{zh ? '点 B/A 改值 · 点 W 锁定' : 'Click B/A edit · W lock'}</p>
        </div>

        <div className="lab-elevated p-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold text-lab-primary">MAC [{tr.row},{tr.col}]</span>
            <span className="lab-badge lab-badge-sim lab-mono">s(r) = {rsLora ? 'α/√r' : 'α/r'} = {tr.scalingFactor.toFixed(3)}</span>
          </div>
          <div className="lab-mono text-xs leading-relaxed text-lab-secondary">
            <div>ΔW = {tr.scalingFactor.toFixed(2)} × ({tr.terms.map((t) => `${t.bVal.toFixed(2)}×${t.aVal.toFixed(2)}`).join(' + ')}) = <strong className="text-lab-primary">{tr.deltaVal.toFixed(3)}</strong></div>
            <div className="mt-1">W′ = W₀({tr.w0Val.toFixed(2)}) + ΔW({tr.deltaVal.toFixed(3)}) = <strong className="text-accent-primary">{tr.wPrimeVal.toFixed(3)}</strong></div>
          </div>

          {showOuter && (
            <div className="border-t pt-2">
              <div className="mb-2 text-xs font-medium text-lab-secondary">ΔW = Σ s(r)·B[:,k]⊗A[k,:] (r={mat.rank})</div>
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                {mat.outer_products.map((layer, k) => (
                  <div key={k} className="lab-subtle p-2">
                    <div className="mb-1 text-xs lab-mono text-lab-muted">k={k + 1} · {(layer[tr.row]?.[tr.col] ?? 0).toFixed(2)}</div>
                    <div className="grid grid-cols-4 gap-0.5">
                      {layer.flatMap((rv, ri) => rv.map((v, ci) => (
                        <div key={`${ri}-${ci}`} className="h-4 rounded-[2px]" style={{ backgroundColor: fill(v), outline: ri === tr.row && ci === tr.col ? `1.5px solid ${pal.accentPrimary}` : undefined }} title={`k=${k + 1} [${ri},${ci}]=${v.toFixed(3)}`} />
                      )))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
