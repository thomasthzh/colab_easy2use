import React, { useMemo, useRef } from 'react';
import { renderDiffusionRgbaFrame, type DiffusionTrajectoryPoint, type GeometricTargetId } from '../sim/diffusionEngine';
import type { Lang } from '../types';
import { useHiDpiCanvas } from './useHiDpiCanvas';
import { useVizPalette } from './useVizPalette';

export interface DiffusionCanvasProps {
  lang: Lang; targetId: GeometricTargetId; stepIndex: number; totalSteps: number; eta: number; cfg: number;
  isDistilled: boolean; seed: number; peekX0: boolean; trajectory: DiffusionTrajectoryPoint[]; onScrubStep: (step: number) => void;
}

const PL = 44, PT = 16, PW = 380, PH = 138;

export const DiffusionCanvas: React.FC<DiffusionCanvasProps> = ({
  lang, targetId, stepIndex, totalSteps, eta, cfg, isDistilled, seed, peekX0, trajectory, onScrubStep,
}) => {
  const pal = useVizPalette();
  const zh = lang === 'zh';
  const imgRef = useRef<ImageData | null>(null);
  const offRef = useRef<HTMLCanvasElement | null>(null);

  const frameRef = useHiDpiCanvas({
    width: 224, height: 224,
    draw: ({ ctx, width, height }) => {
      if (!offRef.current) { offRef.current = document.createElement('canvas'); offRef.current.width = offRef.current.height = 128; }
      const oc = offRef.current.getContext('2d');
      if (oc) {
        imgRef.current ??= oc.createImageData(128, 128);
        renderDiffusionRgbaFrame({ targetId, stepIndex, totalSteps, eta, cfg, isDistilled, seed, peekX0, outRgba: imgRef.current.data });
        oc.putImageData(imgRef.current, 0, 0);
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(offRef.current, 0, 0, width, height);
      }
    },
    deps: [targetId, stepIndex, totalSteps, eta, cfg, isDistilled, seed, peekX0],
  });

  const idx = Math.min(trajectory.length - 1, Math.max(0, stepIndex));
  const curPt = trajectory[idx] ?? trajectory[0];
  const snr = useMemo(() => {
    const m = Math.max(1, trajectory.length - 1);
    const pts = trajectory.map((pt, i) => ({ x: PL + (i / m) * PW, y: PT + (1 - (pt.clamped_snr_db + 40) / 80) * PH }));
    return { str: pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' '), pts };
  }, [trajectory]);
  const act = snr.pts[idx];

  return (
    <div className="grid gap-4 md:grid-cols-[232px_1fr] items-start">
      <div className="space-y-2">
        <div className="flex items-center justify-between text-xs lab-mono w-[226px]">
          <span className={`lab-badge lab-mono ${peekX0 ? 'lab-badge-live' : 'lab-badge-sim'}`}>
            {peekX0 ? 'x₀ TARGET' : `${zh ? '步' : 'Step'} ${stepIndex}/${totalSteps}`}
          </span>
          <span className="text-lab-secondary">SNR: {curPt?.snr_display ?? '0 dB'}</span>
        </div>
        <div className="overflow-hidden rounded-[8px] w-[226px] h-[226px] lab-elevated">
          <canvas ref={frameRef} className="block w-[224px] h-[224px]" aria-label="128x128 diffusion" />
        </div>
        <div className="flex justify-between text-xs lab-mono text-lab-secondary">
          <span>ᾱ(t)={(curPt?.alpha_bar ?? 0).toFixed(4)}</span>
          <span>128×128</span>
        </div>
      </div>

      <div className="lab-elevated p-3 space-y-2">
        <div className="flex flex-wrap justify-between gap-2 text-xs">
          <span className="font-semibold text-lab-primary">VP Log-SNR <code className="lab-mono">10·log₁₀(ᾱ/(1−ᾱ))</code></span>
          <span className="lab-mono text-lab-muted">{trajectory.length} pts</span>
        </div>

        <svg
          viewBox="0 0 440 180"
          className="w-full cursor-crosshair"
          fontFamily="var(--font-mono)"
          fontSize={11}
          role="img"
          aria-label="VP Log-SNR dB plot"
          onClick={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            onScrubStep(Math.round(Math.max(0, Math.min(1, (((e.clientX - r.left) / r.width) * 440 - PL) / PW)) * totalSteps));
          }}
        >
          {[-40, -20, 0, 20, 40].map((db) => {
            const y = PT + (1 - (db + 40) / 80) * PH;
            return (
              <g key={db}>
                <line x1={PL} y1={y} x2={PL + PW} y2={y} stroke={db === 0 ? pal.borderControl : pal.borderDefault} strokeDasharray={db === 0 ? '4 3' : undefined} />
                <text x={PL - 6} y={y + 4} textAnchor="end" fill={pal.textMuted}>{db > 0 ? `+${db}` : db}</text>
              </g>
            );
          })}
          <polyline fill="none" stroke={pal.viz[0]} strokeWidth={2.2} points={snr.str} />
          {act && (
            <g>
              <line x1={act.x} y1={PT} x2={act.x} y2={PT + PH} stroke={pal.accentPrimary} strokeWidth={1.2} strokeDasharray="3 3" />
              <g className="lab-traj-node" style={{ transform: `translate(${act.x}px, ${act.y}px)` }}>
                <circle r={6.5} fill="none" stroke={pal.accentPrimary} strokeWidth={1.3} className="lab-node-ring-outer" />
                <circle r={6.5} fill="none" stroke={pal.accentPrimary} strokeWidth={1.3} className="lab-node-ring-inner" />
                <circle r={4.5} fill={pal.accentPrimary} stroke={pal.bgSurface} strokeWidth={1.5} />
              </g>
            </g>
          )}
          <text x={PL} y={172} fill={pal.textMuted}>Step 0 (-∞ dB)</text>
          <text x={PL + PW} y={172} textAnchor="end" fill={pal.textMuted}>Step {totalSteps} (+∞ dB)</text>
        </svg>
      </div>
    </div>
  );
};
