import React from 'react';
import type { OutlierQuantSimulation } from '../sim/vramEngine';
import type { Lang } from '../types';
import { useHiDpiCanvas } from './useHiDpiCanvas';
import { useVizPalette } from './useVizPalette';

export interface QuantOutlierCanvasProps {
  lang: Lang;
  sim: OutlierQuantSimulation;
}

export const QuantOutlierCanvas: React.FC<QuantOutlierCanvasProps> = ({ sim }) => {
  const pal = useVizPalette();

  const canvasRef = useHiDpiCanvas({
    height: 170,
    draw: ({ ctx, width, height }) => {
      ctx.fillStyle = pal.bgElevated;
      ctx.fillRect(0, 0, width, height);
      const pL = 42, pR = 14, pT = 24, pB = 26;
      const pW = Math.max(40, width - pL - pR);
      const pH = Math.max(40, height - pT - pB);
      const midY = pT + pH / 2;
      const xAt = (i: number) => pL + (i / 959) * pW;
      const yAt = (v: number) => midY - Math.max(-1.15, Math.min(1.15, v)) * (pH * 0.44);

      ctx.strokeStyle = pal.borderDefault;
      ctx.lineWidth = 1;
      ctx.font = '11px ui-monospace, monospace';
      ctx.textAlign = 'right';
      for (const yn of [-1, 0, 1]) {
        const y = midY - yn * (pH * 0.44);
        ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(pL + pW, y); ctx.stroke();
        ctx.fillStyle = pal.textMuted;
        ctx.fillText(yn > 0 ? '+1.0' : yn < 0 ? '-1.0' : '0.0', pL - 6, y + 4);
      }

      ctx.strokeStyle = pal.textMuted;
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(xAt(0), yAt(sim.weights[0] ?? -1));
      ctx.lineTo(xAt(959), yAt(sim.weights[959] ?? 1));
      ctx.stroke();
      ctx.setLineDash([]);

      const plot = (arr: number[], color: string) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (let i = 0; i < 960; i += 2) {
          const x = xAt(i), y = yAt(arr[i] ?? 0);
          if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
        }
        ctx.stroke();
      };
      plot(sim.deqInt8, pal.viz[1]);
      plot(sim.deqNf4, pal.viz[0]);

      ctx.textAlign = 'left';
      ctx.fillStyle = pal.viz[1];
      ctx.fillText(`INT8 (${sim.int8_normal_level_count} lvl · ${sim.int8_clean960_mse.toFixed(5)})`, pL, 14);
      ctx.fillStyle = pal.viz[0];
      ctx.fillText(`NF4 blk64 (${sim.nf4_block64_clean960_mse.toFixed(5)})`, Math.min(width - 190, pL + 220), 14);
      ctx.fillStyle = pal.textMuted;
      ctx.fillText(`960/1,024 · ${sim.injectOutliers ? '10×64.0' : 'clean'}`, pL, height - 8);
    },
    deps: [pal, sim],
  });

  return <canvas ref={canvasRef} className="block w-full h-[170px] lab-elevated" aria-label="INT8 vs NF4" />;
};
