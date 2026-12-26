import { useEffect, useRef, type RefObject } from 'react';

export interface HiDpiDrawArgs {
  ctx: CanvasRenderingContext2D;
  width: number;
  height: number;
  dpr: number;
}

export interface UseHiDpiCanvasOptions {
  width?: number;
  height?: number;
  maxDpr?: number;
  draw: (args: HiDpiDrawArgs) => void;
  deps: readonly unknown[];
}

export function useHiDpiCanvas({ width: ow, height: oh, maxDpr = 2, draw, deps }: UseHiDpiCanvasOptions): RefObject<HTMLCanvasElement | null> {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const drawRef = useRef(draw);
  drawRef.current = draw;
  const sizeRef = useRef({ w: ow ?? 0, h: oh ?? 0 });
  const visRef = useRef(true);
  const rafRef = useRef<number | null>(null);
  const dirtyRef = useRef(true);

  const paint = () => {
    dirtyRef.current = true;
    if (rafRef.current !== null || !visRef.current || (typeof document !== 'undefined' && document.visibilityState === 'hidden')) return;
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = null;
      const cv = canvasRef.current;
      const ctx = dirtyRef.current && visRef.current && cv ? cv.getContext('2d') : null;
      if (!ctx || !cv) return;
      const w = Math.max(1, Math.round(ow ?? sizeRef.current.w ?? cv.clientWidth));
      const h = Math.max(1, Math.round(oh ?? sizeRef.current.h ?? cv.clientHeight));
      const dpr = Math.min(maxDpr, Math.max(1, devicePixelRatio || 1));
      const tw = Math.round(w * dpr), th = Math.round(h * dpr);
      if (cv.width !== tw || cv.height !== th) { cv.width = tw; cv.height = th; }
      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      drawRef.current({ ctx, width: w, height: h, dpr });
      ctx.restore();
      dirtyRef.current = false;
    });
  };

  useEffect(() => {
    const cv = canvasRef.current;
    if (!cv) return;
    const ro = typeof ResizeObserver !== 'undefined' && (ow === undefined || oh === undefined)
      ? new ResizeObserver(([e]) => { if (e) { sizeRef.current = { w: e.contentRect.width, h: e.contentRect.height }; paint(); } })
      : null;
    ro?.observe(cv);
    const io = typeof IntersectionObserver !== 'undefined'
      ? new IntersectionObserver(([e]) => { visRef.current = e?.isIntersecting ?? true; if (visRef.current && dirtyRef.current) paint(); }, { threshold: 0.01 })
      : null;
    io?.observe(cv);
    const onVis = () => { if (document.visibilityState === 'visible' && dirtyRef.current) paint(); };
    document.addEventListener('visibilitychange', onVis);
    return () => {
      ro?.disconnect();
      io?.disconnect();
      document.removeEventListener('visibilitychange', onVis);
      if (rafRef.current !== null) { cancelAnimationFrame(rafRef.current); rafRef.current = null; }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ow, oh, maxDpr]);

  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(paint, deps);
  return canvasRef;
}
