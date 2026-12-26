import { useEffect, useState } from 'react';
import type { VizPalette } from '../stores/contracts';

const KEYS = 'bgCanvas bgSurface bgElevated bgSubtle borderDefault borderControl textPrimary textSecondary textMuted accentPrimary sigSim sigLive sigActive sigNotice sigWarn sigDanger divNeg divZero divPos'.split(' ');
const FB_DK = '090A0B 111214 181A1E 202329 2E3138 818894 EDEDEF A7ACB6 8D94A1 52B3D0 B4ACFF 22C55E F97316 60A5FA F2BC64 F05D64 FB923C 181A1E 67B7FF'.split(' ');
const FB_LT = 'F5F5F3 FFFFFF ECECE8 E2E2DC D4D7DD 676D77 121316 42464F 575E69 0E6BA8 5548B8 137333 B53808 1D4ED8 925600 B42332 C2410C F5F5F3 174F92'.split(' ');
const VIZ = ['67D5FF FFC661 C4ACFF 63DBAF FFA1BE', '005B93 954600 6638AB 006852 982954'];

export function readVizPalette(): VizPalette {
  const el = typeof document !== 'undefined' ? document.documentElement : null;
  const lt = !(el && (el.dataset.theme === 'dark' || el.classList.contains('dark')));
  const cs = el && typeof window !== 'undefined' ? getComputedStyle(el) : null;
  const rd = (v: string, h: string) => cs?.getPropertyValue(v).trim() || '#' + h;
  const out: Record<string, unknown> = { theme: lt ? 'light' : 'dark', heat: [] };
  KEYS.forEach((k, i) => { out[k] = rd('--' + k.replace(/[A-Z]/g, (m) => '-' + m.toLowerCase()), (lt ? FB_LT : FB_DK)[i]!); });
  out.viz = VIZ[lt ? 1 : 0]!.split(' ').map((h, i) => rd(`--viz-${i + 1}`, h));
  return out as unknown as VizPalette;
}

export function useVizPalette(): VizPalette {
  const [pal, setPal] = useState<VizPalette>(readVizPalette);
  useEffect(() => {
    setPal(readVizPalette());
    if (typeof MutationObserver === 'undefined' || typeof document === 'undefined') return;
    const mo = new MutationObserver(() => setPal(readVizPalette()));
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['class', 'data-theme', 'style'] });
    return () => mo.disconnect();
  }, []);
  return pal;
}
