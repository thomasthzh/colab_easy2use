import type { ExternalStore, Unsubscribe, VisualViewportMetrics } from './contracts';

function measureViewport(): VisualViewportMetrics {
  if (typeof window === 'undefined') {
    return {
      width: 1440,
      height: 900,
      offsetTop: 0,
      keyboardInset: 0,
      isShortViewport: false,
      isMobile: false,
    };
  }
  const vv = window.visualViewport;
  const width = Math.round(vv?.width ?? window.innerWidth);
  const height = Math.round(vv?.height ?? window.innerHeight);
  const offsetTop = Math.round(vv?.offsetTop ?? 0);
  const keyboardInset = Math.max(0, Math.round(window.innerHeight - height - offsetTop));
  const isMobile =
    typeof window.matchMedia === 'function'
      ? window.matchMedia('(max-width: 767px)').matches
      : width < 768;
  if (typeof document !== 'undefined') {
    document.documentElement.style.setProperty('--vv-top', `${offsetTop}px`);
    document.documentElement.style.setProperty('--vv-h', `${height}px`);
  }
  return {
    width,
    height,
    offsetTop,
    keyboardInset,
    isShortViewport: height < 500,
    isMobile,
  };
}

function createViewportStore(): ExternalStore<VisualViewportMetrics> {
  let state = measureViewport();
  const listeners = new Set<() => void>();
  let attached = false;

  const handleResize = () => {
    const next = measureViewport();
    if (
      next.width === state.width &&
      next.height === state.height &&
      next.offsetTop === state.offsetTop &&
      next.keyboardInset === state.keyboardInset
    ) {
      return;
    }
    state = next;
    for (const fn of listeners) fn();
  };

  const ensureAttached = () => {
    if (attached || typeof window === 'undefined') return;
    attached = true;
    window.addEventListener('resize', handleResize, { passive: true });
    window.visualViewport?.addEventListener('resize', handleResize, { passive: true });
    window.visualViewport?.addEventListener('scroll', handleResize, { passive: true });
  };

  return {
    getSnapshot: () => state,
    subscribe(listener: () => void): Unsubscribe {
      ensureAttached();
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };
}

export const viewportStore = createViewportStore();

/* Reference-counted scroll lock (body fixed + savedY zero-bleed on iOS/mobile) */
let scrollLockCount = 0;
let savedScrollY = 0;

export function acquireScrollLock(): () => void {
  if (typeof document === 'undefined' || typeof window === 'undefined') {
    return () => {};
  }
  if (scrollLockCount === 0) {
    savedScrollY = window.scrollY;
    document.body.style.position = 'fixed';
    document.body.style.top = `-${savedScrollY}px`;
    document.body.style.left = '0';
    document.body.style.right = '0';
    document.body.style.width = '100%';
  }
  scrollLockCount += 1;

  let released = false;
  return () => {
    if (released) return;
    released = true;
    scrollLockCount = Math.max(0, scrollLockCount - 1);
    if (scrollLockCount === 0) {
      document.body.style.position = '';
      document.body.style.top = '';
      document.body.style.left = '';
      document.body.style.right = '';
      document.body.style.width = '';
      window.scrollTo(0, savedScrollY);
    }
  };
}
