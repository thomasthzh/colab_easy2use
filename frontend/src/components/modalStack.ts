import { toastStore } from '../stores/toastStore';
import { acquireScrollLock } from '../stores/viewportStore';

/**
 * Centralized modal & overlay stack manager (Blueprint Section 3.4):
 * - Coordinates single topmost Escape & Tab focus containment across stacked overlays.
 * - Uses getClientRects() for reliable focusable visibility checks (supports fixed overlays).
 * - Applies #app-shell[inert] and pauses non-blocking ToastStack while modals are open.
 * - Uses reference-counted scroll lock (body fixed + savedY) so out-of-order unmounts never stick.
 */
const activeModalStack: string[] = [];
let releaseScrollLock: (() => void) | null = null;

export const FOCUSABLE_SELECTOR = [
  'a[href]',
  'button:not([disabled])',
  'input:not([disabled])',
  'select:not([disabled])',
  'textarea:not([disabled])',
  '[tabindex]:not([tabindex="-1"])',
].join(',');

function setAppShellInert(inert: boolean): void {
  if (typeof document === 'undefined') return;
  const shell = document.getElementById('app-shell');
  if (!shell) return;
  if (inert) {
    shell.setAttribute('inert', '');
  } else {
    shell.removeAttribute('inert');
  }
}

export function pushModalLayer(id: string): void {
  const wasEmpty = activeModalStack.length === 0;
  const idx = activeModalStack.indexOf(id);
  if (idx !== -1) {
    activeModalStack.splice(idx, 1);
  }
  activeModalStack.push(id);

  if (wasEmpty) {
    releaseScrollLock = acquireScrollLock();
    setAppShellInert(true);
    toastStore.setModalPaused(true);
  }
}

export function removeModalLayer(id: string): void {
  const idx = activeModalStack.indexOf(id);
  if (idx !== -1) {
    activeModalStack.splice(idx, 1);
  }
  if (activeModalStack.length === 0) {
    releaseScrollLock?.();
    releaseScrollLock = null;
    setAppShellInert(false);
    toastStore.setModalPaused(false);
  }
}

export function isTopmostModalLayer(id: string): boolean {
  return activeModalStack.length > 0 && activeModalStack[activeModalStack.length - 1] === id;
}

export function hasAnyOpenModalLayer(): boolean {
  return activeModalStack.length > 0;
}

export function isFocusableVisible(el: HTMLElement): boolean {
  if (el.getClientRects().length === 0) return false;
  const style = window.getComputedStyle(el);
  return style.visibility !== 'hidden' && style.display !== 'none';
}

export function trapTabWithin(container: HTMLElement | null, e: KeyboardEvent): void {
  if (!container) return;
  const focusables = Array.from(
    container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)
  ).filter((el) => isFocusableVisible(el) || el === document.activeElement);

  if (focusables.length === 0) {
    e.preventDefault();
    container.focus();
    return;
  }

  const first = focusables[0]!;
  const last = focusables[focusables.length - 1]!;
  const active = document.activeElement;

  if (e.shiftKey) {
    if (active === first || !container.contains(active)) {
      e.preventDefault();
      last.focus();
    }
  } else {
    if (active === last || !container.contains(active)) {
      e.preventDefault();
      first.focus();
    }
  }
}
