/**
 * Centralized modal & overlay stack manager:
 * - Coordinates single topmost Escape & Tab focus containment across stacked overlays.
 * - Manages document.body.style.overflow lock centrally so out-of-order overlay unmounts
 *   can NEVER leave body scrolling locked.
 */
const activeModalStack: string[] = [];
let savedBodyOverflow: string | null = null;

export const FOCUSABLE_SELECTOR = [
  'a[href]',
  'button:not([disabled])',
  'input:not([disabled])',
  'select:not([disabled])',
  'textarea:not([disabled])',
  '[tabindex]:not([tabindex="-1"])',
].join(',');

export function pushModalLayer(id: string): void {
  const wasEmpty = activeModalStack.length === 0;
  const idx = activeModalStack.indexOf(id);
  if (idx !== -1) {
    activeModalStack.splice(idx, 1);
  }
  activeModalStack.push(id);

  if (wasEmpty && typeof document !== 'undefined') {
    savedBodyOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
  }
}

export function removeModalLayer(id: string): void {
  const idx = activeModalStack.indexOf(id);
  if (idx !== -1) {
    activeModalStack.splice(idx, 1);
  }
  if (activeModalStack.length === 0 && typeof document !== 'undefined') {
    document.body.style.overflow = savedBodyOverflow ?? '';
    savedBodyOverflow = null;
  }
}

export function isTopmostModalLayer(id: string): boolean {
  return (
    activeModalStack.length > 0 &&
    activeModalStack[activeModalStack.length - 1] === id
  );
}

export function hasAnyOpenModalLayer(): boolean {
  return activeModalStack.length > 0;
}

export function trapTabWithin(container: HTMLElement | null, e: KeyboardEvent): void {
  if (!container) return;
  const focusables = Array.from(
    container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)
  ).filter((el) => el.offsetParent !== null || el === document.activeElement);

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
