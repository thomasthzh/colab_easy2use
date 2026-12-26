import React, { useEffect, useId, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { X } from 'lucide-react';
import { acquireScrollLock } from '../stores/viewportStore';
import {
  isFocusableVisible,
  isTopmostModalLayer,
  pushModalLayer,
  removeModalLayer,
  trapTabWithin,
} from './modalStack';

export interface BottomSheetStopResult {
  ok: boolean;
  uncertain?: boolean;
}

export interface BottomSheetProps {
  open: boolean;
  onClose: () => void;
  title: string;
  subtitle?: string;
  testId?: string;
  closeLabel?: string;
  /** Optional WCAG 2.5.7 dual-channel Slide-to-Stop + Solid Confirm action */
  stopAction?: {
    slidePrompt: string;
    confirmLabel: string;
    cancelLabel: string;
    confirmTestId?: string;
    busy?: boolean;
    onConfirm: () => void | boolean | BottomSheetStopResult | Promise<void | boolean | BottomSheetStopResult>;
  };
  children?: React.ReactNode;
}

/**
 * Pure slider gesture state machine helper exported for deterministic unit tests (BP-FE-MAJ-03):
 * - Arm ONLY primary pointer (`isPrimary`) starting at `<= 0.15` (15%) of effective track width.
 * - Commit ONCE on matching `pointerId` `pointerup` at `>= 0.95` (95%) from final event position.
 */
export function createSlideCommitGuard() {
  let armedPointerId: number | null = null;
  let latched = false;

  return {
    onPointerDown(pointerId: number, isPrimary: boolean, startRatio: number, busy: boolean): boolean {
      if (!isPrimary || busy || latched) return false;
      if (!Number.isFinite(startRatio) || startRatio > 0.15) return false;
      armedPointerId = pointerId;
      return true;
    },
    isArmed(pointerId?: number): boolean {
      if (armedPointerId === null) return false;
      return pointerId === undefined ? true : armedPointerId === pointerId;
    },
    onPointerUp(pointerId: number, isPrimary: boolean, endRatio: number, busy: boolean): boolean {
      const matched = armedPointerId !== null && pointerId === armedPointerId && isPrimary;
      armedPointerId = null;
      if (!matched || busy || latched) return false;
      if (!Number.isFinite(endRatio) || endRatio < 0.95) return false;
      latched = true;
      return true;
    },
    onConfirmButtonClick(busy: boolean): boolean {
      if (busy || latched) return false;
      armedPointerId = null;
      latched = true;
      return true;
    },
    cancelGesture(): void {
      armedPointerId = null;
    },
    resetLatch(): void {
      armedPointerId = null;
      latched = false;
    },
    isLatched(): boolean {
      return latched;
    },
  };
}

function ratioFromPointerEvent(el: HTMLInputElement, clientX: number, fallbackValue: number): number {
  const rect = el.getBoundingClientRect();
  if (!rect || rect.width <= 0) {
    return fallbackValue / 100;
  }
  return Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
}

/**
 * Mobile-first BottomSheet (z-sheet: 55, BP-FE-MAJ-03):
 * - Primary pointer <= 15% origin arming + pointerId capture
 * - Visual-only onChange; commits ONCE on matching pointerup >= 95%
 * - Shared synchronous submit latch between slider & Confirm button
 * - Confirm LEFT / Cancel RIGHT (>= 48px), Cancel receives initial focus (data-cancel-focus="true")
 * - Backdrop dismiss requires matching backdrop pointerdown + click
 */
export const BottomSheet: React.FC<BottomSheetProps> = ({
  open,
  onClose,
  title,
  subtitle,
  testId = 'bottom-sheet',
  closeLabel,
  stopAction,
  children,
}) => {
  const layerId = useId();
  const titleId = useId();
  const sheetRef = useRef<HTMLDivElement | null>(null);
  const prevFocusRef = useRef<HTMLElement | null>(null);
  const dragStartYRef = useRef<number | null>(null);
  const backdropDownRef = useRef(false);
  const guardRef = useRef(createSlideCommitGuard());
  const [slideVal, setSlideVal] = useState(0);
  const [latchedUi, setLatchedUi] = useState(false);

  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const busyRef = useRef(Boolean(stopAction?.busy));
  busyRef.current = Boolean(stopAction?.busy);
  const onConfirmRef = useRef(stopAction?.onConfirm);
  onConfirmRef.current = stopAction?.onConfirm;

  useEffect(() => {
    if (!open) {
      guardRef.current.resetLatch();
      setLatchedUi(false);
      setSlideVal(0);
      backdropDownRef.current = false;
      return;
    }
    guardRef.current.resetLatch();
    setLatchedUi(false);
    setSlideVal(0);
    backdropDownRef.current = false;

    prevFocusRef.current =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    pushModalLayer(layerId);
    const releaseLock = acquireScrollLock();

    const rafId = window.requestAnimationFrame(() => {
      if (!isTopmostModalLayer(layerId)) return;
      const container = sheetRef.current;
      if (!container) return;
      const cancelBtn = container.querySelector<HTMLElement>('[data-cancel-focus="true"]');
      if (cancelBtn && isFocusableVisible(cancelBtn)) {
        cancelBtn.focus();
      } else {
        container.focus();
      }
    });

    const onKeyDown = (e: KeyboardEvent) => {
      if (!isTopmostModalLayer(layerId)) return;
      if (e.key === 'Escape') {
        e.preventDefault();
        if (!busyRef.current) onCloseRef.current();
        return;
      }
      if (e.key === 'Tab') {
        trapTabWithin(sheetRef.current, e);
      }
    };
    window.addEventListener('keydown', onKeyDown, true);
    return () => {
      window.cancelAnimationFrame(rafId);
      window.removeEventListener('keydown', onKeyDown, true);
      releaseLock();
      removeModalLayer(layerId);
      const prev = prevFocusRef.current;
      if (prev && document.contains(prev)) {
        window.requestAnimationFrame(() => prev.focus());
      }
    };
  }, [open, layerId]);

  const executeLatchedConfirm = () => {
    setLatchedUi(true);
    const fn = onConfirmRef.current;
    if (!fn) return;
    void Promise.resolve(fn()).then(
      (res) => {
        // Reset latch ONLY on confirmed failure; uncertain outcomes retain reconciliation state
        const confirmedFailure =
          res === false ||
          (typeof res === 'object' && res !== null && res.ok === false && !res.uncertain);
        if (confirmedFailure) {
          guardRef.current.resetLatch();
          setLatchedUi(false);
          setSlideVal(0);
        }
      },
      () => {
        guardRef.current.resetLatch();
        setLatchedUi(false);
        setSlideVal(0);
      }
    );
  };

  const resetIfNotLatched = () => {
    if (!guardRef.current.isLatched()) {
      guardRef.current.cancelGesture();
      setSlideVal(0);
    }
  };

  if (!open || typeof document === 'undefined') return null;

  const isDisabled = Boolean(stopAction?.busy) || latchedUi;

  return createPortal(
    <div
      style={{ zIndex: 'var(--z-sheet, 55)' }}
      className="fixed inset-0 flex items-end justify-center bg-black/75"
      onPointerDown={(e) => {
        backdropDownRef.current = e.target === e.currentTarget;
      }}
      onClick={(e) => {
        const matched = backdropDownRef.current && e.target === e.currentTarget;
        backdropDownRef.current = false;
        if (matched && isTopmostModalLayer(layerId) && !busyRef.current) {
          onClose();
        }
      }}
      data-testid={`${testId}-backdrop`}
    >
      <div
        ref={sheetRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
        data-testid={testId}
        className="lab-panel w-full max-w-lg max-h-[90dvh] flex flex-col overflow-hidden"
        style={{
          borderBottomLeftRadius: 0,
          borderBottomRightRadius: 0,
          paddingBottom: 'env(safe-area-inset-bottom, 0px)',
        }}
      >
        <div
          className="flex justify-center pt-2 pb-1 shrink-0 cursor-grab"
          onPointerDown={(e) => {
            if (e.isPrimary) dragStartYRef.current = e.clientY;
          }}
          onPointerUp={(e) => {
            if (
              e.isPrimary &&
              dragStartYRef.current !== null &&
              e.clientY - dragStartYRef.current > 72 &&
              !busyRef.current
            ) {
              onClose();
            }
            dragStartYRef.current = null;
          }}
          onPointerCancel={() => {
            dragStartYRef.current = null;
          }}
        >
          <span
            className="w-10 h-1 rounded-full"
            style={{ backgroundColor: 'var(--border-control)' }}
            aria-hidden="true"
          />
        </div>

        <div
          className="flex items-start justify-between gap-3 px-4 py-3 shrink-0"
          style={{ borderBottom: '1px solid var(--border-subtle)' }}
        >
          <div className="min-w-0 flex-1">
            <h2 id={titleId} className="text-base font-semibold text-lab-primary">
              {title}
            </h2>
            {subtitle && <p className="text-xs text-lab-secondary mt-0.5">{subtitle}</p>}
          </div>
          <button
            type="button"
            onClick={onClose}
            disabled={Boolean(stopAction?.busy)}
            aria-label={closeLabel ?? 'Close'}
            className="lab-btn lab-btn-ghost min-h-11 min-w-11 p-0 shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 overflow-y-auto flex-1 space-y-4">{children}</div>

        {stopAction && (
          <div
            className="p-4 pt-3 space-y-3 shrink-0"
            style={{
              borderTop: '1px solid var(--border-subtle)',
              backgroundColor: 'var(--bg-surface)',
            }}
          >
            <div className="lab-elevated p-3 space-y-2">
              <label
                htmlFor={`${layerId}-slide`}
                className="block text-xs font-medium text-lab-secondary"
              >
                {stopAction.slidePrompt}
              </label>
              <input
                id={`${layerId}-slide`}
                type="range"
                min={0}
                max={100}
                value={slideVal}
                disabled={isDisabled}
                onPointerDown={(e) => {
                  const ratio = ratioFromPointerEvent(e.currentTarget, e.clientX, 0);
                  const armed = guardRef.current.onPointerDown(
                    e.pointerId,
                    e.isPrimary,
                    ratio,
                    isDisabled
                  );
                  if (!armed) {
                    setSlideVal(0);
                    return;
                  }
                  try {
                    e.currentTarget.setPointerCapture?.(e.pointerId);
                  } catch {
                    // ignore synthetic environments without capture
                  }
                  setSlideVal(Math.round(ratio * 100));
                }}
                onPointerMove={(e) => {
                  if (!guardRef.current.isArmed(e.pointerId)) return;
                  const ratio = ratioFromPointerEvent(e.currentTarget, e.clientX, slideVal);
                  setSlideVal(Math.round(ratio * 100));
                }}
                onChange={(e) => {
                  // Visual-only; NEVER commits from onChange (BP-FE-MAJ-03)
                  if (guardRef.current.isArmed()) {
                    setSlideVal(Number(e.target.value));
                  } else {
                    setSlideVal(0);
                  }
                }}
                onPointerUp={(e) => {
                  const ratio = ratioFromPointerEvent(e.currentTarget, e.clientX, slideVal);
                  const committed = guardRef.current.onPointerUp(
                    e.pointerId,
                    e.isPrimary,
                    ratio,
                    isDisabled
                  );
                  if (committed) {
                    setSlideVal(100);
                    executeLatchedConfirm();
                  } else {
                    setSlideVal(0);
                  }
                }}
                onPointerCancel={resetIfNotLatched}
                onLostPointerCapture={resetIfNotLatched}
                onBlur={resetIfNotLatched}
                aria-label={stopAction.slidePrompt}
                data-testid={`${testId}-slide`}
                className="lab-range lab-range-danger"
              />
            </div>

            {/* Confirm LEFT / Cancel RIGHT (>= 48px), Cancel receives initial focus */}
            <div className="grid grid-cols-2 gap-2.5">
              <button
                type="button"
                disabled={isDisabled}
                onClick={() => {
                  if (guardRef.current.onConfirmButtonClick(isDisabled)) {
                    executeLatchedConfirm();
                  }
                }}
                data-testid={stopAction.confirmTestId ?? `${testId}-confirm`}
                className="lab-btn lab-btn-danger lab-btn-lg min-h-12"
              >
                {stopAction.confirmLabel}
              </button>
              <button
                type="button"
                data-cancel-focus="true"
                onClick={onClose}
                disabled={Boolean(stopAction.busy)}
                data-testid={`${testId}-cancel`}
                className="lab-btn lab-btn-secondary lab-btn-lg min-h-12"
              >
                {stopAction.cancelLabel}
              </button>
            </div>
          </div>
        )}
      </div>
    </div>,
    document.body
  );
};

export default BottomSheet;
