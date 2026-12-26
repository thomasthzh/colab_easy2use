import React, { useEffect, useId, useRef } from 'react';
import { createPortal } from 'react-dom';
import { X } from 'lucide-react';
import {
  FOCUSABLE_SELECTOR,
  isFocusableVisible,
  isTopmostModalLayer,
  pushModalLayer,
  removeModalLayer,
  trapTabWithin,
} from './modalStack';

interface ModalProps {
  open: boolean;
  onClose: () => void;
  title: string;
  subtitle?: string;
  maxWidthClass?: string;
  testId?: string;
  closeLabel?: string;
  children: React.ReactNode;
  footer?: React.ReactNode;
}

/**
 * Portal Modal with z-modal (50 > z-toast 45), #app-shell[inert],
 * rAF cancel-first focus routing, and zero decorative blur.
 */
export const Modal: React.FC<ModalProps> = ({
  open,
  onClose,
  title,
  subtitle,
  maxWidthClass = 'max-w-lg',
  testId = 'lab-modal',
  closeLabel = 'Close dialog',
  children,
  footer,
}) => {
  const modalLayerId = useId();
  const titleId = useId();
  const descId = useId();
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const previousActiveRef = useRef<HTMLElement | null>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!open) return;

    previousActiveRef.current =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    pushModalLayer(modalLayerId);

    let rafId = window.requestAnimationFrame(() => {
      if (!isTopmostModalLayer(modalLayerId)) return;
      const container = dialogRef.current;
      if (!container) return;
      // Cancel-first focus priority: explicit data-autofocus -> cancel/close button -> first focusable
      const preferred =
        container.querySelector<HTMLElement>('[data-autofocus="true"]') ??
        container.querySelector<HTMLElement>('[data-cancel-focus="true"]');
      if (preferred && isFocusableVisible(preferred)) {
        preferred.focus();
        return;
      }
      const focusables = Array.from(
        container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)
      ).filter(isFocusableVisible);
      if (focusables[0]) {
        focusables[0].focus();
      } else {
        container.focus();
      }
    });

    const handleKeyDown = (e: KeyboardEvent) => {
      if (!isTopmostModalLayer(modalLayerId)) return;
      if (e.isComposing || e.keyCode === 229) return;
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation();
        onCloseRef.current();
        return;
      }
      if (e.key === 'Tab') {
        trapTabWithin(dialogRef.current, e);
      }
    };

    window.addEventListener('keydown', handleKeyDown, true);
    return () => {
      window.cancelAnimationFrame(rafId);
      rafId = 0;
      window.removeEventListener('keydown', handleKeyDown, true);
      removeModalLayer(modalLayerId);
      const toRestore = previousActiveRef.current;
      if (toRestore && typeof toRestore.focus === 'function' && document.contains(toRestore)) {
        window.requestAnimationFrame(() => toRestore.focus());
      }
    };
  }, [open, modalLayerId]);

  if (!open || typeof document === 'undefined') return null;

  return createPortal(
    <div
      style={{ zIndex: 'var(--z-modal, 50)' }}
      className="fixed inset-0 flex items-center justify-center p-3 sm:p-5 bg-black/75"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget && isTopmostModalLayer(modalLayerId)) {
          onClose();
        }
      }}
      data-testid={`${testId}-backdrop`}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-describedby={subtitle ? descId : undefined}
        tabIndex={-1}
        data-testid={testId}
        className={`lab-panel w-full ${maxWidthClass} max-h-[90dvh] flex flex-col overflow-hidden`}
        style={{ borderRadius: 'var(--radius-modal, 12px)' }}
      >
        <div
          className="flex items-start justify-between gap-3 px-4 sm:px-5 py-3.5"
          style={{ borderBottom: '1px solid var(--border-subtle)' }}
        >
          <div className="min-w-0 flex-1">
            <h2
              id={titleId}
              className="text-base font-semibold text-lab-primary break-anywhere"
            >
              {title}
            </h2>
            {subtitle && (
              <p
                id={descId}
                className="mt-0.5 text-xs sm:text-sm text-lab-secondary break-anywhere"
              >
                {subtitle}
              </p>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label={closeLabel}
            data-testid={`${testId}-close`}
            className="lab-btn lab-btn-ghost min-h-11 min-w-11 p-0 shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 sm:p-5 overflow-y-auto flex-1 space-y-4 min-w-0">{children}</div>

        {footer && (
          <div
            className="px-4 sm:px-5 py-3.5 flex flex-wrap items-center justify-end gap-2.5"
            style={{
              borderTop: '1px solid var(--border-subtle)',
              backgroundColor: 'var(--bg-elevated)',
            }}
          >
            {footer}
          </div>
        )}
      </div>
    </div>,
    document.body
  );
};
