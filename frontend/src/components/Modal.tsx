import React, { useEffect, useId, useRef } from 'react';
import { X } from 'lucide-react';
import {
  FOCUSABLE_SELECTOR,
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

    const focusTimer = window.setTimeout(() => {
      if (!isTopmostModalLayer(modalLayerId)) return;
      const container = dialogRef.current;
      if (!container) return;
      const preferred = container.querySelector<HTMLElement>('[data-autofocus="true"]');
      if (preferred) {
        preferred.focus();
        return;
      }
      const focusables = container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR);
      if (focusables[0]) {
        focusables[0].focus();
      } else {
        container.focus();
      }
    }, 10);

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
      window.clearTimeout(focusTimer);
      window.removeEventListener('keydown', handleKeyDown, true);
      removeModalLayer(modalLayerId);
      const toRestore = previousActiveRef.current;
      if (toRestore && typeof toRestore.focus === 'function' && document.contains(toRestore)) {
        window.setTimeout(() => toRestore.focus(), 0);
      }
    };
  }, [open, modalLayerId]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-3 sm:p-5 bg-black/70 backdrop-blur-xs"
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
        className={`lab-surface w-full ${maxWidthClass} max-h-[90dvh] flex flex-col rounded-xl overflow-hidden`}
      >
        <div className="flex items-start justify-between gap-3 px-4 sm:px-5 py-3.5 border-b">
          <div className="min-w-0 flex-1">
            <h2
              id={titleId}
              className="text-base sm:text-lg font-semibold text-lab-primary break-anywhere"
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
            className="btn-surface min-h-11 min-w-11 inline-flex items-center justify-center rounded-lg shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 sm:p-5 overflow-y-auto flex-1 space-y-4 min-w-0">{children}</div>

        {footer && (
          <div className="px-4 sm:px-5 py-3.5 border-t flex flex-wrap items-center justify-end gap-2.5 bg-black/10">
            {footer}
          </div>
        )}
      </div>
    </div>
  );
};
