import React, { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, Info, X, XCircle } from 'lucide-react';
import type { ToastMessage } from '../types';

interface ToastStackProps {
  toasts: ToastMessage[];
  onDismiss: (id: string) => void;
  dismissLabel?: string;
  terminalOpen?: boolean;
}

export const ToastStack: React.FC<ToastStackProps> = ({
  toasts,
  onDismiss,
  dismissLabel = 'Close',
  terminalOpen = false,
}) => {
  const [measuredBottomPx, setMeasuredBottomPx] = useState<number | null>(null);

  useEffect(() => {
    if (toasts.length === 0) return;

    const updateOffset = () => {
      const drawer = document.querySelector('[data-testid="terminal-drawer"]');
      if (drawer) {
        const rect = drawer.getBoundingClientRect();
        if (rect.height > 0 && rect.top < window.innerHeight) {
          const fromViewportBottom = Math.max(24, Math.ceil(window.innerHeight - rect.top + 12));
          setMeasuredBottomPx(fromViewportBottom);
          return;
        }
      }
      setMeasuredBottomPx(null);
    };

    updateOffset();
    const drawer = document.querySelector('[data-testid="terminal-drawer"]');
    let ro: ResizeObserver | null = null;
    if (drawer && typeof ResizeObserver !== 'undefined') {
      ro = new ResizeObserver(updateOffset);
      ro.observe(drawer);
    }
    window.addEventListener('resize', updateOffset);
    return () => {
      ro?.disconnect();
      window.removeEventListener('resize', updateOffset);
    };
  }, [toasts.length, terminalOpen]);

  if (toasts.length === 0) return null;

  const fallbackBottomClass = terminalOpen
    ? 'bottom-[412px] lg:bottom-[348px]'
    : 'bottom-28 lg:bottom-14';

  return (
    <div
      role="status"
      aria-live="polite"
      style={measuredBottomPx !== null ? { bottom: `${measuredBottomPx}px` } : undefined}
      className={`fixed ${
        measuredBottomPx === null ? fallbackBottomClass : ''
      } right-3 left-3 sm:left-auto sm:w-96 z-[70] flex flex-col gap-2 pointer-events-none transition-[bottom] duration-150`}
      data-testid="toast-stack"
    >
      {toasts.map((toast) => {
        const borderTone =
          toast.level === 'success'
            ? 'border-[#34D399]'
            : toast.level === 'warn'
              ? 'border-[#FBBF24]'
              : toast.level === 'error'
                ? 'border-[#BE123C]'
                : 'border-[#22D3EE]';
        const Icon =
          toast.level === 'success'
            ? CheckCircle2
            : toast.level === 'warn'
              ? AlertTriangle
              : toast.level === 'error'
                ? XCircle
                : Info;
        const iconColor =
          toast.level === 'success'
            ? 'text-accent-emerald'
            : toast.level === 'warn'
              ? 'text-accent-amber'
              : toast.level === 'error'
                ? 'text-accent-rose'
                : 'text-accent-cyan';

        return (
          <div
            key={toast.id}
            role={toast.level === 'error' || toast.persistent ? 'alert' : undefined}
            className={`pointer-events-auto lab-surface rounded-xl border-l-4 ${borderTone} px-3.5 py-2.5 flex items-start justify-between gap-2.5 shadow-lg`}
          >
            <div className="flex items-start gap-2.5 min-w-0 flex-1">
              <Icon className={`w-4 h-4 shrink-0 mt-0.5 ${iconColor}`} />
              <div className="min-w-0 flex-1 space-y-1.5">
                <div className="text-xs font-semibold text-lab-primary break-anywhere">
                  {toast.title}
                </div>
                {toast.detail && (
                  <div className="text-[11px] text-lab-secondary break-anywhere">
                    {toast.detail}
                  </div>
                )}
                {toast.actionLabel && toast.onAction && (
                  <div>
                    <button
                      type="button"
                      onClick={() => {
                        toast.onAction?.();
                      }}
                      className="btn-danger-rose min-h-11 px-3 rounded-lg text-xs font-semibold"
                    >
                      {toast.actionLabel}
                    </button>
                  </div>
                )}
              </div>
            </div>
            <button
              type="button"
              onClick={() => onDismiss(toast.id)}
              aria-label={dismissLabel}
              className="btn-surface min-h-11 min-w-11 -my-1 -mr-1 inline-flex items-center justify-center rounded-lg text-lab-secondary shrink-0"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        );
      })}
    </div>
  );
};
