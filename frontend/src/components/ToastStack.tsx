import React, { useEffect, useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, Info, X, XCircle } from 'lucide-react';
import type { ToastMessage } from '../types';

interface ToastStackProps {
  toasts: ToastMessage[];
  onDismiss: (id: string) => void;
  dismissLabel?: string;
  pausedByModal?: boolean;
}

const AUTO_DISMISS_MS = 4_800;

/**
 * P2-07 Fixed Top-Right ToastStack:
 * - Fixed desktop position `top: 64px; right: 16px`, mobile top strip (never occludes GPU cards).
 * - Strict z-index `var(--z-toast, 45)` < `z-modal: 50` < `z-palette: 60`.
 * - Separates polite `role="status"` and assertive `role="alert"` regions.
 * - Pauses timers while hovered/focused or while a modal is open.
 */
export const ToastStack: React.FC<ToastStackProps> = ({
  toasts,
  onDismiss,
  dismissLabel = 'Close',
  pausedByModal = false,
}) => {
  const [hovered, setHovered] = useState(false);
  const timersRef = useRef<Map<string, number>>(new Map());

  useEffect(() => {
    const timers = timersRef.current;
    if (pausedByModal || hovered) {
      for (const t of timers.values()) window.clearTimeout(t);
      timers.clear();
      return;
    }
    for (const toast of toasts) {
      if (toast.persistent || toast.level === 'error') continue;
      if (!timers.has(toast.id)) {
        const id = window.setTimeout(() => {
          timers.delete(toast.id);
          onDismiss(toast.id);
        }, AUTO_DISMISS_MS);
        timers.set(toast.id, id);
      }
    }
    const activeIds = new Set(toasts.map((t) => t.id));
    for (const [id, handle] of timers.entries()) {
      if (!activeIds.has(id)) {
        window.clearTimeout(handle);
        timers.delete(id);
      }
    }
    return () => {
      for (const t of timers.values()) window.clearTimeout(t);
      timers.clear();
    };
  }, [toasts, pausedByModal, hovered, onDismiss]);

  const visible = pausedByModal ? toasts.filter((t) => t.persistent) : toasts;
  if (visible.length === 0) return null;

  const politeToasts = visible.filter((t) => t.level !== 'error' && !t.persistent);
  const alertToasts = visible.filter((t) => t.level === 'error' || t.persistent);

  const renderItem = (toast: ToastMessage) => {
    const railClass =
      toast.level === 'error'
        ? 'lab-rail-danger'
        : toast.level === 'warn'
          ? 'lab-rail-warn'
          : toast.level === 'success'
            ? 'lab-rail-live'
            : 'lab-rail-notice';
    const Icon =
      toast.level === 'success'
        ? CheckCircle2
        : toast.level === 'warn'
          ? AlertTriangle
          : toast.level === 'error'
            ? XCircle
            : Info;
    const iconClass =
      toast.level === 'success'
        ? 'text-sig-live'
        : toast.level === 'warn'
          ? 'text-sig-warn'
          : toast.level === 'error'
            ? 'text-sig-danger'
            : 'text-sig-notice';

    return (
      <div
        key={toast.id}
        className={`pointer-events-auto lab-panel ${railClass} px-3.5 py-2.5 flex items-start justify-between gap-2.5`}
      >
        <div className="flex items-start gap-2.5 min-w-0 flex-1">
          <Icon className={`w-4 h-4 shrink-0 mt-0.5 ${iconClass}`} />
          <div className="min-w-0 flex-1 space-y-1">
            <div className="text-xs font-semibold text-lab-primary break-anywhere">
              {toast.title}
            </div>
            {toast.detail && (
              <div className="text-xs text-lab-secondary break-anywhere">{toast.detail}</div>
            )}
            {toast.actionLabel && toast.onAction && (
              <div className="pt-1">
                <button
                  type="button"
                  onClick={() => toast.onAction?.()}
                  className="lab-btn lab-btn-danger lab-btn-sm"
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
          className="lab-btn lab-btn-ghost min-h-11 min-w-11 -my-1.5 -mr-1.5 p-0 shrink-0"
        >
          <X className="w-4 h-4" />
        </button>
      </div>
    );
  };

  return (
    <div
      style={{ zIndex: 'var(--z-toast, 45)' }}
      className="fixed right-4 left-4 bottom-[calc(var(--shell-bottom,64px)+8px)] sm:bottom-auto sm:top-16 sm:left-auto sm:w-96 flex flex-col gap-2 pointer-events-none"
      data-testid="toast-stack"
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      onFocus={() => setHovered(true)}
      onBlur={() => setHovered(false)}
    >
      {alertToasts.length > 0 && (
        <div role="alert" aria-live="assertive" className="flex flex-col gap-2">
          {alertToasts.map(renderItem)}
        </div>
      )}
      {politeToasts.length > 0 && (
        <div role="status" aria-live="polite" className="flex flex-col gap-2">
          {politeToasts.map(renderItem)}
        </div>
      )}
    </div>
  );
};
