import React from 'react';
import { OctagonAlert } from 'lucide-react';
import type { Lang, SessionRecord } from '../types';
import { formatCuDisplay } from './MetricNumber';
import { SessionTimer } from './SessionTimer';

interface LiveBillingBarProps {
  session: SessionRecord | null;
  lang?: Lang;
  onRequestStop: () => void;
  stopLabel: string;
  variant: 'mobile-dock' | 'learn-banner';
  learnBannerText?: string;
  mockMode?: boolean | null;
  stoppingBusy?: boolean;
}

/**
 * Dual-state Live Billing Bar (BP-FE-MAJ-02):
 * - Priority: CLEANUP_PENDING > STOPPING > STARTING > RUNNING (independent of mockMode)
 * - mockMode === null (unknown) receives warning treatment
 * - Mobile variant: exact 48px at default text scale, 2 explicit rows (Row 1: GPU + localized state;
 *   Row 2: burn rate + elapsed time), non-shrinking >=44x44 Stop button, ZERO ellipsis/clipping.
 */
export const LiveBillingBar: React.FC<LiveBillingBarProps> = ({
  session,
  lang = 'zh',
  onRequestStop,
  stopLabel,
  variant,
  learnBannerText,
  mockMode = null,
  stoppingBusy = false,
}) => {
  if (!session) return null;
  const st = session.status.toUpperCase();
  const active =
    st === 'RUNNING' || st === 'STARTING' || st === 'STOPPING' || st === 'CLEANUP_PENDING';
  if (!active) return null;

  const isZh = lang === 'zh';
  const isCleanup = st === 'CLEANUP_PENDING';
  const isStopping = st === 'STOPPING' || stoppingBusy;
  const isStarting = st === 'STARTING';
  const isMockUnknown = mockMode === null;
  const isMock = mockMode === true;

  // Priority: CLEANUP_PENDING > STOPPING > STARTING > RUNNING (independent of mock status)
  let signalColor = 'var(--sig-active)';
  let softBg = 'var(--sig-active-soft)';
  let dotClass = 'lab-dot lab-dot-active lab-dot-pulse';
  let stateGlyph = '▶';
  let stateLabel = isZh ? '运行中' : 'Running';

  if (isCleanup) {
    signalColor = 'var(--sig-warn)';
    softBg = 'var(--sig-warn-soft)';
    dotClass = 'lab-dot lab-dot-warn lab-dot-pulse';
    stateGlyph = '△';
    stateLabel = isZh ? '清理待确认' : 'Cleanup';
  } else if (isStopping) {
    signalColor = 'var(--sig-warn)';
    softBg = 'var(--sig-warn-soft)';
    dotClass = 'lab-dot lab-dot-warn lab-dot-pulse';
    stateGlyph = '■';
    stateLabel = isZh ? '停止中' : 'Stopping';
  } else if (isStarting) {
    signalColor = 'var(--sig-notice)';
    softBg = 'var(--sig-notice-soft)';
    dotClass = 'lab-dot lab-dot-notice lab-dot-pulse';
    stateGlyph = '◐';
    stateLabel = isZh ? '启动中' : 'Starting';
  } else if (isMockUnknown) {
    signalColor = 'var(--sig-warn)';
    softBg = 'var(--sig-warn-soft)';
    dotClass = 'lab-dot lab-dot-warn lab-dot-pulse';
    stateGlyph = '!';
    stateLabel = isZh ? '模式待核验' : 'Unverified';
  } else if (isMock) {
    signalColor = 'var(--sig-sim)';
    softBg = 'var(--sig-sim-soft)';
    dotClass = 'lab-dot lab-dot-sim lab-dot-pulse';
    stateGlyph = '◇';
    stateLabel = isZh ? '模拟运行' : 'Mock';
  }

  const rateText = isMock
    ? '0.00 CU/h'
    : `${formatCuDisplay(session.rate_per_hour)} CU/h`;

  if (variant === 'learn-banner') {
    const bannerCopy = isCleanup
      ? isZh
        ? `清理待确认：${session.accelerator} 释放未完成，可能持续计费`
        : `Cleanup pending: ${session.accelerator} release unconfirmed; billing may continue`
      : isStopping
        ? isZh
          ? `正在停止 ${session.accelerator} 实例，等待释放确认`
          : `Stopping ${session.accelerator} runtime; awaiting confirmation`
        : isStarting
          ? isZh
            ? `后台正在启动 ${session.accelerator} 实例`
            : `Background ${session.accelerator} runtime is starting`
          : isMockUnknown
            ? isZh
              ? `后台 ${session.accelerator} 运行中（计费模式核验中）`
              : `Background ${session.accelerator} active (verifying billing mode)`
            : isMock
              ? isZh
                ? `模拟运行 · 0 真实 CU (${session.accelerator})`
                : `Mock run · 0 real CU (${session.accelerator})`
              : learnBannerText ??
                `0 CU here · ${session.accelerator} ${stateLabel} (${rateText})`;

    return (
      <div
        role="status"
        data-testid="learn-bg-billing-banner"
        className="w-full px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-xs font-medium"
        style={{
          backgroundColor: softBg,
          borderBottom: `1px solid ${signalColor}`,
          color: 'var(--text-primary)',
        }}
      >
        <div className="flex items-center gap-2 min-w-0">
          <span className={dotClass} aria-hidden="true" />
          <span className="lab-mono shrink-0" aria-hidden="true">
            {stateGlyph}
          </span>
          <span>{bannerCopy}</span>
        </div>
        <button
          type="button"
          disabled={isStopping}
          onClick={onRequestStop}
          data-testid="learn-bg-stop-btn"
          className="lab-btn lab-btn-danger lab-btn-sm shrink-0"
        >
          {stopLabel}
        </button>
      </div>
    );
  }

  return (
    <div
      role="status"
      data-testid="live-billing-bar"
      style={{
        height: 'var(--billing-bar-h, 48px)',
        bottom: 'calc(var(--dock-h, 56px) + env(safe-area-inset-bottom, 0px))',
        zIndex: 'var(--z-dock, 35)',
        backgroundColor: 'var(--bg-surface)',
        borderTop: `2px solid ${signalColor}`,
      }}
      className="fixed inset-x-0 md:hidden box-border flex items-center justify-between gap-2 px-3 py-0"
    >
      <div className="flex items-center gap-2 min-w-0 flex-1">
        <span className={dotClass} aria-hidden="true" />
        <div className="flex flex-col justify-center min-w-0 leading-tight">
          <div
            data-testid="live-billing-row1"
            className="flex items-center gap-1.5 text-[12px] leading-[18px] font-semibold text-lab-primary whitespace-nowrap"
          >
            <span className="lab-mono" aria-hidden="true">
              {stateGlyph}
            </span>
            <span>{session.accelerator}</span>
            <span aria-hidden="true">·</span>
            <span>{stateLabel}</span>
          </div>
          <div
            data-testid="live-billing-row2"
            className="flex items-center gap-1.5 text-[11px] leading-[16px] text-lab-secondary lab-tabular whitespace-nowrap"
          >
            <span>{rateText}</span>
            <span aria-hidden="true">·</span>
            <SessionTimer
              startedAt={session.started_at}
              lang={lang}
              compact
              className="lab-mono tabular-nums text-[11px] leading-[16px] text-lab-secondary"
            />
          </div>
        </div>
      </div>

      <button
        type="button"
        disabled={isStopping}
        onClick={onRequestStop}
        data-testid="mobile-live-stop-btn"
        className="lab-btn lab-btn-danger shrink-0 min-h-11 min-w-11 h-11 px-3 text-xs"
      >
        <OctagonAlert className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
        <span>{stopLabel}</span>
      </button>
    </div>
  );
};
