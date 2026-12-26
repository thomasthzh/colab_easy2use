import React, { useEffect, useState } from 'react';
import type { Lang } from '../types';

export interface SessionTimerProps {
  startedAt?: string | number | null;
  lang: Lang;
  compact?: boolean;
  className?: string;
}

/**
 * Isolated 1Hz elapsed-time display component preventing parent view re-renders every second.
 */
export const SessionTimer: React.FC<SessionTimerProps> = ({
  startedAt,
  lang,
  compact = false,
  className = 'lab-mono tabular-nums text-xs text-lab-secondary',
}) => {
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    if (!startedAt) return;
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [startedAt]);

  if (!startedAt) {
    return <span className={className}>—</span>;
  }

  const startMs =
    typeof startedAt === 'number'
      ? startedAt < 1e12
        ? startedAt * 1000
        : startedAt
      : Date.parse(startedAt);
  if (!Number.isFinite(startMs)) {
    return <span className={className}>—</span>;
  }

  const elapsedSec = Math.max(0, Math.floor((now - startMs) / 1000));
  const hrs = Math.floor(elapsedSec / 3600);
  const mins = Math.floor((elapsedSec % 3600) / 60);
  const secs = elapsedSec % 60;
  const formatted = `${String(hrs).padStart(2, '0')}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;

  return (
    <span className={className}>
      {compact ? formatted : `${lang === 'zh' ? '已运行 ' : 'Elapsed '}${formatted}`}
    </span>
  );
};
