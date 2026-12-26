import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Copy, Download, Pause, Play, Search, Terminal, X } from 'lucide-react';
import { triggerBlobDownload } from '../api';
import { getJobLogs } from '../api/datasets';
import type { SseConnectionState } from '../stores/contracts';
import type { EventLogItem, Lang } from '../types';

interface TerminalDrawerProps {
  open: boolean;
  onClose: () => void;
  events: EventLogItem[];
  sseStatus: SseConnectionState;
  lang: Lang;
  activeJobId?: string | null;
  onCopiedToast: () => void;
  onCopyFailedToast: () => void;
}

type LevelFilter = 'all' | 'info' | 'success' | 'warn' | 'error';

const ROW_HEIGHT = 28;
const OVERSCAN = 8;

/**
 * Lightweight native virtual list (~35 lines) capping rendered log DOM nodes at <= 60.
 */
function useVirtualList(totalCount: number, containerHeight: number, scrollTop: number) {
  const visibleCount = Math.max(1, Math.ceil(containerHeight / ROW_HEIGHT));
  const start = Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - OVERSCAN);
  const end = Math.min(totalCount, start + visibleCount + OVERSCAN * 2);
  return {
    start,
    end,
    totalHeight: totalCount * ROW_HEIGHT,
    offsetY: start * ROW_HEIGHT,
  };
}

function formatEventTime(ts: string | number): string {
  try {
    const d = typeof ts === 'number' ? new Date(ts < 1e12 ? ts * 1000 : ts) : new Date(ts);
    if (Number.isNaN(d.getTime())) return String(ts);
    return d.toLocaleTimeString([], { hour12: false });
  } catch {
    return String(ts);
  }
}

export const TerminalDrawer: React.FC<TerminalDrawerProps> = ({
  open,
  onClose,
  events,
  sseStatus,
  lang,
  activeJobId = null,
  onCopiedToast,
  onCopyFailedToast,
}) => {
  const isZh = lang === 'zh';
  const [query, setQuery] = useState('');
  const [levelFilter, setLevelFilter] = useState<LevelFilter>('all');
  const [paused, setPaused] = useState(false);
  const [scrollTop, setScrollTop] = useState(0);
  const [viewportH, setViewportH] = useState(260);
  const [jobLogLines, setJobLogLines] = useState<string[]>([]);
  const [mode, setMode] = useState<'events' | 'job'>(activeJobId ? 'job' : 'events');
  const jobCursorRef = useRef(0);
  const inflightRef = useRef(false);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (activeJobId) setMode('job');
  }, [activeJobId]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  useEffect(() => {
    if (!open || mode !== 'job' || !activeJobId) return;
    let cancelled = false;
    jobCursorRef.current = 0;
    inflightRef.current = false;
    setJobLogLines([]);

    const pollLogs = async () => {
      if (inflightRef.current) return;
      inflightRef.current = true;
      try {
        const res = await getJobLogs(activeJobId, jobCursorRef.current);
        if (cancelled) return;
        if (res.content) {
          const incoming = res.content.split(/\r?\n/).filter(Boolean);
          setJobLogLines((prev) => [...prev, ...incoming].slice(-2000));
        }
        jobCursorRef.current = res.cursor;
      } catch {
        // ignore transient tail errors
      } finally {
        inflightRef.current = false;
      }
    };

    void pollLogs();
    const timer = window.setInterval(() => void pollLogs(), 2500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [open, mode, activeJobId]);

  const filteredEvents = useMemo(() => {
    const q = query.trim().toLowerCase();
    return events.filter((ev) => {
      if (levelFilter !== 'all' && ev.level !== levelFilter) return false;
      if (!q) return true;
      return (
        ev.message.toLowerCase().includes(q) ||
        ev.type.toLowerCase().includes(q) ||
        (ev.entity_id ?? '').toLowerCase().includes(q)
      );
    });
  }, [events, levelFilter, query]);

  const rows = useMemo(() => {
    if (mode === 'job') {
      const q = query.trim().toLowerCase();
      return jobLogLines
        .filter((line) => !q || line.toLowerCase().includes(q))
        .map((line, i) => ({
          key: `job-${i}`,
          level: 'info' as const,
          text: line,
        }));
    }
    return filteredEvents.map((ev) => ({
      key: `ev-${ev.id}`,
      level: ev.level,
      text: `[${formatEventTime(ev.created_at)}] [${ev.level.toUpperCase()}] [${ev.type}${
        ev.entity_id ? `:${ev.entity_id}` : ''
      }] ${ev.message}`,
    }));
  }, [mode, jobLogLines, filteredEvents, query]);

  const virt = useVirtualList(rows.length, viewportH, scrollTop);
  const visibleSlice = rows.slice(virt.start, virt.end);

  useEffect(() => {
    if (!open || paused) return;
    const el = scrollRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
      setScrollTop(el.scrollTop);
    }
  }, [rows.length, open, paused]);

  const handleScroll = useCallback((e: React.UIEvent<HTMLDivElement>) => {
    const target = e.currentTarget;
    setScrollTop(target.scrollTop);
    setViewportH(target.clientHeight || 260);
  }, []);

  if (!open) return null;

  const serialize = () => rows.map((r) => r.text).join('\n');

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(serialize());
      onCopiedToast();
    } catch {
      onCopyFailedToast();
    }
  };

  const handleDownload = () => {
    const blob = new Blob([serialize()], { type: 'text/plain;charset=utf-8' });
    triggerBlobDownload(blob, `colab-easy2use-${mode}-logs.log`);
  };

  const sseDotClass =
    sseStatus === 'live'
      ? 'lab-dot-live'
      : sseStatus === 'suspect' || sseStatus === 'reconnecting'
        ? 'lab-dot-warn'
        : 'lab-dot-notice';

  return (
    <section
      aria-label={isZh ? '实时日志抽屉' : 'Live Log Drawer'}
      data-testid="terminal-drawer"
      style={{
        zIndex: 'var(--z-drawer, 40)',
        backgroundColor: 'var(--bg-surface)',
        borderTop: '1px solid var(--border-default)',
        bottom: 'var(--shell-bottom, 0px)',
        height: 'min(320px, calc(var(--vv-h, 100dvh) - var(--header-h, 52px) - var(--shell-bottom, 0px)))',
        maxHeight: 'calc(var(--vv-h, 100dvh) - var(--header-h, 52px) - var(--shell-bottom, 0px))',
      }}
      className="fixed inset-x-0 flex flex-col"
    >
      <div
        className="flex flex-wrap items-center justify-between gap-2 px-3 py-2"
        style={{ borderBottom: '1px solid var(--border-subtle)' }}
      >
        <div className="flex items-center gap-2 text-xs font-medium">
          <Terminal className="w-4 h-4 text-lab-secondary" />
          <span className="text-lab-primary">{isZh ? '事件流与日志' : 'Events & Logs'}</span>
          <span className="lab-badge lab-badge-neutral">
            <span className={`lab-dot ${sseDotClass}`} />
            <span>{sseStatus}</span>
          </span>
          {activeJobId && (
            <div className="inline-flex rounded-md overflow-hidden border border-border-default">
              <button
                type="button"
                onClick={() => setMode('events')}
                className="px-2 py-1 text-xs"
                style={{
                  backgroundColor: mode === 'events' ? 'var(--bg-elevated)' : 'transparent',
                }}
              >
                SSE
              </button>
              <button
                type="button"
                onClick={() => setMode('job')}
                className="px-2 py-1 text-xs"
                style={{
                  backgroundColor: mode === 'job' ? 'var(--bg-elevated)' : 'transparent',
                }}
              >
                {isZh ? '作业日志' : 'Job Tail'}
              </button>
            </div>
          )}
        </div>

        <div className="flex items-center gap-1.5 flex-wrap">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-lab-muted absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={isZh ? '过滤日志...' : 'Filter logs...'}
              aria-label={isZh ? '过滤日志' : 'Filter logs'}
              className="lab-input min-h-11 sm:min-h-8 py-1 pl-8 pr-2 text-base sm:text-xs w-40 sm:w-52"
            />
          </div>

          {mode === 'events' && (
            <select
              value={levelFilter}
              onChange={(e) => setLevelFilter(e.target.value as LevelFilter)}
              aria-label={isZh ? '日志级别过滤' : 'Log level filter'}
              className="lab-select min-h-11 sm:min-h-8 py-1 px-2 text-base sm:text-xs w-24"
            >
              <option value="all">{isZh ? '全部' : 'All'}</option>
              <option value="info">INFO</option>
              <option value="success">OK</option>
              <option value="warn">WARN</option>
              <option value="error">ERROR</option>
            </select>
          )}

          <button
            type="button"
            onClick={() => setPaused((p) => !p)}
            aria-label={paused ? 'Resume auto-scroll' : 'Pause auto-scroll'}
            className="lab-btn lab-btn-ghost lab-btn-sm"
          >
            {paused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
          </button>
          <button
            type="button"
            onClick={handleCopy}
            aria-label={isZh ? '复制日志' : 'Copy logs'}
            className="lab-btn lab-btn-ghost lab-btn-sm"
          >
            <Copy className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={handleDownload}
            aria-label={isZh ? '下载日志' : 'Download logs'}
            className="lab-btn lab-btn-ghost lab-btn-sm"
          >
            <Download className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close log drawer"
            className="lab-btn lab-btn-ghost lab-btn-sm"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </div>

      <div
        ref={scrollRef}
        onScroll={handleScroll}
        className="flex-1 overflow-y-auto px-3 py-2 lab-mono text-xs"
        style={{ backgroundColor: 'var(--bg-canvas)' }}
      >
        {rows.length === 0 ? (
          <div className="py-8 text-center text-lab-muted">
            {isZh ? '暂无匹配日志记录。' : 'No matching log entries.'}
          </div>
        ) : (
          <div style={{ height: `${virt.totalHeight}px`, position: 'relative' }}>
            <div style={{ transform: `translateY(${virt.offsetY}px)` }}>
              {visibleSlice.map((row) => {
                const color =
                  row.level === 'error'
                    ? 'var(--sig-danger)'
                    : row.level === 'warn'
                      ? 'var(--sig-warn)'
                      : row.level === 'success'
                        ? 'var(--sig-live)'
                        : 'var(--text-secondary)';
                return (
                  <div
                    key={row.key}
                    style={{ height: `${ROW_HEIGHT}px`, lineHeight: `${ROW_HEIGHT}px`, color }}
                    className="truncate whitespace-nowrap"
                  >
                    {row.text}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </section>
  );
};

export default TerminalDrawer;
