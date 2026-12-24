import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  Pause,
  Play,
  Search,
  Terminal,
} from 'lucide-react';
import { triggerBlobDownload } from '../api';
import type { TranslationDict } from '../i18n';
import type { EventLogItem } from '../types';

interface TerminalDrawerProps {
  open: boolean;
  onToggle: () => void;
  events: EventLogItem[];
  sseConnected: boolean;
  t: TranslationDict;
  onCopiedToast: () => void;
  onCopyFailedToast: () => void;
}

type LevelFilter = 'all' | 'info' | 'success' | 'warn' | 'error';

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
  onToggle,
  events,
  sseConnected,
  t,
  onCopiedToast,
  onCopyFailedToast,
}) => {
  const [query, setQuery] = useState('');
  const [levelFilter, setLevelFilter] = useState<LevelFilter>('all');
  const [paused, setPaused] = useState(false);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const filtered = useMemo(() => {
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

  const tailEvent = filtered.length > 0 ? filtered[filtered.length - 1] : null;
  const tailIdentity = tailEvent
    ? `${tailEvent.id}-${tailEvent.created_at}-${tailEvent.message}`
    : 'empty';

  useEffect(() => {
    if (!open || paused) return;
    const container = scrollRef.current;
    if (container) {
      container.scrollTop = container.scrollHeight;
    }
  }, [tailIdentity, open, paused]);

  const latestEvent = events.length > 0 ? events[events.length - 1] : null;

  const serializeLogs = () =>
    filtered
      .map(
        (ev) =>
          `[${formatEventTime(ev.created_at)}] [${ev.level.toUpperCase()}] [${ev.type}${
            ev.entity_id ? `:${ev.entity_id}` : ''
          }] ${ev.message}`
      )
      .join('\n');

  const handleCopy = async () => {
    const text = serializeLogs();
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(text);
        onCopiedToast();
        return;
      }
      const ta = document.createElement('textarea');
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      const copied = document.execCommand('copy');
      document.body.removeChild(ta);
      if (copied) {
        onCopiedToast();
      } else {
        onCopyFailedToast();
      }
    } catch {
      onCopyFailedToast();
    }
  };

  const handleDownload = () => {
    const blob = new Blob([serializeLogs() || 'No events recorded.\n'], {
      type: 'text/plain;charset=utf-8',
    });
    triggerBlobDownload(blob, `colab_easy2use_events_${Date.now()}.log`);
  };

  const levelLabels: Record<LevelFilter, string> = {
    all: t.termFilterAll,
    info: t.termFilterInfo,
    success: t.termFilterSuccess,
    warn: t.termFilterWarn,
    error: t.termFilterError,
  };

  return (
    <section
      aria-label={t.termTitle}
      data-testid="terminal-drawer"
      className="fixed left-0 right-0 bottom-16 lg:bottom-0 z-30 border-t lab-surface transition-all"
    >
      {/* Collapsed / Header Strip */}
      <div className="flex items-center justify-between gap-2 px-3 sm:px-4 min-h-11">
        <button
          type="button"
          onClick={onToggle}
          aria-expanded={open}
          aria-label={open ? t.termCollapse : t.termExpand}
          data-testid="terminal-drawer-toggle"
          className="min-h-11 flex-1 min-w-0 flex items-center gap-2.5 text-left"
        >
          <Terminal className="w-4 h-4 text-accent-cyan shrink-0" />
          <span className="text-xs font-semibold text-lab-primary shrink-0">{t.termTitle}</span>
          <span
            className={`inline-flex items-center gap-1.5 text-[11px] px-2 py-0.5 rounded-full shrink-0 ${
              sseConnected ? 'badge-emerald' : 'badge-amber'
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                sseConnected ? 'bg-[#34D399]' : 'bg-[#FBBF24]'
              }`}
            />
            <span className="hidden sm:inline">
              {sseConnected ? t.termSseLive : t.termSseFallback}
            </span>
          </span>
          <span className="font-mono tabular-nums text-[11px] px-1.5 py-0.5 rounded lab-elevated text-lab-secondary shrink-0">
            {events.length}
          </span>
          {!open && latestEvent && (
            <span className="hidden md:inline text-xs font-mono text-lab-secondary truncate min-w-0">
              [{formatEventTime(latestEvent.created_at)}] {latestEvent.message}
            </span>
          )}
        </button>

        <button
          type="button"
          onClick={onToggle}
          aria-label={open ? t.termCollapse : t.termExpand}
          className="btn-surface min-h-11 min-w-11 inline-flex items-center justify-center rounded-lg shrink-0"
        >
          {open ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
        </button>
      </div>

      {/* Expanded Body */}
      {open && (
        <div className="border-t flex flex-col h-72" data-testid="terminal-drawer-body">
          <div className="p-2 sm:px-4 border-b flex flex-wrap items-center gap-2">
            <div className="relative flex-1 min-w-[160px]">
              <Search className="w-3.5 h-3.5 text-lab-muted absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder={t.termSearchPlaceholder}
                aria-label={t.termSearchPlaceholder}
                data-testid="terminal-search"
                className="w-full min-h-11 pl-8 pr-3 rounded-lg lab-elevated text-xs text-lab-primary placeholder:text-lab-muted"
              />
            </div>

            <div
              className="flex flex-wrap items-center gap-1"
              role="group"
              aria-label={t.termTitle}
            >
              {(['all', 'info', 'success', 'warn', 'error'] as LevelFilter[]).map((lvl) => (
                <button
                  key={lvl}
                  type="button"
                  onClick={() => setLevelFilter(lvl)}
                  data-testid={`terminal-filter-${lvl}`}
                  className={`min-h-11 min-w-11 px-2.5 rounded-lg text-xs font-medium transition-colors ${
                    levelFilter === lvl
                      ? 'btn-primary-cyan'
                      : 'btn-surface text-lab-secondary'
                  }`}
                >
                  {levelLabels[lvl]}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-1.5 ml-auto">
              <button
                type="button"
                onClick={() => setPaused((p) => !p)}
                aria-label={paused ? t.termResumeScroll : t.termPauseScroll}
                aria-pressed={paused}
                data-testid="terminal-pause-btn"
                className="btn-surface min-h-11 min-w-11 px-3 rounded-lg text-xs inline-flex items-center justify-center gap-1.5"
              >
                {paused ? (
                  <Play className="w-3.5 h-3.5 text-accent-emerald" />
                ) : (
                  <Pause className="w-3.5 h-3.5 text-accent-amber" />
                )}
                <span className="hidden sm:inline">
                  {paused ? t.termResumeScroll : t.termPauseScroll}
                </span>
              </button>
              <button
                type="button"
                onClick={handleCopy}
                aria-label={t.termCopyBtn}
                data-testid="terminal-copy-btn"
                className="btn-surface min-h-11 min-w-11 px-2.5 rounded-lg text-xs inline-flex items-center justify-center gap-1.5"
              >
                <Copy className="w-3.5 h-3.5" />
                <span className="hidden md:inline">{t.termCopyBtn}</span>
              </button>
              <button
                type="button"
                onClick={handleDownload}
                aria-label={t.termDownloadBtn}
                data-testid="terminal-download-btn"
                className="btn-surface min-h-11 min-w-11 px-2.5 rounded-lg text-xs inline-flex items-center justify-center gap-1.5"
              >
                <Download className="w-3.5 h-3.5" />
                <span className="hidden md:inline">{t.termDownloadBtn}</span>
              </button>
            </div>
          </div>

          <div
            ref={scrollRef}
            className="flex-1 overflow-y-auto p-3 sm:px-4 font-mono text-xs space-y-1.5 lab-canvas"
          >
            {filtered.length === 0 ? (
              <div className="py-8 text-center text-lab-secondary">{t.termEmpty}</div>
            ) : (
              filtered.map((ev) => {
                const badgeTone =
                  ev.level === 'error'
                    ? 'text-accent-rose'
                    : ev.level === 'warn'
                      ? 'text-accent-amber'
                      : ev.level === 'success'
                        ? 'text-accent-emerald'
                        : 'text-accent-cyan';
                const stableKey = `${ev.id}-${ev.created_at}-${ev.type}-${ev.message.slice(0, 24)}`;
                return (
                  <div
                    key={stableKey}
                    className="flex flex-col sm:flex-row sm:items-start gap-0.5 sm:gap-2 leading-relaxed min-w-0"
                  >
                    <div className="flex items-center gap-2 shrink-0">
                      <span className="tabular-nums text-lab-muted">
                        {formatEventTime(ev.created_at)}
                      </span>
                      <span className={`uppercase font-semibold ${badgeTone}`}>
                        {levelLabels[ev.level] ?? ev.level}
                      </span>
                      <span className="text-lab-secondary break-anywhere">[{ev.type}]</span>
                    </div>
                    <span className="text-lab-primary min-w-0 flex-1 break-anywhere">
                      {ev.message}
                    </span>
                  </div>
                );
              })
            )}
          </div>
        </div>
      )}
    </section>
  );
};
