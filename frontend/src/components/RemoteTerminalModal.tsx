import React, { useCallback, useEffect, useRef, useState } from 'react';
import { RefreshCw, Terminal } from 'lucide-react';
import { buildTerminalWsUrl } from '../api/sessionOps';
import type { Lang, SessionRecord } from '../types';
import { Modal } from './Modal';

interface RemoteTerminalModalProps {
  open: boolean;
  session: SessionRecord | null;
  lang: Lang;
  onClose: () => void;
}

interface AnsiStyle {
  fg?: string;
  bg?: string;
  bold?: boolean;
  dim?: boolean;
  italic?: boolean;
  underline?: boolean;
  inverse?: boolean;
}

interface AnsiSpan {
  text: string;
  style: AnsiStyle;
}

const ANSI_BASE_COLORS = [
  '#1f2328', '#d1242f', '#1a7f37', '#9a6700',
  '#0969da', '#8250df', '#1b7c83', '#d0d7de',
];
const ANSI_BRIGHT_COLORS = [
  '#6e7781', '#ff7b72', '#3fb950', '#d29922',
  '#58a6ff', '#bc8cff', '#39c5cf', '#f0f6fc',
];

const MAX_LINES = 400;
const ESC = String.fromCharCode(0x1b);
const BEL = String.fromCharCode(0x07);
// Match CSI (SGR or other) or OSC sequences without embedding raw control literals in source lint issues
const ANSI_SEQ_RE = new RegExp(
  `${ESC}\\][^${BEL}${ESC}]*(?:${BEL}|${ESC}\\\\)|${ESC}\\[[0-9;?]*[ -/]*[@-~]`,
  'g'
);

function ansi256ToCss(code: number): string | undefined {
  if (code < 0 || code > 255) return undefined;
  if (code < 8) return ANSI_BASE_COLORS[code];
  if (code < 16) return ANSI_BRIGHT_COLORS[code - 8];
  if (code < 232) {
    const idx = code - 16;
    const r = Math.floor(idx / 36);
    const g = Math.floor((idx % 36) / 6);
    const b = idx % 6;
    const map = [0, 95, 135, 175, 215, 255];
    return `rgb(${map[r] ?? 0},${map[g] ?? 0},${map[b] ?? 0})`;
  }
  const gray = 8 + (code - 232) * 10;
  return `rgb(${gray},${gray},${gray})`;
}

function applySgr(prev: AnsiStyle, rawParams: string): AnsiStyle {
  const parts = rawParams === '' ? [0] : rawParams.split(';').map((p) => Number(p || 0));
  const next: AnsiStyle = { ...prev };
  for (let i = 0; i < parts.length; i += 1) {
    const code = parts[i] ?? 0;
    if (code === 0) return {};
    if (code === 1) next.bold = true;
    else if (code === 2) next.dim = true;
    else if (code === 3) next.italic = true;
    else if (code === 4) next.underline = true;
    else if (code === 7) next.inverse = true;
    else if (code === 22) { next.bold = false; next.dim = false; }
    else if (code === 23) next.italic = false;
    else if (code === 24) next.underline = false;
    else if (code === 27) next.inverse = false;
    else if (code === 39) delete next.fg;
    else if (code === 49) delete next.bg;
    else if (code >= 30 && code <= 37) next.fg = ANSI_BASE_COLORS[code - 30];
    else if (code >= 90 && code <= 97) next.fg = ANSI_BRIGHT_COLORS[code - 90];
    else if (code >= 40 && code <= 47) next.bg = ANSI_BASE_COLORS[code - 40];
    else if (code >= 100 && code <= 107) next.bg = ANSI_BRIGHT_COLORS[code - 100];
    else if (code === 38 || code === 48) {
      const mode = parts[i + 1];
      const key = code === 38 ? 'fg' : 'bg';
      if (mode === 5 && i + 2 < parts.length) {
        const c = ansi256ToCss(parts[i + 2] ?? 0);
        if (c) next[key] = c;
        i += 2;
      } else if (mode === 2 && i + 4 < parts.length) {
        const r = parts[i + 2] ?? 0;
        const g = parts[i + 3] ?? 0;
        const b = parts[i + 4] ?? 0;
        next[key] = `rgb(${r},${g},${b})`;
        i += 4;
      }
    }
  }
  return next;
}

function sameStyle(a: AnsiStyle, b: AnsiStyle): boolean {
  return (
    a.fg === b.fg &&
    a.bg === b.bg &&
    Boolean(a.bold) === Boolean(b.bold) &&
    Boolean(a.dim) === Boolean(b.dim) &&
    Boolean(a.italic) === Boolean(b.italic) &&
    Boolean(a.underline) === Boolean(b.underline) &&
    Boolean(a.inverse) === Boolean(b.inverse)
  );
}

function appendChunkToBuffer(
  prevLines: AnsiSpan[][],
  prevStyle: AnsiStyle,
  chunk: string
): { lines: AnsiSpan[][]; style: AnsiStyle } {
  const lines: AnsiSpan[][] = prevLines.length > 0 ? [...prevLines] : [[]];
  let curLine: AnsiSpan[] = [...(lines[lines.length - 1] ?? [])];
  lines[lines.length - 1] = curLine;
  let style = prevStyle;

  const pushText = (text: string) => {
    if (!text) return;
    let buf = '';
    const flush = () => {
      if (!buf) return;
      const last = curLine[curLine.length - 1];
      if (last && sameStyle(last.style, style)) {
        curLine[curLine.length - 1] = { text: last.text + buf, style };
      } else {
        curLine.push({ text: buf, style });
      }
      buf = '';
    };

    for (let i = 0; i < text.length; i += 1) {
      const ch = text[i]!;
      if (ch === '\r') {
        flush();
        if (text[i + 1] === '\n') {
          i += 1;
          curLine = [];
          lines.push(curLine);
        } else {
          curLine = [];
          lines[lines.length - 1] = curLine;
        }
      } else if (ch === '\n') {
        flush();
        curLine = [];
        lines.push(curLine);
      } else if (ch === '\b') {
        flush();
        const last = curLine[curLine.length - 1];
        if (last) {
          if (last.text.length <= 1) curLine.pop();
          else curLine[curLine.length - 1] = { text: last.text.slice(0, -1), style: last.style };
        }
      } else {
        buf += ch;
      }
    }
    flush();
  };

  let lastIdx = 0;
  ANSI_SEQ_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = ANSI_SEQ_RE.exec(chunk)) !== null) {
    if (match.index > lastIdx) {
      pushText(chunk.slice(lastIdx, match.index));
    }
    const seq = match[0];
    if (seq.startsWith(`${ESC}[`) && seq.endsWith('m')) {
      style = applySgr(style, seq.slice(2, -1));
    }
    lastIdx = match.index + seq.length;
  }
  if (lastIdx < chunk.length) {
    pushText(chunk.slice(lastIdx));
  }

  const trimmed = lines.length > MAX_LINES ? lines.slice(lines.length - MAX_LINES) : lines;
  return { lines: trimmed, style };
}

type ConnState = 'connecting' | 'connected' | 'closed' | 'error';

export const RemoteTerminalModal: React.FC<RemoteTerminalModalProps> = ({
  open,
  session,
  lang,
  onClose,
}) => {
  const isZh = lang === 'zh';
  const [connState, setConnState] = useState<ConnState>('connecting');
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const [lines, setLines] = useState<AnsiSpan[][]>([[]]);
  const [cmd, setCmd] = useState('');
  const [connectTick, setConnectTick] = useState(0);

  const styleRef = useRef<AnsiStyle>({});
  const wsRef = useRef<WebSocket | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const historyRef = useRef<string[]>([]);
  const historyIdxRef = useRef<number>(-1);
  const dimsRef = useRef<{ cols: number; rows: number }>({ cols: 100, rows: 28 });

  const appendText = useCallback((chunk: string) => {
    setLines((prev) => {
      const next = appendChunkToBuffer(prev, styleRef.current, chunk);
      styleRef.current = next.style;
      return next.lines;
    });
  }, []);

  const sendInput = useCallback((data: string) => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({ type: 'input', data }));
  }, []);

  const sendResize = useCallback((cols: number, rows: number) => {
    dimsRef.current = { cols, rows };
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({ type: 'resize', cols, rows }));
  }, []);

  const measureAndResize = useCallback(() => {
    const el = viewportRef.current;
    if (!el) return;
    const cols = Math.max(40, Math.min(220, Math.floor((el.clientWidth - 20) / 7.4)));
    const rows = Math.max(12, Math.min(60, Math.floor((el.clientHeight - 16) / 18)));
    if (cols !== dimsRef.current.cols || rows !== dimsRef.current.rows) {
      sendResize(cols, rows);
    }
  }, [sendResize]);

  useEffect(() => {
    if (!open || !session) return;
    styleRef.current = {};
    setLines([[]]);
    setConnState('connecting');
    setStatusNote(null);

    const url = buildTerminalWsUrl(session.id, dimsRef.current.cols, dimsRef.current.rows);
    const ws = new WebSocket(url);
    wsRef.current = ws;

    ws.onopen = () => {
      setConnState('connected');
      setStatusNote(null);
      measureAndResize();
      ws.send(JSON.stringify({ type: 'resize', ...dimsRef.current }));
    };

    ws.onmessage = (ev) => {
      const raw = typeof ev.data === 'string' ? ev.data : '';
      if (!raw) return;
      if (raw.startsWith('{')) {
        try {
          const msg = JSON.parse(raw) as Record<string, unknown>;
          const t = String(msg.type ?? '');
          if (t === 'output' && typeof msg.data === 'string') {
            appendText(msg.data);
            return;
          }
          if (t === 'status') {
            const st = String(msg.state ?? msg.status ?? '').toLowerCase();
            const note =
              typeof msg.message === 'string' && msg.message.trim()
                ? msg.message
                : typeof msg.reason === 'string' && msg.reason.trim()
                  ? msg.reason
                  : null;
            if (st === 'connected') {
              setConnState('connected');
              setStatusNote(note);
            } else if (st === 'error') {
              setConnState('error');
              setStatusNote(note ?? (isZh ? '终端连接错误' : 'Terminal connection error'));
            } else if (st === 'disconnected' || st === 'closed') {
              setConnState('closed');
              if (note) setStatusNote(note);
            } else if (note) {
              setStatusNote(note);
            }
            return;
          }
          if (t === 'error') {
            const errMsg = String(msg.message ?? 'Terminal error');
            setStatusNote(errMsg);
            appendText(`\r\n${ESC}[31m[error] ${errMsg}${ESC}[0m\r\n`);
            return;
          }
          if (t === 'exit') {
            const code = msg.code ?? msg.exit_code ?? 0;
            appendText(`\r\n${ESC}[33m[process exited: ${String(code)}]${ESC}[0m\r\n`);
            setConnState('closed');
            return;
          }
          if (t === 'pong') return;
        } catch {
          // Not JSON control frame; render as raw terminal stream
        }
      }
      appendText(raw);
    };

    ws.onerror = () => {
      setConnState('error');
      setStatusNote(isZh ? 'WebSocket 连接失败' : 'WebSocket connection error');
    };

    ws.onclose = (ev) => {
      setConnState((cur) => (cur === 'error' ? cur : 'closed'));
      if (ev.reason) setStatusNote(ev.reason);
    };

    return () => {
      wsRef.current = null;
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        ws.close(1000, 'modal closed');
      }
    };
  }, [open, session, connectTick, appendText, measureAndResize, isZh]);

  useEffect(() => {
    const el = viewportRef.current;
    if (!el || !open) return;
    el.scrollTop = el.scrollHeight;
  }, [lines, open]);

  useEffect(() => {
    if (!open) return;
    const el = viewportRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => measureAndResize());
    ro.observe(el);
    return () => ro.disconnect();
  }, [open, measureAndResize]);

  const handleSubmitCmd = (e: React.FormEvent) => {
    e.preventDefault();
    if (cmd.trim()) {
      historyRef.current = [...historyRef.current.slice(-49), cmd];
    }
    historyIdxRef.current = -1;
    sendInput(`${cmd}\r`);
    setCmd('');
  };

  const handleCmdKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    const hist = historyRef.current;
    if (e.key === 'ArrowUp' && hist.length > 0) {
      e.preventDefault();
      const nextIdx =
        historyIdxRef.current < 0 ? hist.length - 1 : Math.max(0, historyIdxRef.current - 1);
      historyIdxRef.current = nextIdx;
      setCmd(hist[nextIdx] ?? '');
    } else if (e.key === 'ArrowDown' && historyIdxRef.current >= 0) {
      e.preventDefault();
      const nextIdx = historyIdxRef.current + 1;
      if (nextIdx >= hist.length) {
        historyIdxRef.current = -1;
        setCmd('');
      } else {
        historyIdxRef.current = nextIdx;
        setCmd(hist[nextIdx] ?? '');
      }
    }
  };

  const handleTermKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (connState !== 'connected') return;
    if (e.ctrlKey && e.key.toLowerCase() === 'c') {
      e.preventDefault();
      sendInput('\x03');
    } else if (e.ctrlKey && e.key.toLowerCase() === 'd') {
      e.preventDefault();
      sendInput('\x04');
    } else if (e.ctrlKey && e.key.toLowerCase() === 'l') {
      e.preventDefault();
      setLines([[]]);
    } else if (e.key === 'Enter') {
      e.preventDefault();
      sendInput('\r');
    } else if (e.key === 'Backspace') {
      e.preventDefault();
      sendInput('\x7f');
    } else if (e.key === 'Tab') {
      e.preventDefault();
      sendInput('\t');
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      sendInput(`${ESC}[A`);
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      sendInput(`${ESC}[B`);
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      sendInput(`${ESC}[C`);
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      sendInput(`${ESC}[D`);
    } else if (e.key.length === 1 && !e.metaKey && !e.ctrlKey && !e.altKey) {
      e.preventDefault();
      sendInput(e.key);
    }
  };

  const dotClass =
    connState === 'connected'
      ? 'lab-dot-live'
      : connState === 'connecting'
        ? 'lab-dot-warn lab-dot-pulse'
        : 'lab-dot-danger';

  const statusText =
    connState === 'connected'
      ? isZh ? '已连接' : 'Connected'
      : connState === 'connecting'
        ? isZh ? '连接中…' : 'Connecting…'
        : connState === 'error'
          ? isZh ? '连接错误' : 'Error'
          : isZh ? '已断开' : 'Closed';

  return (
    <Modal
      open={open && Boolean(session)}
      onClose={onClose}
      title={session ? `${isZh ? '远程终端' : 'Remote Terminal'} · ${session.accelerator} (${session.name})` : ''}
      subtitle={statusNote ?? (isZh ? '交互式 WebSocket PTY（纯 React ANSI 渲染）' : 'Interactive WebSocket PTY (pure React ANSI renderer)')}
      maxWidthClass="max-w-4xl"
      testId="remote-terminal-modal"
      closeLabel={isZh ? '关闭终端' : 'Close terminal'}
    >
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex items-center gap-2">
            <Terminal className="w-3.5 h-3.5 text-lab-secondary" />
            <span className="lab-badge lab-badge-neutral">
              <span className={`lab-dot ${dotClass}`} />
              {statusText}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              disabled={connState !== 'connected'}
              onClick={() => sendInput('\x03')}
              className="lab-btn lab-btn-secondary lab-btn-sm lab-mono"
            >
              Ctrl+C
            </button>
            <button
              type="button"
              disabled={connState !== 'connected'}
              onClick={() => sendInput('\x04')}
              className="lab-btn lab-btn-secondary lab-btn-sm lab-mono"
            >
              Ctrl+D
            </button>
            <button
              type="button"
              disabled={connState !== 'connected'}
              onClick={() => sendInput('nvidia-smi\r')}
              className="lab-btn lab-btn-secondary lab-btn-sm lab-mono"
            >
              nvidia-smi
            </button>
            <button
              type="button"
              disabled={connState !== 'connected'}
              onClick={() => sendInput('ls -la /content\r')}
              className="lab-btn lab-btn-secondary lab-btn-sm lab-mono"
            >
              ls -la /content
            </button>
            <button
              type="button"
              onClick={() => {
                styleRef.current = {};
                setLines([[]]);
              }}
              className="lab-btn lab-btn-ghost lab-btn-sm"
            >
              <span>{isZh ? '清屏' : 'Clear'}</span>
            </button>
            <button
              type="button"
              onClick={() => setConnectTick((n) => n + 1)}
              className="lab-btn lab-btn-secondary lab-btn-sm"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>{isZh ? '重连' : 'Reconnect'}</span>
            </button>
          </div>
        </div>

        <div
          ref={viewportRef}
          tabIndex={0}
          onKeyDown={handleTermKeyDown}
          aria-label={isZh ? '终端输出区域' : 'Terminal output'}
          data-testid="remote-terminal-output"
          className="rounded-[8px] p-3 overflow-y-auto overflow-x-auto lab-mono text-xs leading-[18px] focus:outline-none focus:ring-1"
          style={{
            height: '360px',
            backgroundColor: '#0d1117',
            color: '#e6edf3',
            border: '1px solid var(--border-default)',
          }}
        >
          {lines.map((spans, lineIdx) => (
            <div key={lineIdx} className="whitespace-pre-wrap break-all min-h-[18px]">
              {spans.length === 0 ? ' ' : spans.map((sp, spIdx) => {
                const st = sp.style;
                const fg = st.inverse ? st.bg ?? '#0d1117' : st.fg;
                const bg = st.inverse ? st.fg ?? '#e6edf3' : st.bg;
                return (
                  <span
                    key={spIdx}
                    style={{
                      color: fg,
                      backgroundColor: bg,
                      fontWeight: st.bold ? 700 : undefined,
                      opacity: st.dim ? 0.65 : undefined,
                      fontStyle: st.italic ? 'italic' : undefined,
                      textDecoration: st.underline ? 'underline' : undefined,
                    }}
                  >
                    {sp.text}
                  </span>
                );
              })}
            </div>
          ))}
        </div>

        <form onSubmit={handleSubmitCmd} className="flex items-center gap-2">
          <input
            type="text"
            value={cmd}
            onChange={(e) => setCmd(e.target.value)}
            onKeyDown={handleCmdKeyDown}
            disabled={connState !== 'connected'}
            placeholder={isZh ? '输入命令回车发送（支持 ↑/↓ 历史）…' : 'Type command and press Enter (Up/Down history)…'}
            data-testid="remote-terminal-input"
            className="lab-input flex-1 lab-mono text-xs min-h-10"
          />
          <button
            type="submit"
            disabled={connState !== 'connected'}
            className="lab-btn lab-btn-primary lab-btn-sm min-h-10"
          >
            <span>{isZh ? '发送' : 'Send'}</span>
          </button>
        </form>
      </div>
    </Modal>
  );
};

export default RemoteTerminalModal;
