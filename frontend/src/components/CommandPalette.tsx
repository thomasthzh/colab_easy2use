import React, { useEffect, useId, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  Activity,
  BarChart3,
  Cpu,
  GraduationCap,
  Languages,
  ListOrdered,
  OctagonAlert,
  RefreshCw,
  Search,
  Shield,
  SunMoon,
  Terminal,
  Wrench,
  X,
} from 'lucide-react';
import type { AcceleratorId, Lang, RoutePath } from '../types';
import {
  isTopmostModalLayer,
  pushModalLayer,
  removeModalLayer,
  trapTabWithin,
} from './modalStack';

interface CommandAction {
  id: string;
  group: string;
  label: string;
  keywords: string;
  zeroCu: boolean;
  danger?: boolean;
  icon: React.ReactNode;
  onSelect: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  lang: Lang;
  canAllocateGpu: boolean;
  isAdmin: boolean;
  canStopAll?: boolean;
  allowedAccelerators?: string[];
  onNavigate: (path: RoutePath) => void;
  onOpenStartGpu: (gpu: AcceleratorId) => void;
  onOpenEmergencyStop: () => void;
  onRefreshState: () => void;
  onToggleTheme: () => void;
  onToggleLang: () => void;
  onToggleTerminal: () => void;
}

/**
 * Raycast-density Command Palette (z-palette: 60 > z-modal: 50 > z-toast: 45).
 * 0-CU IRON LAW:
 * - Default & search Enter NEVER allocates or starts a GPU directly!
 * - GPU entries only open the Cost Preview Confirmation Modal (still 0 CU until explicit confirm).
 */
export const CommandPalette: React.FC<CommandPaletteProps> = ({
  open,
  onClose,
  lang,
  canAllocateGpu,
  isAdmin,
  canStopAll = false,
  allowedAccelerators,
  onNavigate,
  onOpenStartGpu,
  onOpenEmergencyStop,
  onRefreshState,
  onToggleTheme,
  onToggleLang,
  onToggleTerminal,
}) => {
  const layerId = useId();
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const optionRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  const isZh = lang === 'zh';

  const actions = useMemo<CommandAction[]>(() => {
    const navGroup = isZh ? '视图导航 (0 CU)' : 'Navigation (0 CU)';
    const prefGroup = isZh ? '界面与工具 (0 CU)' : 'Interface & Diagnostics (0 CU)';
    const gpuGroup = isZh ? '算力预览与急停' : 'Compute Preview & Safety';

    const list: CommandAction[] = [
      {
        id: 'nav-cockpit',
        group: navGroup,
        label: isZh ? '前往算力驾驶舱' : 'Go to Cockpit',
        keywords: 'cockpit home overview gpu 驾驶舱 首页',
        zeroCu: true,
        icon: <Cpu className="w-4 h-4 text-lab-secondary" />,
        onSelect: () => onNavigate('/'),
      },
      {
        id: 'nav-learn',
        group: navGroup,
        label: isZh ? '前往 0-CU 学院 (4 实验室)' : 'Go to 0-CU Learning Studio',
        keywords: 'learn lora vram diffusion dataset 学院 实验室 学习',
        zeroCu: true,
        icon: <GraduationCap className="w-4 h-4 text-sig-sim" />,
        onSelect: () => onNavigate('/learn'),
      },
      {
        id: 'nav-tools',
        group: navGroup,
        label: isZh ? '前往工具工作区' : 'Go to Workspace Tools',
        keywords: 'tools llama comfyui marimo webui 工具',
        zeroCu: true,
        icon: <Wrench className="w-4 h-4 text-lab-secondary" />,
        onSelect: () => onNavigate('/tools'),
      },
      {
        id: 'nav-queue',
        group: navGroup,
        label: isZh ? '前往批处理队列' : 'Go to Batch Queue',
        keywords: 'queue batch jobs scheduler 队列 批处理',
        zeroCu: true,
        icon: <ListOrdered className="w-4 h-4 text-lab-secondary" />,
        onSelect: () => onNavigate('/queue'),
      },
      {
        id: 'nav-analytics',
        group: navGroup,
        label: isZh ? '前往账本与设置' : 'Go to Ledger & Settings',
        keywords: 'analytics ledger settings quota 账本 设置 配额',
        zeroCu: true,
        icon: <BarChart3 className="w-4 h-4 text-lab-secondary" />,
        onSelect: () => onNavigate('/analytics'),
      },
    ];

    if (isAdmin) {
      list.push({
        id: 'nav-admin',
        group: navGroup,
        label: isZh ? '前往算力管控控制台' : 'Go to Admin Fleet Console',
        keywords: 'admin fleet quotas approvals 管理 算力管控 审批',
        zeroCu: true,
        icon: <Shield className="w-4 h-4 text-sig-notice" />,
        onSelect: () => onNavigate('/admin'),
      });
    }

    list.push(
      {
        id: 'pref-refresh',
        group: prefGroup,
        label: isZh ? '立即同步遥测状态' : 'Sync Telemetry Now',
        keywords: 'refresh sync telemetry 刷新 同步',
        zeroCu: true,
        icon: <RefreshCw className="w-4 h-4 text-lab-secondary" />,
        onSelect: () => onRefreshState(),
      },
      {
        id: 'pref-terminal',
        group: prefGroup,
        label: isZh ? '切换事件日志抽屉' : 'Toggle Event Log Drawer',
        keywords: 'terminal sse logs drawer 日志 终端',
        zeroCu: true,
        icon: <Terminal className="w-4 h-4 text-lab-secondary" />,
        onSelect: () => onToggleTerminal(),
      },
      {
        id: 'pref-theme',
        group: prefGroup,
        label: isZh ? '切换深色 / 浅色主题' : 'Toggle Dark / Light Theme',
        keywords: 'theme dark light 主题 深色 浅色',
        zeroCu: true,
        icon: <SunMoon className="w-4 h-4 text-lab-secondary" />,
        onSelect: () => onToggleTheme(),
      },
      {
        id: 'pref-lang',
        group: prefGroup,
        label: isZh ? '切换语言 (中文 / EN)' : 'Switch Language (ZH / EN)',
        keywords: 'lang language chinese english 语言 中英文',
        zeroCu: true,
        icon: <Languages className="w-4 h-4 text-lab-secondary" />,
        onSelect: () => onToggleLang(),
      }
    );

    if (canAllocateGpu) {
      const allowedSet = allowedAccelerators?.length ? new Set(allowedAccelerators.map((g) => g.toUpperCase())) : null;
      for (const gpu of ['T4', 'L4', 'A100', 'G4', 'H100'] as AcceleratorId[]) {
        if (allowedSet && !allowedSet.has(gpu)) continue;
        list.push({
          id: `preview-gpu-${gpu.toLowerCase()}`,
          group: gpuGroup,
          label: isZh
            ? `打开 ${gpu} 费用预览收据（不自动扣费）`
            : `Open ${gpu} Cost Receipt Preview (0 CU)`,
          keywords: `preview quote start gpu ${gpu.toLowerCase()} 预览 费用 启动`,
          zeroCu: true,
          icon: <Activity className="w-4 h-4 text-sig-active" />,
          onSelect: () => onOpenStartGpu(gpu),
        });
      }
    }

    if (canStopAll) {
      list.push({
        id: 'safety-stop-all',
        group: gpuGroup,
        label: isZh ? '打开紧急全停确认窗' : 'Open Emergency Stop All Dialog',
        keywords: 'stop emergency kill 紧急 停止 全停',
        zeroCu: true,
        danger: true,
        icon: <OctagonAlert className="w-4 h-4 text-sig-danger" />,
        onSelect: () => onOpenEmergencyStop(),
      });
    }

    return list;
  }, [
    isZh,
    isAdmin,
    canAllocateGpu,
    canStopAll,
    allowedAccelerators,
    onNavigate,
    onOpenStartGpu,
    onOpenEmergencyStop,
    onRefreshState,
    onToggleTheme,
    onToggleLang,
    onToggleTerminal,
  ]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return actions;
    return actions.filter(
      (a) =>
        a.label.toLowerCase().includes(q) ||
        a.keywords.toLowerCase().includes(q) ||
        a.group.toLowerCase().includes(q)
    );
  }, [actions, query]);

  useEffect(() => {
    setActiveIndex(0);
  }, [query, open]);

  useEffect(() => {
    if (open) {
      optionRefs.current[activeIndex]?.scrollIntoView({ block: 'nearest' });
    }
  }, [activeIndex, open]);

  useEffect(() => {
    if (!open) {
      setQuery('');
      return;
    }
    previousFocusRef.current =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    pushModalLayer(layerId);

    const rafId = window.requestAnimationFrame(() => {
      inputRef.current?.focus();
    });

    const handleKeyDown = (e: KeyboardEvent) => {
      if (!isTopmostModalLayer(layerId)) return;
      if (e.isComposing || e.keyCode === 229) return;
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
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
      window.removeEventListener('keydown', handleKeyDown, true);
      removeModalLayer(layerId);
      const prev = previousFocusRef.current;
      if (prev && document.contains(prev)) {
        window.requestAnimationFrame(() => prev.focus());
      }
    };
  }, [open, layerId]);

  if (!open || typeof document === 'undefined') return null;

  const execute = (action: CommandAction) => {
    onClose();
    action.onSelect();
  };

  return createPortal(
    <div
      style={{ zIndex: 'var(--z-palette, 60)' }}
      className="fixed inset-0 flex items-start justify-center pt-16 sm:pt-24 px-3 bg-black/75"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget && isTopmostModalLayer(layerId)) {
          onClose();
        }
      }}
      data-testid="command-palette-backdrop"
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label={isZh ? '命令面板' : 'Command Palette'}
        data-testid="command-palette"
        className="lab-panel w-full max-w-xl overflow-hidden flex flex-col"
        style={{
          borderRadius: 'var(--radius-modal, 12px)',
          maxHeight: 'min(72dvh, calc(var(--vv-h, 100dvh) - 96px))',
        }}
      >
        <div
          className="flex items-center gap-2.5 px-3.5 py-2.5"
          style={{ borderBottom: '1px solid var(--border-subtle)' }}
        >
          <Search className="w-4 h-4 text-lab-muted shrink-0" />
          <input
            ref={inputRef}
            type="text"
            role="combobox"
            aria-expanded="true"
            aria-controls={`${layerId}-listbox`}
            aria-activedescendant={filtered[activeIndex] ? `${layerId}-opt-${filtered[activeIndex]!.id}` : undefined}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.nativeEvent.isComposing || e.keyCode === 229) return;
              if (e.key === 'ArrowDown') {
                e.preventDefault();
                setActiveIndex((prev) =>
                  filtered.length === 0 ? 0 : (prev + 1) % filtered.length
                );
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setActiveIndex((prev) =>
                  filtered.length === 0 ? 0 : (prev - 1 + filtered.length) % filtered.length
                );
              } else if (e.key === 'Enter' && filtered[activeIndex]) {
                e.preventDefault();
                execute(filtered[activeIndex]!);
              }
            }}
            placeholder={
              isZh
                ? '搜索页面导航、主题切换或费用预览（回车绝不直接扣费）...'
                : 'Search navigation, settings, or cost preview (Enter never bills)...'
            }
            data-testid="command-palette-input"
            className="flex-1 min-w-0 bg-transparent text-sm text-lab-primary placeholder:text-lab-muted min-h-10"
          />
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="lab-btn lab-btn-ghost min-h-10 min-w-10 p-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div id={`${layerId}-listbox`} className="overflow-y-auto p-2 space-y-1 flex-1" role="listbox">
          {filtered.length === 0 ? (
            <div className="px-3 py-8 text-center text-xs text-lab-muted">
              {isZh ? '未找到匹配命令' : 'No matching commands'}
            </div>
          ) : (
            filtered.map((item, idx) => {
              const selected = idx === activeIndex;
              return (
                <button
                  key={item.id}
                  id={`${layerId}-opt-${item.id}`}
                  ref={(el) => {
                    optionRefs.current[idx] = el;
                  }}
                  type="button"
                  role="option"
                  aria-selected={selected}
                  data-testid={`cmd-${item.id}`}
                  onMouseEnter={() => setActiveIndex(idx)}
                  onClick={() => execute(item)}
                  className="w-full min-h-11 px-3 py-2 rounded-md flex items-center justify-between gap-3 text-left text-sm"
                  style={{
                    backgroundColor: selected ? 'var(--bg-elevated)' : 'transparent',
                    color: item.danger ? 'var(--sig-danger)' : 'var(--text-primary)',
                  }}
                >
                  <span className="flex items-center gap-2.5 min-w-0">
                    {item.icon}
                    <span className="truncate">{item.label}</span>
                  </span>
                  <span className="text-xs text-lab-muted shrink-0">{item.group}</span>
                </button>
              );
            })
          )}
        </div>

        <div
          className="px-3.5 py-2 flex items-center justify-between text-xs text-lab-muted"
          style={{
            borderTop: '1px solid var(--border-subtle)',
            backgroundColor: 'var(--bg-elevated)',
          }}
        >
          <span>{isZh ? '↑↓ 选择 · Enter 执行 · Esc 关闭' : '↑↓ Move · Enter Run · Esc Close'}</span>
          <span className="lab-mono">0 CU</span>
        </div>
      </div>
    </div>,
    document.body
  );
};

export default CommandPalette;
