import React, { useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  Activity,
  BarChart3,
  Cpu,
  GraduationCap,
  Languages,
  ListOrdered,
  OctagonAlert,
  Rocket,
  Search,
  SunMoon,
  Terminal,
  X,
} from 'lucide-react';
import type { TranslationDict } from '../i18n';
import type { AcceleratorId, RoutePath } from '../types';
import {
  isTopmostModalLayer,
  pushModalLayer,
  removeModalLayer,
  trapTabWithin,
} from './modalStack';

export interface CommandAction {
  id: string;
  group: string;
  label: string;
  keywords: string;
  danger?: boolean;
  icon: React.ReactNode;
  onSelect: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  t: TranslationDict;
  canAllocateGpu: boolean;
  onNavigate: (path: RoutePath) => void;
  onOpenStartGpu: (gpu: AcceleratorId) => void;
  onOpenEmergencyStop: () => void;
  onRefreshState: () => void;
  onRunNvidiaSmi: () => void;
  onToggleTheme: () => void;
  onToggleLang: () => void;
  onToggleTerminal: () => void;
  onDeployToolQuick: (recipeId: string) => void;
}

export const CommandPalette: React.FC<CommandPaletteProps> = ({
  open,
  onClose,
  t,
  canAllocateGpu,
  onNavigate,
  onOpenStartGpu,
  onOpenEmergencyStop,
  onRefreshState,
  onRunNvidiaSmi,
  onToggleTheme,
  onToggleLang,
  onToggleTerminal,
  onDeployToolQuick,
}) => {
  const layerId = useId();
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const optionRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  const actions = useMemo<CommandAction[]>(() => {
    const base: CommandAction[] = [
      {
        id: 'nav-cockpit',
        group: t.cmdGroupNav,
        label: t.navCockpit,
        keywords: 'cockpit gpu home overview 驾驶舱 首页 算力',
        icon: <Cpu className="w-4 h-4 text-accent-cyan" />,
        onSelect: () => onNavigate('/'),
      },
      {
        id: 'nav-tools',
        group: t.cmdGroupNav,
        label: t.navTools,
        keywords: 'tools launchpad recipes llama comfyui webui marimo 工具 发射台',
        icon: <Rocket className="w-4 h-4 text-accent-cyan" />,
        onSelect: () => onNavigate('/tools'),
      },
      {
        id: 'nav-queue',
        group: t.cmdGroupNav,
        label: t.navQueue,
        keywords: 'queue batch jobs overnight scheduler 队列 批处理 夜训',
        icon: <ListOrdered className="w-4 h-4 text-accent-cyan" />,
        onSelect: () => onNavigate('/queue'),
      },
      {
        id: 'nav-learn',
        group: t.cmdGroupNav,
        label: t.navLearn,
        keywords: 'learn lora vram quantization diffusion dataset jsonl 0cu 学习 数据集 显存',
        icon: <GraduationCap className="w-4 h-4 text-accent-emerald" />,
        onSelect: () => onNavigate('/learn'),
      },
      {
        id: 'nav-analytics',
        group: t.cmdGroupNav,
        label: t.navAnalytics,
        keywords: 'analytics ledger csv json export settings budget cap 账本 设置 导出',
        icon: <BarChart3 className="w-4 h-4 text-accent-cyan" />,
        onSelect: () => onNavigate('/analytics'),
      },
    ];

    if (canAllocateGpu) {
      base.push(
        {
          id: 'gpu-start-l4',
          group: t.cmdGroupGpu,
          label: `${t.gpuStartBtn}: NVIDIA L4 (24GB · 1.60 CU/hr)`,
          keywords: 'start allocate gpu l4 balanced 启动 分配',
          icon: <Cpu className="w-4 h-4 text-accent-emerald" />,
          onSelect: () => {
            onNavigate('/');
            onOpenStartGpu('L4');
          },
        },
        {
          id: 'gpu-start-g4',
          group: t.cmdGroupGpu,
          label: `${t.gpuStartBtn}: RTX PRO 6000 G4 (96GB · 10.00 CU/hr)`,
          keywords: 'start allocate gpu g4 96gb flagship 启动 大显存',
          icon: <Cpu className="w-4 h-4 text-accent-cyan" />,
          onSelect: () => {
            onNavigate('/');
            onOpenStartGpu('G4');
          },
        }
      );
    }

    base.push(
      {
        id: 'gpu-smi',
        group: t.cmdGroupGpu,
        label: t.actionNvidiaSmi,
        keywords: 'nvidia-smi snapshot telemetry vram 快照 显存 诊断',
        icon: <Activity className="w-4 h-4 text-accent-cyan" />,
        onSelect: onRunNvidiaSmi,
      },
      {
        id: 'gpu-refresh',
        group: t.cmdGroupGpu,
        label: t.refreshBtn,
        keywords: 'refresh sync cu balance 刷新 同步',
        icon: <Activity className="w-4 h-4 text-accent-emerald" />,
        onSelect: onRefreshState,
      },
      {
        id: 'gpu-emergency-stop',
        group: t.cmdGroupGpu,
        label: t.emergencyStopBtn,
        keywords: 'emergency stop all kill halt 紧急全停 停止',
        danger: true,
        icon: <OctagonAlert className="w-4 h-4 text-accent-rose" />,
        onSelect: onOpenEmergencyStop,
      },
      {
        id: 'tool-llama',
        group: t.cmdGroupTools,
        label: `${t.toolDeployBtn}: LLaMA-Factory`,
        keywords: 'deploy llama factory finetune qlora 部署 微调',
        icon: <Rocket className="w-4 h-4 text-accent-amber" />,
        onSelect: () => {
          onNavigate('/tools');
          onDeployToolQuick('llama');
        },
      },
      {
        id: 'tool-comfy',
        group: t.cmdGroupTools,
        label: `${t.toolDeployBtn}: ComfyUI`,
        keywords: 'deploy comfyui video diffusion 部署 视频',
        icon: <Rocket className="w-4 h-4 text-accent-cyan" />,
        onSelect: () => {
          onNavigate('/tools');
          onDeployToolQuick('comfy');
        },
      },
      {
        id: 'pref-theme',
        group: t.cmdGroupPrefs,
        label: t.toggleThemeLabel,
        keywords: 'theme dark light mode 主题 暗色 亮色',
        icon: <SunMoon className="w-4 h-4 text-accent-amber" />,
        onSelect: onToggleTheme,
      },
      {
        id: 'pref-lang',
        group: t.cmdGroupPrefs,
        label: `${t.toggleLangLabel} (ZH / EN)`,
        keywords: 'language english chinese zh en 语言 中文 英文',
        icon: <Languages className="w-4 h-4 text-accent-cyan" />,
        onSelect: onToggleLang,
      },
      {
        id: 'pref-terminal',
        group: t.cmdGroupPrefs,
        label: t.termTitle,
        keywords: 'terminal logs sse events drawer 终端 日志 事件',
        icon: <Terminal className="w-4 h-4 text-accent-emerald" />,
        onSelect: onToggleTerminal,
      }
    );
    return base;
  }, [
    t,
    canAllocateGpu,
    onNavigate,
    onOpenStartGpu,
    onRunNvidiaSmi,
    onRefreshState,
    onOpenEmergencyStop,
    onDeployToolQuick,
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
        a.group.toLowerCase().includes(q) ||
        a.keywords.toLowerCase().includes(q)
    );
  }, [actions, query]);

  const activeIndexRef = useRef(activeIndex);
  activeIndexRef.current = activeIndex;
  const filteredRef = useRef(filtered);
  filteredRef.current = filtered;
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  const runAction = (action: CommandAction | undefined) => {
    if (!action) return;
    onCloseRef.current();
    window.setTimeout(() => action.onSelect(), 0);
  };

  useEffect(() => {
    setActiveIndex(0);
  }, [query, open]);

  useEffect(() => {
    if (!open) return;
    const el = optionRefs.current[activeIndex];
    if (el && typeof el.scrollIntoView === 'function') {
      el.scrollIntoView({ block: 'nearest' });
    }
  }, [activeIndex, open]);

  useEffect(() => {
    if (!open) return;

    previousFocusRef.current =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    pushModalLayer(layerId);

    setQuery('');
    inputRef.current?.focus();
    const timer = window.setTimeout(() => {
      if (isTopmostModalLayer(layerId)) {
        inputRef.current?.focus();
      }
    }, 0);

    const handleGlobalKey = (e: KeyboardEvent) => {
      if (!isTopmostModalLayer(layerId)) return;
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
        return;
      }

      if (e.key === 'ArrowDown') {
        const list = filteredRef.current;
        if (list.length > 0) {
          e.preventDefault();
          const nextIdx = (activeIndexRef.current + 1) % list.length;
          setActiveIndex(nextIdx);
          if (document.activeElement !== inputRef.current) {
            optionRefs.current[nextIdx]?.focus();
          }
        }
      } else if (e.key === 'ArrowUp') {
        const list = filteredRef.current;
        if (list.length > 0) {
          e.preventDefault();
          const prevIdx = (activeIndexRef.current - 1 + list.length) % list.length;
          setActiveIndex(prevIdx);
          if (document.activeElement !== inputRef.current) {
            optionRefs.current[prevIdx]?.focus();
          }
        }
      } else if (e.key === 'Enter') {
        // Only intercept Enter when focus is inside the search input;
        // focused option buttons and the close button fire their own native onClick!
        if (document.activeElement !== inputRef.current) {
          return;
        }
        const list = filteredRef.current;
        const picked = list[activeIndexRef.current];
        if (picked) {
          e.preventDefault();
          runAction(picked);
        }
      }
    };

    window.addEventListener('keydown', handleGlobalKey, true);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener('keydown', handleGlobalKey, true);
      removeModalLayer(layerId);
      const prev = previousFocusRef.current;
      if (prev && document.contains(prev)) {
        window.setTimeout(() => prev.focus(), 0);
      }
    };
  }, [open, layerId]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-[60] flex items-start justify-center pt-14 sm:pt-24 px-3 bg-black/70 backdrop-blur-xs"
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
        aria-label={t.cmdPaletteBtn}
        tabIndex={-1}
        data-testid="command-palette"
        className="lab-surface w-full max-w-xl rounded-xl overflow-hidden flex flex-col max-h-[78dvh]"
      >
        <div className="flex items-center gap-2.5 px-3.5 py-2.5 border-b">
          <Search className="w-4 h-4 text-accent-cyan shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={t.cmdSearchPlaceholder}
            aria-label={t.cmdSearchPlaceholder}
            data-testid="command-palette-input"
            className="w-full min-h-11 bg-transparent text-sm text-lab-primary placeholder:text-lab-muted focus:outline-none"
          />
          <button
            type="button"
            onClick={onClose}
            aria-label={t.closeDialogLabel}
            className="btn-surface min-h-11 min-w-11 inline-flex items-center justify-center rounded-lg shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="overflow-y-auto p-2 space-y-1 flex-1" role="listbox">
          {filtered.length === 0 ? (
            <div className="py-8 text-center text-sm text-lab-secondary">{t.cmdNoResults}</div>
          ) : (
            filtered.map((item, idx) => {
              const isSelected = idx === activeIndex;
              return (
                <button
                  key={item.id}
                  ref={(el) => {
                    optionRefs.current[idx] = el;
                  }}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  data-testid={`cmd-item-${item.id}`}
                  onMouseEnter={() => setActiveIndex(idx)}
                  onFocus={() => setActiveIndex(idx)}
                  onClick={() => runAction(item)}
                  className={`w-full min-h-11 px-3 py-2 rounded-lg flex items-center justify-between gap-3 text-left transition-colors ${
                    isSelected
                      ? 'badge-cyan'
                      : 'border border-transparent hover:bg-black/5 dark:hover:bg-white/5'
                  }`}
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <span className="shrink-0">{item.icon}</span>
                    <div className="min-w-0">
                      <div
                        className={`text-sm font-medium break-anywhere ${
                          item.danger ? 'text-accent-rose' : 'text-lab-primary'
                        }`}
                      >
                        {item.label}
                      </div>
                      <div className="text-[11px] text-lab-muted truncate">{item.group}</div>
                    </div>
                  </div>
                </button>
              );
            })
          )}
        </div>

        <div className="px-4 py-2 border-t text-[11px] text-lab-secondary flex items-center justify-between">
          <span>{t.cmdHintFooter}</span>
          <span className="font-mono">Ctrl+K / ⌘K</span>
        </div>
      </div>
    </div>
  );
};
