import React from 'react';
import {
  Command,
  Languages,
  LogOut,
  Moon,
  OctagonAlert,
  RefreshCw,
  Sun,
  Terminal,
} from 'lucide-react';
import type { SseConnectionState } from '../../stores/contracts';
import type { Lang, RoutePath, ThemeMode } from '../../types';
import { BrandMark } from '../BrandMark';
import type { NavItemDef } from './ShellOverlays';

interface AppHeaderProps {
  lang: Lang;
  theme: ThemeMode;
  route: RoutePath;
  navItems: NavItemDef[];
  sseStatus: SseConnectionState;
  isStale?: boolean;
  paidStartLocked?: boolean;
  syncing?: boolean;
  hasActiveGpu?: boolean;
  mockMode?: boolean | null;
  canStopAll: boolean;
  canLogout: boolean;
  logoutBusy: boolean;
  onNavigate: (path: RoutePath) => void;
  onSyncNow?: () => void;
  onToggleTerminal: () => void;
  onOpenPalette: () => void;
  onToggleLang: () => void;
  onToggleTheme: () => void;
  onOpenEmergency: () => void;
  onLogout: () => void;
}

export const AppHeader: React.FC<AppHeaderProps> = ({
  lang,
  theme,
  route,
  navItems,
  sseStatus,
  isStale = false,
  paidStartLocked = false,
  syncing = false,
  hasActiveGpu = false,
  mockMode = false,
  canStopAll,
  canLogout,
  logoutBusy,
  onNavigate,
  onSyncNow,
  onToggleTerminal,
  onOpenPalette,
  onToggleLang,
  onToggleTheme,
  onOpenEmergency,
  onLogout,
}) => {
  const isZh = lang === 'zh';
  const sseDot =
    sseStatus === 'live'
      ? hasActiveGpu
        ? 'lab-dot-live lab-dot-pulse'
        : 'lab-dot-live'
      : sseStatus === 'suspect' || sseStatus === 'reconnecting'
        ? 'lab-dot-warn'
        : 'lab-dot-notice';
  const sseText =
    sseStatus === 'live'
      ? isZh
        ? '在线'
        : 'Live'
      : sseStatus === 'suspect'
        ? isZh
          ? '延迟'
          : 'Delayed'
        : sseStatus === 'reconnecting'
          ? isZh
            ? '重连'
            : 'Retry'
          : sseStatus === 'polling'
            ? isZh
              ? '轮询'
              : 'Poll'
            : isZh
              ? '连接'
              : 'Sync';

  return (
    <header
      data-testid="app-header"
      style={{
        height: 'var(--header-h, 52px)',
        zIndex: 'var(--z-header, 30)',
        backgroundColor: 'var(--bg-surface)',
        borderBottom: '1px solid var(--border-default)',
      }}
      className="sticky top-0 inset-x-0 px-3 sm:px-4 flex items-center justify-between gap-2"
    >
      <div className="flex items-center gap-4 min-w-0">
        <button
          type="button"
          onClick={() => onNavigate('/')}
          aria-label="colab_easy2use"
          className="flex items-center gap-2 shrink-0 min-h-11"
        >
          <BrandMark
            size={26}
            signal={hasActiveGpu && !mockMode ? 'active' : 'sim'}
            className="text-lab-primary shrink-0"
          />
          <span className="text-sm font-semibold text-lab-primary hidden sm:inline">
            colab_easy2use
          </span>
          <span
            className="hidden lg:inline-flex items-center px-1.5 py-0.5 rounded-[4px] lab-mono text-[10px] font-medium tracking-wider text-lab-muted"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              border: '1px solid var(--border-default)',
            }}
          >
            v{__APP_VERSION__}
          </span>
        </button>

        <nav aria-label="Primary navigation" className="hidden md:flex items-center gap-1">
          {navItems.map((item) => {
            const active = route === item.path;
            return (
              <button
                key={item.path}
                type="button"
                onClick={() => onNavigate(item.path)}
                aria-current={active ? 'page' : undefined}
                data-testid={`nav-${item.path === '/' ? 'cockpit' : item.path.slice(1)}`}
                className="relative lab-btn lab-btn-ghost lab-btn-sm"
                style={{
                  backgroundColor: active ? 'var(--bg-elevated)' : 'transparent',
                  color: active ? 'var(--text-primary)' : 'var(--text-secondary)',
                }}
              >
                {item.icon}
                <span>{item.label}</span>
                {typeof item.badge === 'number' && item.badge > 0 && (
                  <span
                    data-testid="header-admin-notice-badge"
                    className="lab-badge lab-badge-notice px-1.5 py-0 text-xs"
                  >
                    {item.badge}
                  </span>
                )}
                {active && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-2 bottom-0 h-[2px] rounded-full"
                    style={{ backgroundColor: 'var(--accent-primary)' }}
                  />
                )}
              </button>
            );
          })}
        </nav>
      </div>

      <div className="flex items-center gap-1.5 shrink-0">
        {(isStale || paidStartLocked) && onSyncNow && (
          <button
            type="button"
            onClick={onSyncNow}
            disabled={syncing}
            aria-label={isZh ? '数据已过期，点击立即同步状态' : 'State is stale, click to sync now'}
            title={isZh ? '状态已过期，点击立即同步' : 'State stale — click to sync now'}
            data-testid="header-stale-sync-btn"
            className="lab-btn lab-btn-sm text-xs shrink-0"
            style={{
              backgroundColor: paidStartLocked ? 'var(--sig-danger-soft)' : 'var(--sig-warn-soft)',
              border: `1px solid ${paidStartLocked ? 'var(--sig-danger)' : 'var(--sig-warn)'}`,
              color: paidStartLocked ? 'var(--ink-danger)' : 'var(--ink-warn)',
            }}
          >
            <RefreshCw className={`w-3.5 h-3.5 ${syncing ? 'animate-spin' : ''}`} aria-hidden="true" />
            <span className="hidden sm:inline">
              {paidStartLocked
                ? isZh
                  ? '已锁定·同步'
                  : 'Locked · Sync'
                : isZh
                  ? '已过期·同步'
                  : 'Stale · Sync'}
            </span>
          </button>
        )}

        <button
          type="button"
          onClick={onToggleTerminal}
          aria-label={isZh ? `事件日志流：${sseText}` : `Event log stream: ${sseText}`}
          title={sseText}
          data-testid="header-sse-btn"
          className="lab-btn lab-btn-ghost min-h-11 min-w-11 px-2 text-xs"
        >
          <span className={`lab-dot ${sseDot}`} />
          <span className="hidden lg:inline text-lab-secondary">{sseText}</span>
          <Terminal className="w-4 h-4" />
        </button>

        <button
          type="button"
          onClick={onOpenPalette}
          aria-label={isZh ? '打开命令面板' : 'Open command palette'}
          data-testid="header-cmd-btn"
          className="hidden md:inline-flex lab-btn lab-btn-secondary lab-btn-sm"
        >
          <Command className="w-3.5 h-3.5" aria-hidden="true" />
          <span className="lab-mono text-xs">K</span>
        </button>

        <button
          type="button"
          onClick={onToggleLang}
          aria-label={isZh ? '切换语言' : 'Switch language'}
          data-testid="header-lang-toggle"
          className="hidden sm:inline-flex lab-btn lab-btn-ghost lab-btn-sm text-xs"
        >
          <Languages className="w-4 h-4" />
          <span>{isZh ? 'EN' : '中文'}</span>
        </button>

        <button
          type="button"
          onClick={onToggleTheme}
          aria-label={isZh ? '切换主题' : 'Toggle theme'}
          data-testid="header-theme-toggle"
          className="lab-btn lab-btn-ghost min-h-11 min-w-11 p-0"
        >
          {theme === 'dark' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
        </button>

        {canStopAll && (
          <button
            type="button"
            onClick={onOpenEmergency}
            data-testid="header-emergency-stop-btn"
            className={`hidden md:inline-flex lab-btn lab-btn-sm ${hasActiveGpu ? 'lab-btn-danger' : 'lab-btn-secondary'}`}
          >
            <OctagonAlert className="w-3.5 h-3.5" />
            <span>{isZh ? '紧急全停' : 'Stop All'}</span>
          </button>
        )}

        {canLogout && (
          <button
            type="button"
            onClick={onLogout}
            disabled={logoutBusy}
            aria-label={isZh ? '退出登录' : 'Sign out'}
            data-testid="header-logout-btn"
            className="lab-btn lab-btn-ghost min-h-11 min-w-11 p-0"
          >
            <LogOut className="w-4 h-4" />
          </button>
        )}
      </div>
    </header>
  );
};
