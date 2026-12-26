import React, { lazy, Suspense } from 'react';
import { Command, Languages, OctagonAlert } from 'lucide-react';
import type { BottomSheetStopResult } from '../BottomSheet';
import { Modal } from '../Modal';
import { ToastStack } from '../ToastStack';
import type { SseConnectionState } from '../../stores/contracts';
import type {
  AcceleratorId,
  EventLogItem,
  Lang,
  RoutePath,
  SessionRecord,
  ThemeMode,
  ToastMessage,
} from '../../types';

const BottomSheet = lazy(() => import('../BottomSheet'));
const CommandPalette = lazy(() => import('../CommandPalette'));
const TerminalDrawer = lazy(() => import('../TerminalDrawer'));

export interface NavItemDef {
  path: RoutePath;
  label: string;
  icon: React.ReactNode;
  badge?: number;
}

interface ShellOverlaysProps {
  lang: Lang;
  theme: ThemeMode;
  isAdmin: boolean;
  canAllocateGpu: boolean;
  canStopAll?: boolean;
  allowedAccelerators?: string[];
  isMobile: boolean;
  navItems: NavItemDef[];
  toasts: ToastMessage[];
  toastsPaused: boolean;
  paletteOpen: boolean;
  terminalOpen: boolean;
  events: EventLogItem[];
  sseStatus: SseConnectionState;
  inspectJobId: string | null;
  stopTarget: SessionRecord | null;
  emergencyOpen: boolean;
  logoutConfirmOpen: boolean;
  logoutBusy: boolean;
  moreSheetOpen: boolean;
  stoppingBusy: boolean;
  slidePrompt: string;
  confirmStopLabel: string;
  onDismissToast: (id: string) => void;
  onClosePalette: () => void;
  onCloseTerminal: () => void;
  onNavigate: (path: RoutePath) => void;
  onOpenStartGpu: (gpu: AcceleratorId) => void;
  onOpenEmergency: () => void;
  onCloseEmergency: () => void;
  onCloseStop: () => void;
  onCloseLogoutConfirm: () => void;
  onConfirmLogout: () => void;
  onCloseMore: () => void;
  onConfirmStop: () => Promise<BottomSheetStopResult> | void;
  onConfirmStopAll: () => Promise<BottomSheetStopResult> | void;
  onRefresh: () => void;
  onToggleTheme: () => void;
  onToggleLang: () => void;
  onToggleTerminal: () => void;
  onOpenPaletteFromMore: () => void;
  onCopiedToast: () => void;
  onCopyFailedToast: () => void;
}

export const ShellOverlays: React.FC<ShellOverlaysProps> = ({
  lang,
  isAdmin,
  canAllocateGpu,
  canStopAll = false,
  allowedAccelerators,
  isMobile,
  navItems,
  toasts,
  toastsPaused,
  paletteOpen,
  terminalOpen,
  events,
  sseStatus,
  inspectJobId,
  stopTarget,
  emergencyOpen,
  logoutConfirmOpen,
  logoutBusy,
  moreSheetOpen,
  stoppingBusy,
  slidePrompt,
  confirmStopLabel,
  onDismissToast,
  onClosePalette,
  onCloseTerminal,
  onNavigate,
  onOpenStartGpu,
  onOpenEmergency,
  onCloseEmergency,
  onCloseStop,
  onCloseLogoutConfirm,
  onConfirmLogout,
  onCloseMore,
  onConfirmStop,
  onConfirmStopAll,
  onRefresh,
  onToggleTheme,
  onToggleLang,
  onToggleTerminal,
  onOpenPaletteFromMore,
  onCopiedToast,
  onCopyFailedToast,
}) => {
  const isZh = lang === 'zh';
  const showEmergencyDialog = canStopAll === true && emergencyOpen;
  const closeLbl = isZh ? '关闭' : 'Close';
  const cancelLbl = isZh ? '取消' : 'Cancel';
  const stopBody = isZh
    ? '提交后服务端将异步卸载隧道并向计算源发起销毁，在收到明确释放回执前状态不会伪装为已停止。'
    : 'Tears down tunnels and requests remote release asynchronously. Status stays honest until verified stopped.';
  const emergencyTitle = isZh ? '紧急全停所有算力实例' : 'Emergency Stop All Runtimes';
  const emergencyConfirmLbl = stoppingBusy
    ? isZh ? '正在全停...' : 'Stopping...'
    : isZh ? '立即紧急全停' : 'Execute Stop All';
  const emergencyBody = isZh
    ? '将立即终止全部活跃与启动中 GPU 会话、关闭反向代理隧道、暂停队列派发并开启全站紧急锁，需管理员确认释放清空后手动解锁。'
    : 'Immediately terminates all active and provisioning GPU sessions, closes proxy tunnels, pauses queue dispatch, and engages the persistent emergency lock until an admin verifies drain and unlocks.';

  return (
    <>
      <ToastStack
        toasts={toasts}
        pausedByModal={toastsPaused}
        onDismiss={onDismissToast}
        dismissLabel={isZh ? '关闭提示' : 'Dismiss'}
      />

      {paletteOpen && (
        <Suspense fallback={null}>
          <CommandPalette
            open={paletteOpen}
            onClose={onClosePalette}
            lang={lang}
            canAllocateGpu={canAllocateGpu}
            canStopAll={canStopAll === true}
            allowedAccelerators={allowedAccelerators}
            isAdmin={isAdmin}
            onNavigate={onNavigate}
            onOpenStartGpu={onOpenStartGpu}
            onOpenEmergencyStop={onOpenEmergency}
            onRefreshState={onRefresh}
            onToggleTheme={onToggleTheme}
            onToggleLang={onToggleLang}
            onToggleTerminal={onToggleTerminal}
          />
        </Suspense>
      )}

      {terminalOpen && (
        <Suspense fallback={null}>
          <TerminalDrawer
            open={terminalOpen}
            onClose={onCloseTerminal}
            events={events}
            sseStatus={sseStatus}
            lang={lang}
            activeJobId={inspectJobId}
            onCopiedToast={onCopiedToast}
            onCopyFailedToast={onCopyFailedToast}
          />
        </Suspense>
      )}

      {isMobile ? (
        Boolean(stopTarget) && (
          <Suspense fallback={null}>
            <BottomSheet
              open={Boolean(stopTarget)}
              onClose={() => !stoppingBusy && onCloseStop()}
              title={isZh ? '确认停止活跃 GPU 实例' : 'Stop Active GPU Runtime'}
              subtitle={stopTarget ? `${stopTarget.accelerator} · ${stopTarget.name}` : undefined}
              testId="mobile-stop-sheet"
              closeLabel={closeLbl}
              stopAction={{
                slidePrompt,
                confirmLabel: stoppingBusy ? (isZh ? '正在停止...' : 'Stopping...') : confirmStopLabel,
                cancelLabel: cancelLbl,
                confirmTestId: 'stop-session-confirm',
                busy: stoppingBusy,
                onConfirm: onConfirmStop,
              }}
            >
              <p className="text-xs text-lab-secondary">{stopBody}</p>
            </BottomSheet>
          </Suspense>
        )
      ) : (
        <Modal
          open={Boolean(stopTarget)}
          onClose={() => !stoppingBusy && onCloseStop()}
          title={isZh ? '确认释放活跃 GPU 实例' : 'Confirm GPU Runtime Stop'}
          testId="stop-session-modal"
          footer={
            <>
              <button
                type="button"
                data-cancel-focus="true"
                onClick={onCloseStop}
                disabled={stoppingBusy}
                className="lab-btn lab-btn-secondary"
              >
                {cancelLbl}
              </button>
              <button
                type="button"
                disabled={stoppingBusy}
                onClick={() => void onConfirmStop()}
                data-testid="stop-session-confirm"
                className="lab-btn lab-btn-danger"
              >
                {stoppingBusy ? (isZh ? '正在停止...' : 'Stopping...') : confirmStopLabel}
              </button>
            </>
          }
        >
          <p className="text-xs text-lab-secondary">{stopBody}</p>
        </Modal>
      )}

      {showEmergencyDialog &&
        (isMobile ? (
          <Suspense fallback={null}>
            <BottomSheet
              open={showEmergencyDialog}
              onClose={() => !stoppingBusy && onCloseEmergency()}
              title={emergencyTitle}
              testId="emergency-stop-modal"
              closeLabel={closeLbl}
              stopAction={{
                slidePrompt: isZh ? '向右滑动以确认紧急全停' : 'Slide right to confirm Stop All',
                confirmLabel: emergencyConfirmLbl,
                cancelLabel: cancelLbl,
                confirmTestId: 'emergency-stop-confirm',
                busy: stoppingBusy,
                onConfirm: onConfirmStopAll,
              }}
            >
              <p className="text-xs text-lab-secondary">{emergencyBody}</p>
            </BottomSheet>
          </Suspense>
        ) : (
          <Modal
            open={showEmergencyDialog}
            onClose={() => !stoppingBusy && onCloseEmergency()}
            title={emergencyTitle}
            testId="emergency-stop-modal"
            footer={
              <>
                <button
                  type="button"
                  data-cancel-focus="true"
                  onClick={onCloseEmergency}
                  disabled={stoppingBusy}
                  className="lab-btn lab-btn-secondary"
                >
                  {cancelLbl}
                </button>
                <button
                  type="button"
                  disabled={stoppingBusy}
                  onClick={() => void onConfirmStopAll()}
                  data-testid="emergency-stop-confirm"
                  className="lab-btn lab-btn-danger"
                >
                  {emergencyConfirmLbl}
                </button>
              </>
            }
          >
            <p className="text-xs text-lab-secondary">{emergencyBody}</p>
          </Modal>
        ))}

      <Modal
        open={logoutConfirmOpen}
        onClose={() => !logoutBusy && onCloseLogoutConfirm()}
        title={isZh ? '确认退出当前会话' : 'Confirm Sign Out'}
        testId="logout-confirm-modal"
        closeLabel={closeLbl}
        footer={
          <>
            <button
              type="button"
              data-cancel-focus="true"
              onClick={onCloseLogoutConfirm}
              disabled={logoutBusy}
              className="lab-btn lab-btn-secondary"
            >
              {cancelLbl}
            </button>
            <button
              type="button"
              disabled={logoutBusy}
              onClick={onConfirmLogout}
              data-testid="logout-confirm-btn"
              className="lab-btn lab-btn-danger"
            >
              {logoutBusy
                ? isZh
                  ? '正在退出...'
                  : 'Signing out...'
                : isZh
                  ? '确认退出'
                  : 'Sign Out'}
            </button>
          </>
        }
      >
        <p className="text-xs text-lab-secondary">
          {isZh
            ? '退出登录会吊销当前浏览器会话并同步通知其他标签页；正在运行的云端 GPU 不会因退出而自动停止。'
            : 'Signing out revokes your session cookie across open tabs. Active cloud GPU sessions are not stopped automatically.'}
        </p>
      </Modal>

      {moreSheetOpen && (
        <Suspense fallback={null}>
          <BottomSheet
            open={moreSheetOpen}
            onClose={onCloseMore}
            title={isZh ? '更多工作区与设置' : 'More Workspaces & Controls'}
            testId="mobile-more-sheet"
            closeLabel={closeLbl}
          >
            <div className="space-y-2">
              {navItems.slice(2).map((item) => (
                <button
                  key={item.path}
                  type="button"
                  onClick={() => onNavigate(item.path)}
                  className="lab-btn lab-btn-secondary w-full justify-between"
                >
                  <span className="inline-flex items-center gap-2">
                    {item.icon}
                    <span>{item.label}</span>
                  </span>
                  {typeof item.badge === 'number' && item.badge > 0 && (
                    <span className="lab-badge lab-badge-notice px-1.5 py-0 text-xs">
                      {item.badge}
                    </span>
                  )}
                </button>
              ))}
              <button
                type="button"
                onClick={onOpenPaletteFromMore}
                className="lab-btn lab-btn-secondary w-full justify-start"
              >
                <Command className="w-4 h-4" />
                <span>{isZh ? '命令面板 (⌘K)' : 'Command Palette (⌘K)'}</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  onToggleLang();
                  onCloseMore();
                }}
                className="lab-btn lab-btn-secondary w-full justify-start"
              >
                <Languages className="w-4 h-4" />
                <span>{isZh ? 'Switch to English' : '切换为中文'}</span>
              </button>
              {canStopAll === true && (
                <button
                  type="button"
                  onClick={() => {
                    onCloseMore();
                    onOpenEmergency();
                  }}
                  data-testid="more-emergency-stop-btn"
                  className="lab-btn lab-btn-danger w-full justify-start"
                >
                  <OctagonAlert className="w-4 h-4" />
                  <span>{isZh ? '紧急全停所有实例' : 'Emergency Stop All'}</span>
                </button>
              )}
            </div>
          </BottomSheet>
        </Suspense>
      )}
    </>
  );
};
