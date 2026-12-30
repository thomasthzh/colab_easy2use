import React, { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { BarChart3, Cpu, GraduationCap, ListOrdered, Lock, Shield, Wrench } from 'lucide-react';
import { isSafeRelativePath } from './api';
import { executeStrictLogout, markSessionEstablished, subscribeCrossTabLogout } from './async/logoutFlow';
import {
  runClearEmergencyLockAction,
  runEmergencyStopAllAction,
  runStopSessionAction,
} from './async/sessionActions';
import { createSseClient, replaceSseClient } from './async/sseClient';
import { BottomDock } from './components/BottomDock';
import { ErrorBoundary } from './components/ErrorBoundary';
import { LiveBillingBar } from './components/LiveBillingBar';
import { AppHeader } from './components/modals/AppHeader';
import { ShellOverlays, type NavItemDef } from './components/modals/ShellOverlays';
import { loadLocale, useI18n } from './i18n';
import {
  datasetSyncStore,
  overviewCoordinator,
  toastStore,
  uiPrefsStore,
  useStore,
  viewportStore,
} from './stores';
import type { AcceleratorId, ExperimentSpec, Lang, RoutePath, SessionRecord } from './types';

const CockpitView = lazy(() => import('./views/CockpitView'));
const ToolsView = lazy(() => import('./views/ToolsView'));
const QueueView = lazy(() => import('./views/QueueView'));
const AnalyticsView = lazy(() => import('./views/AnalyticsView'));
const AdminFleetView = lazy(() => import('./views/AdminFleetView'));
const TokenLoginView = lazy(() => import('./components/TokenLoginView'));
const RemoteTerminalModal = lazy(() => import('./components/RemoteTerminalModal'));
const SshConnectModal = lazy(() => import('./components/SshConnectModal'));
const SessionFilesModal = lazy(() => import('./components/SessionFilesModal'));
const LearnView = lazy(() =>
  import('./views/LearnView').then((mod) => {
    const m = mod as unknown as {
      default?: React.ComponentType<Record<string, unknown>>;
      LearnView?: React.ComponentType<Record<string, unknown>>;
    };
    return { default: (m.default ?? m.LearnView)! };
  })
);

const ViewFallback: React.FC<{ lang?: Lang }> = ({ lang = 'zh' }) => (
  <div className="lab-panel p-8 text-center text-xs text-lab-muted min-h-[240px] flex items-center justify-center">
    {lang === 'zh' ? '正在加载视图…' : 'Loading view…'}
  </div>
);

export const App: React.FC = () => {
  const prefs = useStore(uiPrefsStore);
  const ov = useStore(overviewCoordinator);
  const toasts = useStore(toastStore);
  const viewport = useStore(viewportStore);
  const { catalog, t } = useI18n(prefs.lang);

  const [authRequired, setAuthRequired] = useState(false);
  const [authHint, setAuthHint] = useState<{ mode: string | null; loginUrl: string | null }>({
    mode: null,
    loginUrl: null,
  });
  const [startGpuRequest, setStartGpuRequest] = useState<AcceleratorId | null>(null);
  const [stopTarget, setStopTarget] = useState<SessionRecord | null>(null);
  const [emergencyOpen, setEmergencyOpen] = useState(false);
  const [logoutConfirmOpen, setLogoutConfirmOpen] = useState(false);
  const [moreSheetOpen, setMoreSheetOpen] = useState(false);
  const [stoppingBusy, setStoppingBusy] = useState(false);
  const [unlockingBusy, setUnlockingBusy] = useState(false);
  const [syncingState, setSyncingState] = useState(false);
  const [inspectJobId, setInspectJobId] = useState<string | null>(null);
  const [terminalSession, setTerminalSession] = useState<SessionRecord | null>(null);
  const [sshSession, setSshSession] = useState<SessionRecord | null>(null);
  const [filesSession, setFilesSession] = useState<SessionRecord | null>(null);
  const [targetToolSessionId, setTargetToolSessionId] = useState<string | null>(null);
  const sseRef = useRef<ReturnType<typeof createSseClient> | null>(null);

  const isZh = prefs.lang === 'zh';
  const overview = ov.overview;
  const user = overview.user;
  const isAdmin =
    user.capabilities?.manage_members === true ||
    user.roles.includes('admin') ||
    user.roles.includes('owner');
  // Strict capability normalization (BP-FE-BLK-03): ZERO inferred fallback
  const canStopAll = user.capabilities?.stop_all_gpu === true;
  const activeSession = overview.active_session;
  const activeList = overview.active_sessions ?? [];
  const ac = activeList.length;
  const barSession =
    ac > 1 && activeSession
      ? {
          ...activeSession,
          accelerator: `${activeSession.accelerator} (${ac})`,
          rate_per_hour: activeList.reduce((s, x) => s + (x.rate_per_hour || 0), 0),
        }
      : activeSession;
  const hasActiveGpu = Boolean(
    activeSession &&
      ['STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING'].includes(
        activeSession.status.toUpperCase()
      )
  );
  const isEmergencyLocked = canStopAll && overview.emergency_stop_locked === true;
  const canUnlockEmergency =
    isEmergencyLocked &&
    overview.drain_verified === true &&
    typeof overview.lock_revision === 'number' &&
    !unlockingBusy;

  const shellBottom = viewport.isMobile
    ? hasActiveGpu
      ? 'calc(var(--dock-h, 56px) + var(--billing-bar-h, 48px) + env(safe-area-inset-bottom, 0px))'
      : 'calc(var(--dock-h, 56px) + env(safe-area-inset-bottom, 0px))'
    : '0px';

  // Sync :root --shell-bottom so portaled overlays (e.g. TerminalDrawer) share exact viewport geometry
  useEffect(() => {
    if (typeof document !== 'undefined') {
      document.documentElement.style.setProperty('--shell-bottom', shellBottom);
    }
  }, [shellBottom]);

  useEffect(() => {
    void loadLocale(prefs.lang);
  }, [prefs.lang]);

  const handleRefresh = useCallback(async (force = false) => {
    await overviewCoordinator.refresh({ force });
  }, []);

  const startFreshSse = useCallback(() => {
    const next = replaceSseClient(sseRef.current, {
      onAuthRevoked: () => {
        sseRef.current?.stop();
        setAuthRequired(true);
      },
    });
    sseRef.current = next;
    next.start();
  }, []);

  useEffect(() => {
    overviewCoordinator.setAuthRequiredHandler((err) => {
      sseRef.current?.stop();
      const details = err.details ?? {};
      setAuthHint({
        mode: typeof details.auth_mode === 'string' ? details.auth_mode : null,
        loginUrl: typeof details.login_url === 'string' ? details.login_url : null,
      });
      setAuthRequired(true);
    });

    const sse = replaceSseClient(sseRef.current, {
      onAuthRevoked: () => {
        sseRef.current?.stop();
        setAuthRequired(true);
      },
    });
    sseRef.current = sse;
    void overviewCoordinator.refresh({ force: true }).then((s) => {
      if (s && !sse.isDisposed()) {
        markSessionEstablished();
        sse.start();
      }
    });

    const unsubLogout = subscribeCrossTabLogout((redirectUrl) => {
      sseRef.current?.stop();
      if (redirectUrl && isSafeRelativePath(redirectUrl)) {
        window.location.assign(redirectUrl);
        return;
      }
      setAuthRequired(true);
    });

    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        uiPrefsStore.setPaletteOpen(!uiPrefsStore.getSnapshot().paletteOpen);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      sseRef.current?.stop();
      unsubLogout();
      window.removeEventListener('keydown', onKeyDown);
      overviewCoordinator.setAuthRequiredHandler(null);
    };
  }, []);

  const handleLogout = useCallback(async () => {
    setLogoutConfirmOpen(false);
    sseRef.current?.stop();
    const outcome = await executeStrictLogout();
    if (outcome.state === 'signed_out') {
      if (outcome.redirectUrl && isSafeRelativePath(outcome.redirectUrl)) {
        window.location.assign(outcome.redirectUrl);
        return;
      }
      setAuthRequired(true);
    } else if (outcome.state === 'still_authenticated') {
      toastStore.push({ level: 'error', persistent: true, title: t('err.logoutStillAuthenticated') });
      // Replace irreversibly disposed SSE client (BP-OPS-MAJ-04)
      startFreshSse();
    } else {
      toastStore.push({ level: 'warn', persistent: true, title: t('err.logoutVerificationFailed') });
      startFreshSse();
    }
  }, [t, startFreshSse]);

  const handleConfirmStop = useCallback(async () => {
    if (!stopTarget || stoppingBusy) return { ok: false, uncertain: false };
    setStoppingBusy(true);
    const outcome = await runStopSessionAction({
      session: stopTarget,
      authEpoch: ov.authEpoch,
      instanceId: overview.instance_id,
      principalId: user.id,
      lang: prefs.lang,
      t,
    });
    if (outcome.ok) setStopTarget(null);
    setStoppingBusy(false);
    return { ok: outcome.ok, uncertain: outcome.uncertain };
  }, [stopTarget, stoppingBusy, ov.authEpoch, overview.instance_id, user.id, prefs.lang, t]);

  const handleConfirmStopAll = useCallback(async () => {
    // Authoritative frontend submit-handler capability gate (BP-FE-BLK-03)
    if (!canStopAll || stoppingBusy) return { ok: false, uncertain: false };
    setStoppingBusy(true);
    const outcome = await runEmergencyStopAllAction({ lang: prefs.lang, t });
    if (outcome.ok) setEmergencyOpen(false);
    setStoppingBusy(false);
    return { ok: outcome.ok, uncertain: outcome.uncertain };
  }, [canStopAll, stoppingBusy, prefs.lang, t]);

  const handleUnlockEmergency = useCallback(async () => {
    if (!canUnlockEmergency || typeof overview.lock_revision !== 'number') return;
    setUnlockingBusy(true);
    await runClearEmergencyLockAction({
      expectedLockRevision: overview.lock_revision,
      lang: prefs.lang,
    });
    setUnlockingBusy(false);
  }, [canUnlockEmergency, overview.lock_revision, prefs.lang]);

  const navigate = useCallback((path: RoutePath) => {
    setMoreSheetOpen(false);
    uiPrefsStore.setRoute(path);
  }, []);

  const requestStartGpu = useCallback((gpu: AcceleratorId) => {
    uiPrefsStore.setSelectedAccelerator(gpu);
    uiPrefsStore.setRoute('/');
    setStartGpuRequest(gpu);
  }, []);

  const toggleTheme = useCallback(
    () => uiPrefsStore.setTheme(prefs.theme === 'dark' ? 'light' : 'dark'),
    [prefs.theme]
  );
  const toggleLang = useCallback(
    () => uiPrefsStore.setLang(prefs.lang === 'zh' ? 'en' : 'zh'),
    [prefs.lang]
  );

  if (authRequired) {
    return (
      <Suspense fallback={<ViewFallback lang={prefs.lang} />}>
        <TokenLoginView
          theme={prefs.theme}
          lang={prefs.lang}
          authMode={authHint.mode}
          externalLoginUrl={authHint.loginUrl}
          onToggleTheme={toggleTheme}
          onToggleLang={toggleLang}
          onAuthenticated={() => {
            markSessionEstablished();
            setAuthRequired(false);
            void overviewCoordinator.refresh({ force: true }).then(() => startFreshSse());
          }}
        />
      </Suspense>
    );
  }

  const navItems: NavItemDef[] = [
    { path: '/', label: t('shell.navCockpit'), icon: <Cpu className="w-4 h-4" /> },
    { path: '/learn', label: t('shell.navLearn'), icon: <GraduationCap className="w-4 h-4" /> },
    { path: '/tools', label: t('shell.navTools'), icon: <Wrench className="w-4 h-4" /> },
    { path: '/queue', label: t('shell.navQueue'), icon: <ListOrdered className="w-4 h-4" /> },
    { path: '/analytics', label: t('shell.navAnalytics'), icon: <BarChart3 className="w-4 h-4" /> },
    ...(isAdmin
      ? [
          {
            path: '/admin' as RoutePath,
            label: t('shell.navAdmin'),
            icon: <Shield className="w-4 h-4" />,
            badge: user.pending_admin_count,
          },
        ]
      : []),
  ];

  const logoutBusy = ov.logoutState === 'submitting' || ov.logoutState === 'verifying';

  return (
    <>
      <div
        id="app-shell"
        className="min-h-dvh lab-canvas flex flex-col"
        style={{ '--shell-bottom': shellBottom } as React.CSSProperties}
      >
        <AppHeader
          lang={prefs.lang}
          theme={prefs.theme}
          route={prefs.route}
          navItems={navItems}
          sseStatus={ov.sseStatus}
          isStale={ov.isStale}
          paidStartLocked={ov.paidStartLockedByStaleness}
          syncing={syncingState}
          hasActiveGpu={hasActiveGpu}
          mockMode={overview.mock_mode}
          canStopAll={canStopAll}
          canLogout={user.can_logout}
          logoutBusy={logoutBusy}
          onNavigate={navigate}
          onSyncNow={() => {
            if (syncingState) return;
            setSyncingState(true);
            void handleRefresh(true).finally(() => setSyncingState(false));
          }}
          onToggleTerminal={() => uiPrefsStore.setTerminalOpen(!prefs.terminalOpen)}
          onOpenPalette={() => uiPrefsStore.setPaletteOpen(true)}
          onToggleLang={toggleLang}
          onToggleTheme={toggleTheme}
          onOpenEmergency={() => canStopAll && setEmergencyOpen(true)}
          onLogout={() => setLogoutConfirmOpen(true)}
        />

        {/* Persistent Global Emergency Stop-All Lock Banner (BP-FE-BLK-03, independent of active count) */}
        {isEmergencyLocked && (
          <div
            role="alert"
            data-testid="emergency-lock-banner"
            className="w-full px-3 sm:px-5 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs"
            style={{
              backgroundColor: 'var(--sig-danger-soft)',
              borderBottom: '2px solid var(--sig-danger)',
              color: 'var(--text-primary)',
            }}
          >
            <div className="flex items-center gap-2.5 min-w-0 flex-1">
              <Lock className="w-4 h-4 shrink-0" style={{ color: 'var(--ink-danger)' }} />
              <div className="min-w-0">
                <span className="font-semibold" style={{ color: 'var(--ink-danger)' }}>
                  {t('shell.emergencyLockBannerTitle')}
                </span>
                <span className="ml-2 text-lab-secondary">
                  {overview.drain_verified === true
                    ? t('shell.emergencyLockDrainReady')
                    : t('shell.emergencyLockDrainPending')}
                </span>
                {typeof overview.lock_revision === 'number' && (
                  <span className="ml-2 lab-mono text-lab-muted">
                    rev #{overview.lock_revision}
                  </span>
                )}
              </div>
            </div>
            <button
              type="button"
              disabled={!canUnlockEmergency}
              onClick={() => void handleUnlockEmergency()}
              data-testid="emergency-lock-unlock-btn"
              className="lab-btn lab-btn-danger lab-btn-sm shrink-0"
            >
              {unlockingBusy
                ? isZh
                  ? '解锁中...'
                  : 'Unlocking...'
                : t('shell.emergencyLockUnlockBtn')}
            </button>
          </div>
        )}

        {prefs.route === '/learn' && hasActiveGpu && activeSession && barSession && (
          <LiveBillingBar
            variant="learn-banner"
            lang={prefs.lang}
            session={barSession}
            stopLabel={t('shell.liveBillingStopBtn')}
            mockMode={overview.mock_mode}
            stoppingBusy={stoppingBusy}
            learnBannerText={t('lab.bgBillingBanner', {
              gpu: barSession.accelerator,
              rate: barSession.rate_per_hour.toFixed(2),
            })}
            onRequestStop={() => setStopTarget(activeSession)}
          />
        )}

        <main
          className={`flex-1 w-full max-w-[1360px] mx-auto px-3 sm:px-5 pt-4 ${
            hasActiveGpu ? 'pb-[128px] md:pb-6' : 'pb-[80px] md:pb-6'
          }`}
        >
          <ErrorBoundary scope="route" lang={prefs.lang} resetKey={prefs.route}>
            <Suspense fallback={<ViewFallback lang={prefs.lang} />}>
              {prefs.route === '/' && (
                <CockpitView
                  overview={overview}
                  lang={prefs.lang}
                  selectedGpu={prefs.selectedAccelerator}
                  paidStartLocked={
                    ov.paidStartLockedByStaleness || overview.emergency_stop_locked === true
                  }
                  onSelectGpu={(g) => uiPrefsStore.setSelectedAccelerator(g)}
                  onNavigate={navigate}
                  onRequestStopSession={(s) => setStopTarget(s)}
                  onRefreshState={handleRefresh}
                  onOpenTerminal={setTerminalSession}
                  onOpenSsh={setSshSession}
                  onOpenFiles={setFilesSession}
                  onOpenTools={(s) => {
                    setTargetToolSessionId(s.id);
                    navigate('/tools');
                  }}
                  externalStartGpuRequest={startGpuRequest}
                  onConsumedStartGpuRequest={() => setStartGpuRequest(null)}
                />
              )}
              {prefs.route === '/learn' && (
                <LearnView
                  lang={prefs.lang}
                  t={catalog ?? {}}
                  onToastSuccess={(msg: string) =>
                    toastStore.push({ level: 'success', title: msg })
                  }
                  onToastError={(title: string, detail?: string) =>
                    toastStore.push({ level: 'error', title, detail })
                  }
                  onDirtyStateChange={(dirty: boolean) =>
                    datasetSyncStore.setUnsavedChanges(dirty)
                  }
                  onNavigate={navigate}
                  onExperimentCompiled={(_spec: ExperimentSpec, target: 'queue' | 'tools') => {
                    navigate(target === 'tools' ? '/tools' : '/queue');
                  }}
                />
              )}
              {prefs.route === '/tools' && (
                <ToolsView
                  overview={overview}
                  lang={prefs.lang}
                  selectedGpu={prefs.selectedAccelerator}
                  targetSessionId={targetToolSessionId}
                  onTargetSessionChange={setTargetToolSessionId}
                  onSelectGpu={(g) => uiPrefsStore.setSelectedAccelerator(g)}
                  onRequestStartGpu={requestStartGpu}
                  onRequestStopSession={(s) => setStopTarget(s)}
                  onRefreshState={handleRefresh}
                />
              )}
              {prefs.route === '/queue' && (
                <QueueView
                  overview={overview}
                  lang={prefs.lang}
                  onNavigate={navigate}
                  onInspectJobLogs={(id) => {
                    setInspectJobId(id);
                    uiPrefsStore.setTerminalOpen(true);
                  }}
                  onRequestStartWorkerGpu={requestStartGpu}
                  onRefreshState={handleRefresh}
                />
              )}
              {prefs.route === '/analytics' && (
                <AnalyticsView
                  overview={overview}
                  lang={prefs.lang}
                  onRefreshState={handleRefresh}
                />
              )}
              {prefs.route === '/admin' &&
                (isAdmin ? (
                  <AdminFleetView
                    overview={overview}
                    lang={prefs.lang}
                    onRefreshState={handleRefresh}
                  />
                ) : !overview.bootstrapped ? (
                  <ViewFallback lang={prefs.lang} />
                ) : (
                  <div
                    role="alert"
                    data-testid="admin-forbidden-card"
                    className="lab-panel p-6 sm:p-8 max-w-md mx-auto my-8 text-center flex flex-col items-center gap-3"
                  >
                    <Shield
                      className="w-8 h-8"
                      style={{ color: 'var(--ink-danger)' }}
                      aria-hidden="true"
                    />
                    <h2 className="text-base font-semibold text-lab-primary">
                      {isZh ? '仅限管理员访问 (403)' : 'Admin Access Only (403)'}
                    </h2>
                    <p className="text-xs text-lab-secondary">
                      {isZh
                        ? '当前账户没有管理工作区权限，请返回驾驶舱。'
                        : 'Your account does not have permission to access the admin workspace.'}
                    </p>
                    <button
                      type="button"
                      onClick={() => navigate('/')}
                      data-testid="admin-back-to-cockpit-btn"
                      className="lab-btn lab-btn-secondary lab-btn-sm mt-1"
                    >
                      {isZh ? '返回驾驶舱' : 'Back to Cockpit'}
                    </button>
                  </div>
                ))}
            </Suspense>
          </ErrorBoundary>
        </main>

        <LiveBillingBar
          variant="mobile-dock"
          lang={prefs.lang}
          session={barSession}
          stopLabel={t('shell.liveBillingStopBtn')}
          mockMode={overview.mock_mode}
          stoppingBusy={stoppingBusy}
          onRequestStop={() => activeSession && setStopTarget(activeSession)}
        />
        <BottomDock
          route={prefs.route}
          canStopAll={canStopAll}
          hasActiveGpu={hasActiveGpu}
          moreBadgeCount={isAdmin ? user.pending_admin_count ?? 0 : 0}
          onNavigate={navigate}
          onOpenMore={() => setMoreSheetOpen(true)}
          onOpenEmergency={() => canStopAll && setEmergencyOpen(true)}
          labels={{
            cockpit: t('shell.dockCockpit'),
            learn: t('shell.dockLearn'),
            more: t('shell.dockMore'),
            stopAll: t('shell.dockStopAll'),
          }}
          ariaLabels={{
            cockpit: t('shell.navCockpit'),
            learn: t('shell.navLearn'),
            more: isZh ? '更多工作区与设置' : 'More Workspaces & Controls',
            stopAll: isZh ? '紧急全停所有算力实例' : 'Emergency Stop All Runtimes',
          }}
        />
      </div>

      <ShellOverlays
        lang={prefs.lang}
        theme={prefs.theme}
        isAdmin={isAdmin}
        canAllocateGpu={user.capabilities?.use_compute === true}
        canStopAll={canStopAll}
        allowedAccelerators={overview.quota?.allowed_accelerators}
        isMobile={viewport.isMobile}
        navItems={navItems}
        toasts={toasts.items}
        toastsPaused={toasts.pausedByModal}
        paletteOpen={prefs.paletteOpen}
        terminalOpen={prefs.terminalOpen}
        events={overview.logs}
        sseStatus={ov.sseStatus}
        inspectJobId={inspectJobId}
        stopTarget={stopTarget}
        emergencyOpen={emergencyOpen}
        logoutConfirmOpen={logoutConfirmOpen}
        logoutBusy={logoutBusy}
        moreSheetOpen={moreSheetOpen}
        stoppingBusy={stoppingBusy}
        slidePrompt={t('shell.slideToStopPrompt')}
        confirmStopLabel={t('shell.confirmStopBtn')}
        onDismissToast={(id) => toastStore.dismiss(id)}
        onClosePalette={() => uiPrefsStore.setPaletteOpen(false)}
        onCloseTerminal={() => uiPrefsStore.setTerminalOpen(false)}
        onNavigate={navigate}
        onOpenStartGpu={requestStartGpu}
        onOpenEmergency={() => canStopAll && setEmergencyOpen(true)}
        onCloseEmergency={() => setEmergencyOpen(false)}
        onCloseStop={() => setStopTarget(null)}
        onCloseLogoutConfirm={() => setLogoutConfirmOpen(false)}
        onConfirmLogout={() => void handleLogout()}
        onCloseMore={() => setMoreSheetOpen(false)}
        onConfirmStop={handleConfirmStop}
        onConfirmStopAll={handleConfirmStopAll}
        onRefresh={() => void handleRefresh(true)}
        onToggleTheme={toggleTheme}
        onToggleLang={toggleLang}
        onToggleTerminal={() => uiPrefsStore.setTerminalOpen(!prefs.terminalOpen)}
        onOpenPaletteFromMore={() => {
          setMoreSheetOpen(false);
          uiPrefsStore.setPaletteOpen(true);
        }}
        onCopiedToast={() =>
          toastStore.push({ level: 'success', title: isZh ? '日志已复制' : 'Logs copied' })
        }
        onCopyFailedToast={() =>
          toastStore.push({
            level: 'warn',
            title: isZh ? '剪贴板不可用' : 'Clipboard unavailable',
          })
        }
      />
      <Suspense fallback={null}>
        {terminalSession && (
          <RemoteTerminalModal
            open
            session={terminalSession}
            lang={prefs.lang}
            onClose={() => setTerminalSession(null)}
          />
        )}
        {sshSession && (
          <SshConnectModal
            open
            session={sshSession}
            lang={prefs.lang}
            onClose={() => setSshSession(null)}
          />
        )}
        {filesSession && (
          <SessionFilesModal
            open
            session={filesSession}
            lang={prefs.lang}
            onClose={() => setFilesSession(null)}
          />
        )}
      </Suspense>
    </>
  );
};

export default App;
