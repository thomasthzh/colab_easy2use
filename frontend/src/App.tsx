import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  ChevronLeft,
  ChevronRight,
  Command,
  Cpu,
  GraduationCap,
  Languages,
  ListOrdered,
  LogOut,
  Moon,
  OctagonAlert,
  Play,
  Rocket,
  ShieldCheck,
  Square,
  Sun,
} from 'lucide-react';
import {
  ApiClientError,
  api,
  buildUnresolvedOverviewState,
  clearCachedOverviewState,
  generateIdempotencyKey,
  loadCachedOverviewState,
  normalizeEventLog,
  saveCachedOverviewState,
} from './api';
import { CommandPalette } from './components/CommandPalette';
import { Modal } from './components/Modal';
import { TerminalDrawer } from './components/TerminalDrawer';
import { ToastStack } from './components/ToastStack';
import { TokenLoginView } from './components/TokenLoginView';
import { getTranslations } from './i18n';
import {
  computeLocalJuicer,
  formatCu,
  getGpuSpec,
  gpuSupportsAcceleratorConstraints,
  resolveEffectiveFallbackChain,
} from './math';
import type {
  AcceleratorId,
  AppSettings,
  EventLogItem,
  JuicerMode,
  Lang,
  OverviewState,
  RoutePath,
  SessionRecord,
  ThemeMode,
  ToastMessage,
} from './types';
import { AnalyticsView } from './views/AnalyticsView';
import { CockpitView } from './views/CockpitView';
import { LearnView } from './views/LearnView';
import { QueueView } from './views/QueueView';
import { ToolsView } from './views/ToolsView';

const DOMAIN_SSE_EVENTS = [
  'event',
  'log',
  'session',
  'session.started',
  'session.stopped',
  'session.fallback',
  'session.cleanup_pending',
  'session.error',
  'job',
  'job.created',
  'job.started',
  'job.progress',
  'job.completed',
  'job.succeeded',
  'job.failed',
  'job.cancelled',
  'recipe',
  'recipe.stage',
  'recipe.ready',
  'recipe.error',
  'watchdog',
  'watchdog.autostop',
  'watchdog.veto',
  'settings.updated',
  'tunnel.restarted',
] as const;

const BILLABLE_SESSION_STATUSES: ReadonlySet<string> = new Set<string>([
  'STARTING',
  'RUNNING',
  'STOPPING',
  'CLEANUP_PENDING',
]);

const BASE_VRAM_FLOOR_OPTIONS = [0, 12, 16, 24, 40, 80] as const;

interface ToastOptions {
  key?: string;
  persistent?: boolean;
  actionLabel?: string;
  onAction?: () => void;
}

interface SettingsPatchOptions {
  baseRevision?: number | null;
  strictFormConflict?: boolean;
  refreshOverviewAfter?: boolean;
}

type MutableSettingKey = keyof Omit<AppSettings, 'revision'>;

interface QueuedSettingNode {
  status: 'pending' | 'succeeded' | 'failed';
  expectedPostValue: unknown;
}

interface FrozenLaunchIdentity {
  mockMode: boolean | null;
  instanceId: string | null;
}

interface StartModalOptions {
  minVramGb?: number;
  requireBf16?: boolean;
  allowScheduler?: boolean;
}

function stepBrowserHistory(steps: number): void {
  if (steps === -1 && typeof window.history.back === 'function') {
    window.history.back();
  } else if (steps === 1 && typeof window.history.forward === 'function') {
    window.history.forward();
  } else if (steps !== 0 && typeof window.history.go === 'function') {
    window.history.go(steps);
  }
}

function resolveRoute(pathname: string): RoutePath {
  if (pathname.startsWith('/tools')) return '/tools';
  if (pathname.startsWith('/queue')) return '/queue';
  if (pathname.startsWith('/learn')) return '/learn';
  if (pathname.startsWith('/analytics')) return '/analytics';
  return '/';
}

function getInitialTheme(): ThemeMode {
  try {
    const saved = localStorage.getItem('colab_theme');
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    // fallback
  }
  return 'dark';
}

function getInitialLang(): Lang {
  try {
    const saved = localStorage.getItem('colab_lang');
    if (saved === 'en' || saved === 'zh') return saved;
  } catch {
    // fallback
  }
  return 'zh';
}

export const App: React.FC = () => {
  const [route, setRoute] = useState<RoutePath>(() => resolveRoute(window.location.pathname));
  const [theme, setThemeState] = useState<ThemeMode>(getInitialTheme);
  const [lang, setLangState] = useState<Lang>(getInitialLang);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  // Auth & live state (bootstrapped=false & connectionHealthy=false until authoritative server response!)
  const [authRequired, setAuthRequired] = useState(false);
  const [authPortalMode, setAuthPortalMode] = useState<string | null>(null);
  const [authPortalLoginUrl, setAuthPortalLoginUrl] = useState<string | null>(null);
  const [connectionHealthy, setConnectionHealthy] = useState(false);
  const [state, setState] = useState<OverviewState>(() => loadCachedOverviewState());
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [selectedGpu, setSelectedGpu] = useState<AcceleratorId>('L4');
  const [revalidating, setRevalidating] = useState(false);

  // Sequencing, auth-epoch & optimistic-concurrency revision/snapshot guards
  const authEpochRef = useRef<number>(0);
  const stateReqSeqRef = useRef<number>(0);
  const stateAbortRef = useRef<AbortController | null>(null);
  const settingsReqSeqRef = useRef<number>(0);
  const settingsAbortRef = useRef<AbortController | null>(null);
  const acknowledgedRevisionRef = useRef<number | null>(null);
  const acknowledgedSettingsSnapshotRef = useRef<AppSettings | null>(null);
  // Explicit per-key predecessor node chain: transitively cascades 409/failures across arbitrary N-write queues (`15 -> 30 -> 60`)!
  const lastQueuedNodeByKeyRef = useRef<Partial<Record<MutableSettingKey, QueuedSettingNode>>>({});

  // Dirty-editor route/history discard guard for Dataset Studio (/learn)
  const currentRouteRef = useRef<RoutePath>(route);
  currentRouteRef.current = route;
  const routeStackRef = useRef<RoutePath[]>([route]);
  const histIdxRef = useRef<number>(
    typeof window !== 'undefined' && typeof window.history.state?.__colabHistIdx === 'number'
      ? window.history.state.__colabHistIdx
      : 0
  );
  const expectedSilentPathRef = useRef<RoutePath | null>(null);
  const learnEditorDirtyRef = useRef<boolean>(false);
  const [learnEditorDirty, setLearnEditorDirty] = useState(false);
  const [pendingRouteTransition, setPendingRouteTransition] = useState<(() => void) | null>(null);

  // SSE & Terminal Drawer
  const [terminalOpen, setTerminalOpen] = useState(false);
  const [sseConnected, setSseConnected] = useState(false);
  const [events, setEvents] = useState<EventLogItem[]>([]);

  // Command Palette & Quick Tool Deploy Bridge
  const [cmdOpen, setCmdOpen] = useState(false);
  const [quickDeployRecipeId, setQuickDeployRecipeId] = useState<string | null>(null);

  // Modals: Start Cost-Preview (with frozen confirmation identity & VRAM/BF16/Worker constraints), Stop, Emergency Stop
  const [startModalGpu, setStartModalGpu] = useState<AcceleratorId | null>(null);
  const [startFrozenIdentity, setStartFrozenIdentity] = useState<FrozenLaunchIdentity | null>(null);
  const [startMinVramGb, setStartMinVramGb] = useState<number>(0);
  const [startRequireBf16, setStartRequireBf16] = useState<boolean>(false);
  const [startAllowScheduler, setStartAllowScheduler] = useState<boolean>(false);
  const [startCapInput, setStartCapInput] = useState<string>('20');
  const [startCapError, setStartCapError] = useState<string | null>(null);
  const [startBusy, setStartBusy] = useState(false);
  const startIdempotencyKeyRef = useRef<string>('');

  const [stopSessionId, setStopSessionId] = useState<string | null>(null);
  const [stopBusy, setStopBusy] = useState(false);

  const [emergencyOpen, setEmergencyOpen] = useState(false);
  const [emergencyBusy, setEmergencyBusy] = useState(false);

  // Toasts & serialized settings patch queue
  const [toasts, setToasts] = useState<ToastMessage[]>([]);
  const settingsQueueRef = useRef<Promise<unknown>>(Promise.resolve());

  const t = useMemo(() => getTranslations(lang), [lang]);

  // P1-2: Require BOTH live network health AND authoritative fresh non-error usage snapshot!
  const usageAuthoritative =
    state.bootstrapped &&
    connectionHealthy &&
    state.mock_mode !== null &&
    !state.usage.stale &&
    !state.usage.error &&
    state.usage.balance !== null;
  const canAllocateGpu = usageAuthoritative;

  // P1-7: Persistent actionable alerts are NEVER evicted by transient notifications!
  const pushToast = useCallback(
    (
      level: ToastMessage['level'],
      title: string,
      detail?: string,
      options?: ToastOptions
    ) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      const dedupeKey = options?.persistent ? (options.key ?? `${level}:${title}`) : undefined;
      const nextToast: ToastMessage = {
        id,
        key: dedupeKey,
        level,
        title,
        detail,
        persistent: options?.persistent,
        actionLabel: options?.actionLabel,
        onAction: options?.onAction,
      };
      setToasts((prev) => {
        const persistentOnes = prev.filter((item) => item.persistent);
        const transientOnes = prev.filter((item) => !item.persistent);
        if (options?.persistent) {
          const withoutSameKey = persistentOnes.filter((item) => item.key !== dedupeKey);
          return [...withoutSameKey, nextToast, ...transientOnes.slice(-2)];
        }
        return [...persistentOnes, ...transientOnes.slice(-1), nextToast];
      });
      if (!options?.persistent) {
        window.setTimeout(() => {
          setToasts((prev) => prev.filter((item) => item.id !== id));
        }, 3600);
      }
    },
    []
  );

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const dismissPersistentByKey = useCallback((key: string) => {
    setToasts((prev) => prev.filter((item) => item.key !== key));
  }, []);

  const clearTransientToasts = useCallback(() => {
    setToasts((prev) => prev.filter((item) => item.persistent));
  }, []);

  const resetForUnauthenticated = useCallback(
    (hint?: { mode?: string | null; loginUrl?: string | null }) => {
      authEpochRef.current += 1;
      stateReqSeqRef.current += 1;
      settingsReqSeqRef.current += 1;
      stateAbortRef.current?.abort();
      settingsAbortRef.current?.abort();
      acknowledgedRevisionRef.current = null;
      acknowledgedSettingsSnapshotRef.current = null;
      lastQueuedNodeByKeyRef.current = {};
      learnEditorDirtyRef.current = false;
      setLearnEditorDirty(false);
      setPendingRouteTransition(null);
      if (hint?.mode) {
        setAuthPortalMode(hint.mode);
      }
      if (hint?.loginUrl) {
        setAuthPortalLoginUrl(hint.loginUrl);
      }
      clearCachedOverviewState();
      setConnectionHealthy(false);
      setState(buildUnresolvedOverviewState());
      setSettings(null);
      setEvents([]);
      setToasts([]);
      setStartModalGpu(null);
      setStartFrozenIdentity(null);
      setStopSessionId(null);
      setEmergencyOpen(false);
      setCmdOpen(false);
      setAuthRequired(true);
    },
    []
  );

  // Discover external plugin auth mode if initial boot hits 401 before state loads
  useEffect(() => {
    if (!authRequired || authPortalMode !== null) return;
    let cancelled = false;
    api
      .getReadyHealth()
      .then((h) => {
        if (!cancelled && h.auth_mode) {
          setAuthPortalMode(h.auth_mode);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [authRequired, authPortalMode]);

  const applyTheme = useCallback((next: ThemeMode) => {
    setThemeState(next);
    const root = document.documentElement;
    root.classList.remove('dark', 'light');
    root.classList.add(next);
    root.setAttribute('data-theme', next);
    root.style.colorScheme = next;
    try {
      localStorage.setItem('colab_theme', next);
    } catch {
      // ignore
    }
  }, []);

  const applyLang = useCallback(
    (next: Lang) => {
      setLangState(next);
      clearTransientToasts();
      document.documentElement.setAttribute('lang', next === 'en' ? 'en' : 'zh-CN');
      try {
        localStorage.setItem('colab_lang', next);
      } catch {
        // ignore
      }
    },
    [clearTransientToasts]
  );

  useEffect(() => {
    if (typeof window.history.state?.__colabHistIdx !== 'number') {
      window.history.replaceState(
        {
          ...(window.history.state && typeof window.history.state === 'object'
            ? window.history.state
            : {}),
          __colabHistIdx: histIdxRef.current,
        },
        '',
        window.location.pathname + window.location.search + window.location.hash
      );
    }
  }, []);

  const performNavigate = useCallback(
    (nextPath: RoutePath, pushHistory = true) => {
      expectedSilentPathRef.current = null;
      if (pushHistory && window.location.pathname !== nextPath) {
        const nextIdx = histIdxRef.current + 1;
        histIdxRef.current = nextIdx;
        routeStackRef.current = [
          ...routeStackRef.current.slice(0, nextIdx),
          nextPath,
        ];
        window.history.pushState({ __colabHistIdx: nextIdx }, '', nextPath);
      }
      currentRouteRef.current = nextPath;
      setRoute(nextPath);
      clearTransientToasts();
      window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior });
    },
    [clearTransientToasts]
  );

  const navigate = useCallback(
    (nextPath: RoutePath) => {
      if (
        currentRouteRef.current === '/learn' &&
        nextPath !== '/learn' &&
        learnEditorDirtyRef.current
      ) {
        setPendingRouteTransition(() => () => {
          learnEditorDirtyRef.current = false;
          setLearnEditorDirty(false);
          performNavigate(nextPath, true);
        });
        return;
      }
      performNavigate(nextPath, true);
    },
    [performNavigate]
  );

  useEffect(() => {
    const onPopState = (e: PopStateEvent) => {
      const nextPath = resolveRoute(window.location.pathname);
      if (expectedSilentPathRef.current !== null && nextPath === expectedSilentPathRef.current) {
        expectedSilentPathRef.current = null;
        return;
      }
      expectedSilentPathRef.current = null;

      const stateObj =
        e.state && typeof e.state === 'object'
          ? (e.state as Record<string, unknown>)
          : window.history.state && typeof window.history.state === 'object'
            ? (window.history.state as Record<string, unknown>)
            : null;
      const stampedIdx =
        stateObj && typeof stateObj.__colabHistIdx === 'number'
          ? stateObj.__colabHistIdx
          : null;

      let targetIdx: number | null = stampedIdx;
      if (targetIdx === null) {
        const curIdx = histIdxRef.current;
        if (curIdx > 0 && routeStackRef.current[curIdx - 1] === nextPath) {
          targetIdx = curIdx - 1;
        } else if (
          curIdx + 1 < routeStackRef.current.length &&
          routeStackRef.current[curIdx + 1] === nextPath
        ) {
          targetIdx = curIdx + 1;
        }
      }
      const delta = targetIdx !== null ? targetIdx - histIdxRef.current : 0;

      if (
        currentRouteRef.current === '/learn' &&
        nextPath !== '/learn' &&
        learnEditorDirtyRef.current
      ) {
        if (delta !== 0 && targetIdx !== null) {
          expectedSilentPathRef.current = '/learn';
          stepBrowserHistory(-delta);
          setPendingRouteTransition(() => () => {
            learnEditorDirtyRef.current = false;
            setLearnEditorDirty(false);
            histIdxRef.current = targetIdx;
            currentRouteRef.current = nextPath;
            setRoute(nextPath);
            clearTransientToasts();
            window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior });
            expectedSilentPathRef.current = nextPath;
            stepBrowserHistory(delta);
          });
        } else {
          window.history.replaceState({ __colabHistIdx: histIdxRef.current }, '', '/learn');
          setPendingRouteTransition(() => () => {
            learnEditorDirtyRef.current = false;
            setLearnEditorDirty(false);
            routeStackRef.current[histIdxRef.current] = nextPath;
            window.history.replaceState({ __colabHistIdx: histIdxRef.current }, '', nextPath);
            currentRouteRef.current = nextPath;
            setRoute(nextPath);
            clearTransientToasts();
            window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior });
          });
        }
        return;
      }

      if (targetIdx !== null) {
        histIdxRef.current = targetIdx;
      }
      currentRouteRef.current = nextPath;
      setRoute(nextPath);
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, [clearTransientToasts]);

  useEffect(() => {
    if (route !== '/learn' || !learnEditorDirty) return;
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = '';
    };
    window.addEventListener('beforeunload', onBeforeUnload);
    return () => window.removeEventListener('beforeunload', onBeforeUnload);
  }, [route, learnEditorDirty]);

  // Global Ctrl+K / Cmd+K Command Palette shortcut
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCmdOpen((open) => !open);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const mergeEvents = useCallback((incoming: EventLogItem[]) => {
    if (incoming.length === 0) return;
    setEvents((prev) => {
      const seen = new Set(prev.map((e) => `${e.id}-${e.message}-${e.created_at}`));
      const merged = [...prev];
      for (const ev of incoming) {
        const key = `${ev.id}-${ev.message}-${ev.created_at}`;
        if (!seen.has(key) && ev.message) {
          seen.add(key);
          merged.push(ev);
        }
      }
      return merged.slice(-250);
    });
  }, []);

  const fetchOverview = useCallback(
    async (forceRefresh = false) => {
      const epoch = authEpochRef.current;
      const seq = ++stateReqSeqRef.current;
      if (forceRefresh) {
        stateAbortRef.current?.abort();
      }
      const ctrl = new AbortController();
      stateAbortRef.current = ctrl;

      setRevalidating(true);
      try {
        const nextState = await api.getState(forceRefresh, ctrl.signal);
        if (
          ctrl.signal.aborted ||
          epoch !== authEpochRef.current ||
          seq !== stateReqSeqRef.current
        ) {
          return;
        }
        saveCachedOverviewState(nextState);
        if (nextState.user.mode && nextState.user.mode !== 'unknown') {
          setAuthPortalMode(nextState.user.mode);
        }
        if (nextState.user.login_url) {
          setAuthPortalLoginUrl(nextState.user.login_url);
        }
        setConnectionHealthy(true);
        setAuthRequired(false);
        setState(nextState);
        if (nextState.logs.length > 0) {
          mergeEvents(nextState.logs);
        }
      } catch (err) {
        if (
          ctrl.signal.aborted ||
          epoch !== authEpochRef.current ||
          seq !== stateReqSeqRef.current
        ) {
          return;
        }
        if (err instanceof ApiClientError && err.status === 401) {
          const dLoginUrl =
            typeof err.details?.login_url === 'string' ? err.details.login_url : null;
          const dMode = typeof err.details?.auth_mode === 'string' ? err.details.auth_mode : null;
          resetForUnauthenticated({ mode: dMode, loginUrl: dLoginUrl });
          return;
        }
        const errMsg = err instanceof Error ? err.message : 'Gateway unreachable';
        setConnectionHealthy(false);
        setState((prev) => ({
          ...prev,
          bootstrapped: false,
          mock_mode: null,
          usage: {
            ...prev.usage,
            stale: true,
            error: errMsg,
          },
        }));
      } finally {
        if (epoch === authEpochRef.current && seq === stateReqSeqRef.current) {
          setRevalidating(false);
        }
      }
    },
    [mergeEvents, resetForUnauthenticated]
  );

  // P1-1: Monotonic settings commit helper — NEVER lets delayed older PATCH/GET responses regress a newer revision!
  const commitAcknowledgedSettings = useCallback((incoming: AppSettings): boolean => {
    if (
      acknowledgedRevisionRef.current !== null &&
      incoming.revision < acknowledgedRevisionRef.current
    ) {
      return false;
    }
    if (incoming.auth_mode) {
      setAuthPortalMode(incoming.auth_mode);
    }
    acknowledgedRevisionRef.current = incoming.revision;
    acknowledgedSettingsSnapshotRef.current = incoming;
    setSettings((prev) => (prev && prev.revision > incoming.revision ? prev : incoming));
    return true;
  }, []);

  // P1-1 & NEW-5: Epoch-gated, non-cancelling settings reads reconciled monotonically via `commitAcknowledgedSettings`!
  const fetchSettings = useCallback(async () => {
    const epoch = authEpochRef.current;
    const seq = ++settingsReqSeqRef.current;
    const ctrl = new AbortController();
    settingsAbortRef.current = ctrl;

    try {
      const s = await api.getSettings(ctrl.signal);
      if (ctrl.signal.aborted || epoch !== authEpochRef.current) {
        return;
      }
      commitAcknowledgedSettings(s);
    } catch (err) {
      if (
        ctrl.signal.aborted ||
        epoch !== authEpochRef.current ||
        seq !== settingsReqSeqRef.current
      ) {
        return;
      }
      if (err instanceof ApiClientError && err.status === 401) {
        const dLoginUrl =
          typeof err.details?.login_url === 'string' ? err.details.login_url : null;
        const dMode = typeof err.details?.auth_mode === 'string' ? err.details.auth_mode : null;
        resetForUnauthenticated({ mode: dMode, loginUrl: dLoginUrl });
      }
    }
  }, [commitAcknowledgedSettings, resetForUnauthenticated]);

  // Initial load + periodic background state sync
  useEffect(() => {
    if (authRequired) return;
    void fetchOverview(false);
    void fetchSettings();
    const timer = window.setInterval(() => {
      if (!authRequired && document.visibilityState !== 'hidden') {
        void fetchOverview(false);
      }
    }, 3000);
    return () => window.clearInterval(timer);
  }, [authRequired, fetchOverview, fetchSettings]);

  // SSE /api/v1/events/stream subscription covering both `event: message` JSON and named domain events
  useEffect(() => {
    if (authRequired || typeof EventSource === 'undefined') {
      setSseConnected(false);
      return;
    }

    let es: EventSource | null = null;
    try {
      es = new EventSource('/api/v1/events/stream', { withCredentials: true });
    } catch {
      setSseConnected(false);
      return;
    }

    const handleFrame = (rawEvent: MessageEvent) => {
      if (!rawEvent.data) return;
      try {
        const parsed = JSON.parse(String(rawEvent.data)) as unknown;
        if (parsed && typeof parsed === 'object') {
          const obj = parsed as Record<string, unknown>;
          const evType = String(obj.type ?? obj.event_type ?? rawEvent.type ?? 'event');
          if (evType === 'ping' || obj.event === 'ping') return;
          const ev = normalizeEventLog({ ...obj, type: evType }, Date.now());
          if (ev.message) {
            mergeEvents([ev]);
          }
          if (
            evType.startsWith('session') ||
            evType.startsWith('recipe') ||
            evType.startsWith('job') ||
            evType.startsWith('watchdog')
          ) {
            void fetchOverview(false);
          } else if (evType === 'settings.updated') {
            void fetchSettings();
          }
        }
      } catch {
        // Non-JSON keepalive comment
      }
    };

    es.onopen = () => setSseConnected(true);
    es.onmessage = handleFrame;
    for (const named of DOMAIN_SSE_EVENTS) {
      es.addEventListener(named, handleFrame as EventListener);
    }
    es.onerror = () => {
      setSseConnected(false);
    };

    return () => {
      es?.close();
      setSseConnected(false);
    };
  }, [authRequired, mergeEvents, fetchOverview, fetchSettings]);

  // P0-2, P1-1 & NEW-5: Serialized OCC-preserving, monotonic, epoch-gated settings writer:
  // Explicit predecessor node status cascades conflicts transitively across arbitrary N-write queues (`15 -> 30 -> 60`),
  // and completed PATCHes NEVER abort newer in-flight `GET /api/v1/settings` reads!
  const enqueueSettingsPatch = useCallback(
    (patch: Partial<AppSettings>, options: SettingsPatchOptions = {}): Promise<AppSettings> => {
      const { revision: _callerRev, ...patchFields } = patch;
      const patchedKeys = Object.keys(patchFields) as MutableSettingKey[];
      const patchEpoch = authEpochRef.current;
      const callerBaseSnapshot = acknowledgedSettingsSnapshotRef.current;
      const callerExplicitBaseRev =
        options.baseRevision !== undefined ? options.baseRevision : null;

      // Link each patched key to its immediate pending predecessor node (if any) or direct base snapshot
      const predecessorByKey: Partial<Record<MutableSettingKey, QueuedSettingNode | null>> = {};
      const hadDirectBaseByKey: Partial<Record<MutableSettingKey, boolean>> = {};
      const directBaseValByKey: Partial<Record<MutableSettingKey, unknown>> = {};
      const myNodeByKey: Partial<Record<MutableSettingKey, QueuedSettingNode>> = {};

      for (const k of patchedKeys) {
        const existingNode = lastQueuedNodeByKeyRef.current[k];
        const pendingPred =
          existingNode && existingNode.status === 'pending' ? existingNode : null;
        predecessorByKey[k] = pendingPred;
        if (pendingPred === null) {
          hadDirectBaseByKey[k] = callerBaseSnapshot !== null;
          directBaseValByKey[k] = callerBaseSnapshot?.[k];
        }
        if (!options.strictFormConflict) {
          const myNode: QueuedSettingNode = {
            status: 'pending',
            expectedPostValue: patchFields[k],
          };
          myNodeByKey[k] = myNode;
          lastQueuedNodeByKeyRef.current[k] = myNode;
        }
      }

      const settleMyNodes = (outcome: 'succeeded' | 'failed') => {
        for (const k of patchedKeys) {
          const myNode = myNodeByKey[k];
          if (myNode) {
            myNode.status = outcome;
            if (lastQueuedNodeByKeyRef.current[k] === myNode) {
              delete lastQueuedNodeByKeyRef.current[k];
            }
          }
        }
      };

      const attachFreshConflict = (
        baseErr: unknown,
        freshSnap: AppSettings | null
      ): ApiClientError => {
        const conflictErr =
          baseErr instanceof ApiClientError && baseErr.status === 409
            ? baseErr
            : new ApiClientError(409, 'settings_conflict', t.settingsConflictErr);
        if (freshSnap) {
          (conflictErr as ApiClientError & { freshSettings?: AppSettings }).freshSettings =
            freshSnap;
        }
        return conflictErr;
      };

      const task = settingsQueueRef.current
        .catch(() => {})
        .then(async () => {
          let nodeOutcome: 'succeeded' | 'failed' = 'failed';
          try {
            if (patchEpoch !== authEpochRef.current) {
              throw new ApiClientError(409, 'auth_epoch_changed', 'Authentication epoch changed');
            }

            if (acknowledgedRevisionRef.current === null && callerExplicitBaseRev === null) {
              const initial = await api.getSettings();
              if (patchEpoch !== authEpochRef.current) {
                throw new ApiClientError(409, 'auth_epoch_changed', 'Authentication epoch changed');
              }
              commitAcknowledgedSettings(initial);
            }

            const latestSnap = acknowledgedSettingsSnapshotRef.current;

            // P0-2 TRANSITIVE PRE-DISPATCH CONFLICT CHECK:
            // 1) If ANY predecessor node for key `k` did not succeed (`status !== 'succeeded'`), abort BEFORE dispatch!
            // 2) If predecessor succeeded, verify no intervening SSE update changed `latestSnap[k]` from `pred.expectedPostValue`!
            // 3) If no predecessor existed, verify `latestSnap[k]` still matches `directBaseValByKey[k]`!
            if (!options.strictFormConflict) {
              const preDispatchConflict = patchedKeys.some((k) => {
                const pred = predecessorByKey[k] ?? null;
                if (pred !== null) {
                  if (pred.status !== 'succeeded') {
                    return true;
                  }
                  if (
                    latestSnap !== null &&
                    JSON.stringify(latestSnap[k]) !== JSON.stringify(pred.expectedPostValue)
                  ) {
                    return true;
                  }
                  return false;
                }
                return Boolean(
                  hadDirectBaseByKey[k] &&
                    latestSnap !== null &&
                    JSON.stringify(latestSnap[k]) !== JSON.stringify(directBaseValByKey[k])
                );
              });

              if (preDispatchConflict) {
                throw attachFreshConflict(null, latestSnap);
              }
            }

            // NEW-9: Capture effective predecessor-confirmed value at dispatch for each patched key
            // (NEVER compare against stale enqueue-time `callerBaseSnapshot` after a predecessor write modified the field!)
            const expectedAtDispatchByKey: Partial<Record<MutableSettingKey, unknown>> = {};
            const hadDispatchBaseByKey: Partial<Record<MutableSettingKey, boolean>> = {};
            for (const k of patchedKeys) {
              const pred = predecessorByKey[k] ?? null;
              if (pred !== null) {
                expectedAtDispatchByKey[k] = pred.expectedPostValue;
                hadDispatchBaseByKey[k] = true;
              } else if (latestSnap !== null) {
                expectedAtDispatchByKey[k] = latestSnap[k];
                hadDispatchBaseByKey[k] = true;
              } else if (callerBaseSnapshot !== null) {
                expectedAtDispatchByKey[k] = callerBaseSnapshot[k];
                hadDispatchBaseByKey[k] = true;
              } else {
                hadDispatchBaseByKey[k] = false;
              }
            }

            const targetRevision = callerExplicitBaseRev ?? acknowledgedRevisionRef.current;

            try {
              const updated = await api.patchSettings({
                ...patchFields,
                ...(targetRevision !== null ? { revision: targetRevision } : {}),
              });
              if (patchEpoch !== authEpochRef.current) {
                return updated;
              }
              commitAcknowledgedSettings(updated);
              nodeOutcome = 'succeeded';
              settleMyNodes('succeeded');
              if (options.refreshOverviewAfter) {
                await fetchOverview(false);
              }
              return acknowledgedSettingsSnapshotRef.current ?? updated;
            } catch (err) {
              if (patchEpoch !== authEpochRef.current) {
                throw err;
              }
              if (err instanceof ApiClientError && err.status === 401) {
                resetForUnauthenticated();
                throw err;
              }
              if (err instanceof ApiClientError && err.status === 409) {
                const fresh = await api.getSettings();
                if (patchEpoch !== authEpochRef.current) {
                  throw err;
                }
                commitAcknowledgedSettings(fresh);
                const authoritativeFresh = acknowledgedSettingsSnapshotRef.current ?? fresh;

                if (options.strictFormConflict) {
                  throw attachFreshConflict(err, authoritativeFresh);
                }

                const hasFieldConflict = patchedKeys.some(
                  (k) =>
                    !hadDispatchBaseByKey[k] ||
                    JSON.stringify(expectedAtDispatchByKey[k]) !==
                      JSON.stringify(authoritativeFresh[k])
                );

                if (hasFieldConflict) {
                  throw attachFreshConflict(err, authoritativeFresh);
                }

                const retried = await api.patchSettings({
                  ...patchFields,
                  revision: authoritativeFresh.revision,
                });
                if (patchEpoch !== authEpochRef.current) {
                  return retried;
                }
                commitAcknowledgedSettings(retried);
                nodeOutcome = 'succeeded';
                settleMyNodes('succeeded');
                if (options.refreshOverviewAfter) {
                  await fetchOverview(false);
                }
                return acknowledgedSettingsSnapshotRef.current ?? retried;
              }
              throw err;
            }
          } finally {
            // NEW-12: Guarantee terminal node settlement on EVERY success or rejection path!
            settleMyNodes(nodeOutcome);
          }
        });

      settingsQueueRef.current = task.catch(() => {});
      return task;
    },
    [commitAcknowledgedSettings, fetchOverview, resetForUnauthenticated, t.settingsConflictErr]
  );

  const handleToggleTheme = useCallback(() => {
    const next: ThemeMode = theme === 'dark' ? 'light' : 'dark';
    applyTheme(next);
    enqueueSettingsPatch({ theme: next }).catch((err) => {
      if (err instanceof ApiClientError && err.status === 409) {
        pushToast('warn', t.toggleThemeLabel, t.settingsConflictErr);
      } else {
        pushToast('error', t.toggleThemeLabel, err instanceof Error ? err.message : undefined);
      }
    });
  }, [theme, applyTheme, enqueueSettingsPatch, pushToast, t.toggleThemeLabel, t.settingsConflictErr]);

  const handleToggleLang = useCallback(() => {
    const next: Lang = lang === 'zh' ? 'en' : 'zh';
    applyLang(next);
    enqueueSettingsPatch({ language: next }).catch((err) => {
      if (err instanceof ApiClientError && err.status === 409) {
        pushToast('warn', t.toggleLangLabel, t.settingsConflictErr);
      } else {
        pushToast('error', t.toggleLangLabel, err instanceof Error ? err.message : undefined);
      }
    });
  }, [lang, applyLang, enqueueSettingsPatch, pushToast, t.toggleLangLabel, t.settingsConflictErr]);

  const handleChangeJuicerMode = useCallback(
    (mode: JuicerMode) => {
      if (state.usage.balance !== null) {
        const localJuicer = computeLocalJuicer(state.usage.balance, mode);
        setState((prev) => ({ ...prev, juicer: localJuicer }));
        api
          .calcJuicer(state.usage.balance, mode)
          .then((res) => {
            if (res && typeof res.lora_runs === 'number') {
              setState((prev) => ({ ...prev, juicer: { ...res, mode } }));
            }
          })
          .catch(() => {});
      }
      enqueueSettingsPatch({ juicer_mode: mode }).catch((err) => {
        if (err instanceof ApiClientError && err.status === 409) {
          pushToast('warn', t.juicerTitle, t.settingsConflictErr);
        } else {
          pushToast('error', t.juicerTitle, err instanceof Error ? err.message : undefined);
        }
      });
    },
    [state.usage.balance, enqueueSettingsPatch, pushToast, t.juicerTitle, t.settingsConflictErr]
  );

  const handlePatchSettingsQuick = useCallback(
    async (patch: Partial<AppSettings>) => {
      try {
        await enqueueSettingsPatch(patch, { refreshOverviewAfter: true });
      } catch (err) {
        if (err instanceof ApiClientError && err.status === 409) {
          pushToast('error', t.settingsTitle, t.settingsConflictErr);
        } else {
          pushToast('error', t.settingsTitle, err instanceof Error ? err.message : undefined);
        }
      }
    },
    [enqueueSettingsPatch, pushToast, t.settingsTitle, t.settingsConflictErr]
  );

  const handleSaveSettingsFromForm = useCallback(
    async (deltaPatch: Partial<AppSettings>, baseRevision: number | null): Promise<AppSettings> => {
      const updated = await enqueueSettingsPatch(deltaPatch, {
        baseRevision,
        strictFormConflict: true,
        refreshOverviewAfter: true,
      });
      pushToast('success', t.settingsSavedToast);
      return updated;
    },
    [enqueueSettingsPatch, pushToast, t.settingsSavedToast]
  );

  // P1-12: Authoritative budget reservations, available_to_commit ceiling, and quarter-hour floor
  const configuredDailyCap = settings ? settings.daily_cu_cap : state.usage.daily_cap;
  const configuredSessionCap = settings ? settings.session_cu_cap : state.usage.session_cap;

  const activeReservedCu = useMemo<number>(() => {
    if (typeof state.usage.active_reserved === 'number') {
      return Math.max(0, state.usage.active_reserved);
    }
    const byId = new Map<string, SessionRecord>();
    for (const s of state.sessions) {
      byId.set(s.id, s);
    }
    if (state.active_session && !byId.has(state.active_session.id)) {
      byId.set(state.active_session.id, state.active_session);
    }
    let reserved = 0;
    for (const s of byId.values()) {
      if (s.external_unmanaged) continue;
      if (!BILLABLE_SESSION_STATUSES.has(s.status.toUpperCase())) continue;
      const fallbackCap = configuredSessionCap ?? Math.max(s.cu_used, s.rate_per_hour);
      const effectiveCap = s.cu_cap !== null ? Math.max(s.cu_used, s.cu_cap) : fallbackCap;
      reserved += Math.max(0, effectiveCap - s.cu_used);
    }
    return Number(reserved.toFixed(4));
  }, [state.usage.active_reserved, state.sessions, state.active_session, configuredSessionCap]);

  const reconstructedAvailableBalance = useMemo<number | null>(() => {
    if (state.usage.balance === null) return null;
    return Math.max(0, Number((state.usage.balance - activeReservedCu).toFixed(4)));
  }, [state.usage.balance, activeReservedCu]);

  const authoritativeAvailableToCommit = useMemo<number | null>(() => {
    const serverCommit =
      typeof state.usage.available_to_commit === 'number' &&
      Number.isFinite(state.usage.available_to_commit)
        ? Math.max(0, state.usage.available_to_commit)
        : null;
    if (serverCommit !== null && reconstructedAvailableBalance !== null) {
      return Math.min(serverCommit, reconstructedAvailableBalance);
    }
    return serverCommit ?? reconstructedAvailableBalance;
  }, [state.usage.available_to_commit, reconstructedAvailableBalance]);

  const remainingDailyBudget = useMemo<number | null>(() => {
    if (configuredDailyCap === null) return null;
    const reconstructedDaily = Math.max(
      0,
      Number((configuredDailyCap - state.usage.daily_used - activeReservedCu).toFixed(4))
    );
    if (authoritativeAvailableToCommit !== null) {
      return Math.min(reconstructedDaily, authoritativeAvailableToCommit);
    }
    return reconstructedDaily;
  }, [configuredDailyCap, state.usage.daily_used, activeReservedCu, authoritativeAvailableToCommit]);

  // Start GPU Cost-Preview Modal computations (ALL hooks kept strictly above conditional return!)
  const startGpuSpec = useMemo(
    () => (startModalGpu ? getGpuSpec(startModalGpu) : null),
    [startModalGpu]
  );

  const minQuarterCharge = useMemo<number>(
    () => (startGpuSpec ? Number((startGpuSpec.rate_per_hour * 0.25).toFixed(4)) : 0.25),
    [startGpuSpec]
  );

  const parsedStartCap = Math.max(0, Number(startCapInput) || 0);
  const autoFallbackEnabled = settings ? settings.auto_fallback : true;

  // P1-13 & Product P1-03: Single authoritative fallback chain shared by Cockpit, Start Modal, and POST /api/v1/gpu/start
  const effectiveFallbackChain = useMemo<AcceleratorId[]>(
    () =>
      resolveEffectiveFallbackChain(startModalGpu ?? selectedGpu, settings, {
        minVramGb: startMinVramGb > 0 ? startMinVramGb : null,
        requireBf16: startRequireBf16,
      }),
    [startModalGpu, selectedGpu, settings, startMinVramGb, startRequireBf16]
  );

  const vramFloorOptions = useMemo<number[]>(
    () =>
      Array.from(new Set<number>([...BASE_VRAM_FLOOR_OPTIONS, startMinVramGb])).sort(
        (a, b) => a - b
      ),
    [startMinVramGb]
  );

  const effectiveFallbackPreview = useMemo<string[]>(() => {
    return effectiveFallbackChain.map((id) => {
      const spec = getGpuSpec(id);
      return `${spec.id} (${formatCu(spec.rate_per_hour)} CU${t.perHour})`;
    });
  }, [effectiveFallbackChain, t.perHour]);

  const startTargetSatisfiesConstraints = useMemo<boolean>(() => {
    if (!startModalGpu) return true;
    return gpuSupportsAcceleratorConstraints(startModalGpu, {
      minVramGb: startMinVramGb > 0 ? startMinVramGb : null,
      requireBf16: startRequireBf16,
    });
  }, [startModalGpu, startMinVramGb, startRequireBf16]);

  // P0-10: Detect if server mode or instance_id changed after opening the confirmation modal!
  const startIdentityDrifted = Boolean(
    startModalGpu !== null &&
      startFrozenIdentity !== null &&
      (state.mock_mode !== startFrozenIdentity.mockMode ||
        state.instance_id !== startFrozenIdentity.instanceId)
  );

  const navItems = useMemo<
    {
      path: RoutePath;
      label: string;
      shortLabel: string;
      icon: React.FC<{ className?: string }>;
      testId: string;
    }[]
  >(
    () => [
      { path: '/', label: t.navCockpit, shortLabel: t.navCockpitShort, icon: Cpu, testId: 'nav-cockpit' },
      { path: '/tools', label: t.navTools, shortLabel: t.navToolsShort, icon: Rocket, testId: 'nav-tools' },
      { path: '/queue', label: t.navQueue, shortLabel: t.navQueueShort, icon: ListOrdered, testId: 'nav-queue' },
      { path: '/learn', label: t.navLearn, shortLabel: t.navLearnShort, icon: GraduationCap, testId: 'nav-learn' },
      {
        path: '/analytics',
        label: t.navAnalytics,
        shortLabel: t.navAnalyticsShort,
        icon: BarChart3,
        testId: 'nav-analytics',
      },
    ],
    [
      t.navCockpit,
      t.navCockpitShort,
      t.navTools,
      t.navToolsShort,
      t.navQueue,
      t.navQueueShort,
      t.navLearn,
      t.navLearnShort,
      t.navAnalytics,
      t.navAnalyticsShort,
    ]
  );

  // Start GPU Cost-Preview Modal Flow (freezes confirmation identity on open!)
  const openStartGpuModal = useCallback(
    (gpu: AcceleratorId, opts?: StartModalOptions) => {
      if (!canAllocateGpu) return;
      setSelectedGpu(gpu);
      const spec = getGpuSpec(gpu);
      const minFloor = Number((spec.rate_per_hour * 0.25).toFixed(4));

      let defaultCap = configuredSessionCap ?? 20;
      if (remainingDailyBudget !== null && remainingDailyBudget >= 0) {
        defaultCap = Math.min(defaultCap, remainingDailyBudget);
      }
      if (authoritativeAvailableToCommit !== null && authoritativeAvailableToCommit >= 0) {
        defaultCap = Math.min(defaultCap, authoritativeAvailableToCommit);
      }

      const initialCap =
        defaultCap >= minFloor
          ? Number(defaultCap.toFixed(2))
          : Number(Math.max(minFloor, defaultCap).toFixed(2));

      setStartFrozenIdentity({
        mockMode: state.mock_mode,
        instanceId: state.instance_id,
      });
      if (opts?.minVramGb !== undefined) {
        setStartMinVramGb(opts.minVramGb > 0 ? opts.minVramGb : 0);
      }
      if (opts?.requireBf16 !== undefined) {
        setStartRequireBf16(Boolean(opts.requireBf16));
      }
      setStartAllowScheduler(Boolean(opts?.allowScheduler));
      setStartCapInput(String(initialCap));
      setStartCapError(null);
      startIdempotencyKeyRef.current = generateIdempotencyKey(`gpu-start-${gpu}`);
      setStartModalGpu(gpu);
    },
    [
      canAllocateGpu,
      configuredSessionCap,
      remainingDailyBudget,
      authoritativeAvailableToCommit,
      state.mock_mode,
      state.instance_id,
    ]
  );

  const activeRunningConflict = Boolean(
    startModalGpu &&
      state.active_session &&
      BILLABLE_SESSION_STATUSES.has(state.active_session.status.toUpperCase()) &&
      state.active_session.accelerator.toUpperCase() !== startModalGpu
  );

  const handleConfirmStartGpu = async () => {
    if (!startModalGpu || !startGpuSpec || startBusy || !canAllocateGpu || !startFrozenIdentity) {
      return;
    }
    if (startIdentityDrifted) {
      setStartCapError(t.startModalIdentityChangedErr);
      return;
    }
    if (!startTargetSatisfiesConstraints) {
      setStartCapError(t.startModalConstraintMismatchErr);
      return;
    }

    const capVal = Number(startCapInput);
    const maxByCommit = authoritativeAvailableToCommit ?? Infinity;
    const maxByBalance = reconstructedAvailableBalance ?? Infinity;
    const maxByDaily = remainingDailyBudget ?? Infinity;
    const maxBySessionSetting = configuredSessionCap ?? Infinity;
    const maxAllowed = Math.min(maxByCommit, maxByBalance, maxByDaily, maxBySessionSetting);

    if (
      !Number.isFinite(capVal) ||
      capVal <= 0 ||
      capVal + 1e-9 < minQuarterCharge ||
      capVal - 1e-9 > maxAllowed
    ) {
      setStartCapError(t.startModalCapError);
      return;
    }

    setStartBusy(true);
    setStartCapError(null);
    try {
      const dispatchChain: AcceleratorId[] =
        effectiveFallbackChain.length > 0 ? effectiveFallbackChain : [startModalGpu];
      const res = await api.startGpu(
        {
          accelerator: startModalGpu,
          session_name: 'main',
          high_mem: startModalGpu !== 'T4',
          auto_fallback: autoFallbackEnabled && dispatchChain.length > 1,
          fallback_chain: dispatchChain,
          min_vram_gb: startMinVramGb > 0 ? startMinVramGb : null,
          require_bf16: startRequireBf16,
          allow_scheduler: startAllowScheduler,
          cu_cap: Number(capVal.toFixed(4)),
          expected_mock_mode: startFrozenIdentity.mockMode,
          expected_instance_id: startFrozenIdentity.instanceId,
          confirmed: true,
        },
        startIdempotencyKeyRef.current
      );
      setStartModalGpu(null);
      setStartFrozenIdentity(null);
      if (res.fallback_used && res.actual_accelerator) {
        pushToast(
          'warn',
          `${t.startFallbackUsedToast} ${res.actual_accelerator}`,
          `${res.requested_accelerator} → ${res.actual_accelerator}`
        );
      }
      await fetchOverview(true);
    } catch (err) {
      if (err instanceof ApiClientError && err.status === 401) {
        resetForUnauthenticated();
        return;
      }
      if (err instanceof ApiClientError && err.status >= 400) {
        startIdempotencyKeyRef.current = generateIdempotencyKey(`gpu-start-${startModalGpu}`);
        if (err.status === 409) {
          void fetchOverview(true);
        }
      }
      const msg = err instanceof Error ? err.message : 'Allocation failed';
      setStartCapError(msg);
      pushToast('error', startModalGpu, msg);
    } finally {
      setStartBusy(false);
    }
  };

  const handleConfirmStopSession = async () => {
    if (!stopSessionId || stopBusy) return;
    setStopBusy(true);
    try {
      await api.stopGpu(stopSessionId);
      setStopSessionId(null);
    } catch (err) {
      setStopSessionId(null);
      pushToast('warn', t.statusCleanupPending, err instanceof Error ? err.message : undefined, {
        key: 'cleanup-pending-alert',
        persistent: true,
        actionLabel: t.emergencyRetryAction,
        onAction: () => setEmergencyOpen(true),
      });
    } finally {
      await fetchOverview(true);
      setStopBusy(false);
    }
  };

  const handleConfirmEmergencyStop = async () => {
    if (emergencyBusy) return;
    setEmergencyBusy(true);
    try {
      const res = await api.stopAllGpus();
      setEmergencyOpen(false);
      if (!res.ok || res.cleanup_pending_count > 0) {
        pushToast(
          'error',
          `${t.emergencyPartialWarn} ${res.cleanup_pending_count}`,
          res.error ?? undefined,
          {
            key: 'emergency-stop-alert',
            persistent: true,
            actionLabel: t.emergencyRetryAction,
            onAction: () => setEmergencyOpen(true),
          }
        );
      } else {
        dismissPersistentByKey('emergency-stop-alert');
        dismissPersistentByKey('cleanup-pending-alert');
        pushToast('warn', t.toastStoppedAll);
      }
      await fetchOverview(true);
    } catch (err) {
      pushToast(
        'error',
        t.emergencyStopBtn,
        err instanceof Error ? err.message : undefined,
        {
          key: 'emergency-stop-alert',
          persistent: true,
          actionLabel: t.emergencyRetryAction,
          onAction: () => setEmergencyOpen(true),
        }
      );
      await fetchOverview(true);
    } finally {
      setEmergencyBusy(false);
    }
  };

  // P1-17 & NEW-10: Confirm dirty JSONL discard before voluntary sign-out, and verify session invalidation via /api/v1/auth/me!
  const executeSignOut = async () => {
    const priorMode = state.user.mode;
    const priorLoginUrl = state.user.login_url ?? authPortalLoginUrl;
    try {
      const res = await api.logout();
      if (!res.ok) {
        pushToast('error', t.signOutBtn, t.signOutFailedErr, {
          key: 'signout-failed-alert',
          persistent: true,
        });
        return;
      }

      let sessionInvalidated = false;
      try {
        const checkUser = await api.getAuthMe();
        sessionInvalidated = !checkUser || checkUser.mode === 'none';
      } catch (verifyErr) {
        if (verifyErr instanceof ApiClientError && verifyErr.status === 401) {
          sessionInvalidated = true;
        } else {
          pushToast(
            'error',
            t.signOutBtn,
            verifyErr instanceof Error ? verifyErr.message : t.signOutFailedErr,
            { key: 'signout-failed-alert', persistent: true }
          );
          return;
        }
      }

      if (priorMode !== 'plugin') {
        if (!sessionInvalidated) {
          pushToast('error', t.signOutBtn, t.signOutFailedErr, {
            key: 'signout-failed-alert',
            persistent: true,
          });
          return;
        }
        resetForUnauthenticated({ mode: 'token', loginUrl: null });
        return;
      }

      // External plugin mode: honor verified invalidation or explicit upstream IdP logout redirect
      const pluginRedirect = res.redirect_url || res.login_url || priorLoginUrl || null;
      if (!sessionInvalidated && !res.redirect_url) {
        pushToast('error', t.signOutBtn, t.signOutFailedErr, {
          key: 'signout-failed-alert',
          persistent: true,
        });
        return;
      }
      if (
        pluginRedirect &&
        (pluginRedirect.startsWith('/') ||
          pluginRedirect.startsWith('https://') ||
          pluginRedirect.startsWith('http://'))
      ) {
        clearCachedOverviewState();
        window.location.assign(pluginRedirect);
        return;
      }
      resetForUnauthenticated({ mode: 'plugin', loginUrl: priorLoginUrl });
    } catch (err) {
      pushToast(
        'error',
        t.signOutBtn,
        err instanceof Error ? err.message : t.signOutFailedErr,
        { key: 'signout-failed-alert', persistent: true }
      );
    }
  };

  const handleRequestSignOut = () => {
    if (currentRouteRef.current === '/learn' && learnEditorDirtyRef.current) {
      setPendingRouteTransition(() => () => {
        learnEditorDirtyRef.current = false;
        setLearnEditorDirty(false);
        void executeSignOut();
      });
      return;
    }
    void executeSignOut();
  };

  // NOTE: ZERO hooks may appear below this conditional return!
  if (authRequired) {
    return (
      <TokenLoginView
        t={t}
        theme={theme}
        lang={lang}
        authMode={authPortalMode}
        externalLoginUrl={authPortalLoginUrl}
        onToggleTheme={handleToggleTheme}
        onToggleLang={handleToggleLang}
        onAuthenticated={() => {
          authEpochRef.current += 1;
          setAuthRequired(false);
          void fetchOverview(true);
          void fetchSettings();
        }}
      />
    );
  }

  const headerBalanceFullTitle = `${t.cuBalanceLabel}: ${formatCu(state.usage.balance)} CU · ${t.burnRateLabel}: ${formatCu(state.usage.rate_per_hour)} CU${t.perHour}`;

  const connectionDotClass =
    !connectionHealthy || Boolean(state.usage.error)
      ? 'bg-[#FB7185]'
      : state.usage.stale || state.usage.balance === null || !state.bootstrapped
        ? 'bg-[#FBBF24]'
        : revalidating
          ? 'bg-[#22D3EE] animate-pulse'
          : 'bg-[#34D399]';

  const connectionDotLabel =
    !connectionHealthy || Boolean(state.usage.error)
      ? (state.usage.error ?? t.offlineStaleBadge)
      : state.usage.stale || state.usage.balance === null || !state.bootstrapped
        ? t.staleBadge
        : revalidating
          ? t.revalidating
          : t.liveConnected;

  return (
    <div className="min-h-dvh lab-canvas text-lab-primary flex flex-col max-w-full overflow-x-clip">
      <div className="flex flex-1 min-h-dvh max-w-full">
        {/* Persistent Desktop Sidebar (216px, collapsible) */}
        <aside
          aria-label={t.cmdGroupNav}
          style={{ width: sidebarCollapsed ? '72px' : '216px' }}
          className="hidden lg:flex flex-col justify-between shrink-0 border-r lab-surface sticky top-0 h-dvh z-30 transition-[width] duration-150"
        >
          <div className="p-3 space-y-4">
            <div className="flex items-center justify-between gap-2 px-1">
              <a
                href="/"
                aria-label={t.appName}
                title={`${t.appName} — ${t.appSubtitle}`}
                onClick={(e) => {
                  if (!e.metaKey && !e.ctrlKey) {
                    e.preventDefault();
                    navigate('/');
                  }
                }}
                className="flex items-center gap-2.5 min-w-0 min-h-11"
              >
                <div className="w-9 h-9 rounded-xl badge-cyan flex items-center justify-center font-mono font-bold text-xs shrink-0">
                  CU
                </div>
                {!sidebarCollapsed && (
                  <div className="min-w-0">
                    <div className="text-sm font-bold text-lab-primary truncate">{t.appName}</div>
                    <div className="text-[11px] text-lab-secondary truncate">{t.appSubtitle}</div>
                  </div>
                )}
              </a>
            </div>

            <nav className="space-y-1" aria-label={t.cmdGroupNav}>
              {navItems.map((item) => {
                const Icon = item.icon;
                const active = route === item.path;
                return (
                  <a
                    key={item.path}
                    href={item.path}
                    data-testid={item.testId}
                    aria-label={item.label}
                    title={item.label}
                    aria-current={active ? 'page' : undefined}
                    onClick={(e) => {
                      if (!e.metaKey && !e.ctrlKey && e.button === 0) {
                        e.preventDefault();
                        navigate(item.path);
                      }
                    }}
                    className={`min-h-11 px-3 rounded-xl flex items-center gap-3 text-xs font-semibold transition-colors ${
                      active
                        ? 'badge-cyan'
                        : 'text-lab-secondary hover:text-lab-primary border border-transparent'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    {!sidebarCollapsed && <span className="truncate">{item.label}</span>}
                  </a>
                );
              })}
            </nav>
          </div>

          <div className="p-3 border-t space-y-2 mb-11">
            {!sidebarCollapsed && (
              <div className="lab-elevated rounded-xl p-2.5 text-[11px] space-y-1">
                <div
                  className={`flex items-center gap-1.5 font-semibold ${
                    !connectionHealthy || Boolean(state.usage.error)
                      ? 'text-accent-rose'
                      : !canAllocateGpu
                        ? 'text-accent-amber'
                        : 'text-accent-emerald'
                  }`}
                >
                  <ShieldCheck className="w-3.5 h-3.5 shrink-0" />
                  <span className="truncate">
                    {!connectionHealthy || Boolean(state.usage.error)
                      ? t.offlineStaleBadge
                      : !canAllocateGpu
                        ? state.usage.stale
                          ? t.staleBadge
                          : t.verifyingModeBadge
                        : state.mock_mode
                          ? t.mockSimulatorBadge
                          : t.guardrailsArmedBadge}
                  </span>
                </div>
                <div className="font-mono tabular-nums text-lab-secondary">
                  {t.dailyCapShort}: {formatCu(state.usage.daily_used)} /{' '}
                  {configuredDailyCap !== null
                    ? `${formatCu(configuredDailyCap)} CU`
                    : t.unlimitedLabel}
                </div>
              </div>
            )}

            <button
              type="button"
              onClick={() => setSidebarCollapsed((c) => !c)}
              aria-label={sidebarCollapsed ? t.expandSidebar : t.collapseSidebar}
              title={sidebarCollapsed ? t.expandSidebar : t.collapseSidebar}
              className="btn-surface w-full min-h-11 min-w-11 rounded-xl inline-flex items-center justify-center gap-2 text-xs text-lab-secondary"
            >
              {sidebarCollapsed ? (
                <ChevronRight className="w-4 h-4" />
              ) : (
                <>
                  <ChevronLeft className="w-4 h-4" />
                  <span>{t.collapseSidebar}</span>
                </>
              )}
            </button>
          </div>
        </aside>

        {/* Main Column */}
        <div className="flex-1 min-w-0 flex flex-col">
          {/* Top Header (60px) */}
          <header
            data-testid="top-header"
            className="sticky top-0 z-30 h-[60px] px-2 sm:px-5 border-b lab-surface flex items-center justify-between gap-1.5 sm:gap-2"
          >
            {/* Left: Live dot + Cached CU balance + Burn rate + Active GPU badge */}
            <div className="flex items-center gap-2 sm:gap-3 min-w-0 flex-1">
              <span
                role="img"
                aria-label={connectionDotLabel}
                title={connectionDotLabel}
                data-testid="header-connection-dot"
                className={`w-2.5 h-2.5 rounded-full shrink-0 ${connectionDotClass}`}
              />

              <div className="min-w-0 flex items-center gap-2 sm:gap-3">
                <div
                  title={headerBalanceFullTitle}
                  aria-label={headerBalanceFullTitle}
                  className="font-mono tabular-nums leading-tight min-w-0"
                >
                  <div className="text-xs sm:text-sm font-bold text-lab-primary truncate">
                    {formatCu(state.usage.balance)}{' '}
                    <span className="text-[11px] font-normal text-lab-secondary">CU</span>
                  </div>
                  <div
                    className={`text-[10px] sm:text-[11px] truncate ${
                      state.usage.rate_per_hour > 0 ? 'text-accent-amber' : 'text-accent-emerald'
                    }`}
                  >
                    {formatCu(state.usage.rate_per_hour)} CU{t.perHour}
                  </div>
                </div>

                <span
                  className={`hidden md:inline-flex items-center gap-1.5 text-xs font-mono px-2.5 py-1 rounded-full shrink-0 ${
                    state.active_session && state.active_session.status.toUpperCase() !== 'STOPPED'
                      ? 'badge-cyan'
                      : 'badge-emerald'
                  }`}
                >
                  <Cpu className="w-3.5 h-3.5" />
                  <span>
                    {state.active_session && state.active_session.status.toUpperCase() !== 'STOPPED'
                      ? `${state.active_session.accelerator} · ${state.active_session.status}`
                      : t.activeGpuNone}
                  </span>
                </span>
              </div>
            </div>

            {/* Right: Ctrl+K, Lang Toggle, Theme Toggle, Sign Out, Emergency Stop All */}
            <div className="flex items-center gap-1 sm:gap-2 shrink-0">
              <button
                type="button"
                onClick={() => setCmdOpen(true)}
                aria-label={t.cmdPaletteBtn}
                title={t.cmdPaletteBtn}
                data-testid="cmd-palette-trigger"
                className="btn-surface min-h-11 min-w-11 px-2.5 sm:px-3 rounded-lg text-xs inline-flex items-center justify-center gap-1.5"
              >
                <Command className="w-4 h-4 text-accent-cyan" />
                <span className="hidden xl:inline text-lab-secondary">{t.cmdPaletteBtn}</span>
                <kbd className="hidden md:inline font-mono text-[10px] px-1.5 py-0.5 rounded lab-canvas text-lab-muted">
                  Ctrl K
                </kbd>
              </button>

              <button
                type="button"
                onClick={handleToggleLang}
                aria-label={t.toggleLangLabel}
                title={t.toggleLangLabel}
                data-testid="lang-toggle"
                className="btn-surface min-h-11 min-w-11 px-2 rounded-lg text-xs font-bold inline-flex items-center justify-center gap-1"
              >
                <Languages className="w-3.5 h-3.5 text-accent-cyan hidden sm:inline" />
                <span>{lang === 'zh' ? 'EN' : '中文'}</span>
              </button>

              <button
                type="button"
                onClick={handleToggleTheme}
                aria-label={t.toggleThemeLabel}
                title={t.toggleThemeLabel}
                data-testid="theme-toggle"
                className="btn-surface min-h-11 min-w-11 inline-flex items-center justify-center rounded-lg"
              >
                {theme === 'dark' ? (
                  <Sun className="w-4 h-4 text-accent-amber" />
                ) : (
                  <Moon className="w-4 h-4 text-lab-primary" />
                )}
              </button>

              {state.user.can_logout && (
                <button
                  type="button"
                  onClick={handleRequestSignOut}
                  aria-label={t.signOutBtn}
                  title={t.signOutBtn}
                  data-testid="sign-out-btn"
                  className="btn-surface inline-flex min-h-11 min-w-11 items-center justify-center rounded-lg"
                >
                  <LogOut className="w-4 h-4" />
                </button>
              )}

              <button
                type="button"
                onClick={() => setEmergencyOpen(true)}
                aria-label={t.emergencyStopBtn}
                title={t.emergencyStopBtn}
                data-testid="emergency-stop-btn"
                className="btn-danger-rose min-h-11 min-w-11 px-2.5 sm:px-3.5 rounded-lg text-xs inline-flex items-center justify-center gap-1.5"
              >
                <OctagonAlert className="w-4 h-4 shrink-0" />
                <span className="hidden sm:inline">{t.emergencyStopBtn}</span>
              </button>
            </div>
          </header>

          {/* Active Route View Content (reserves full expanded drawer + mobile nav height when open) */}
          <main
            className={`flex-1 w-full max-w-7xl mx-auto p-3.5 sm:p-6 min-w-0 ${
              terminalOpen ? 'pb-[420px] lg:pb-[350px]' : 'pb-32 lg:pb-20'
            }`}
          >
            {route === '/' && (
              <CockpitView
                state={state}
                settings={settings}
                effectiveFallbackChain={effectiveFallbackChain}
                canAllocateGpu={canAllocateGpu}
                connectionHealthy={usageAuthoritative}
                lang={lang}
                t={t}
                selectedGpu={selectedGpu}
                onSelectGpu={setSelectedGpu}
                onOpenStartModal={(gpu) => openStartGpuModal(gpu)}
                onOpenStopModal={(sid) => setStopSessionId(sid)}
                onOpenEmergencyStop={() => setEmergencyOpen(true)}
                onChangeJuicerMode={handleChangeJuicerMode}
                onPatchSettingsQuick={handlePatchSettingsQuick}
                onReconnectTunnel={async () => {
                  try {
                    await api.restartTunnel(state.active_session?.name ?? 'main');
                    pushToast('success', t.toastTunnelOk);
                    void fetchOverview(true);
                  } catch (err) {
                    pushToast(
                      'error',
                      t.actionReconnectTunnel,
                      err instanceof Error ? err.message : undefined
                    );
                  }
                }}
                onRunExecPreset={async (preset) => {
                  try {
                    const res = await api.execPreset(
                      preset,
                      state.active_session?.name ?? 'main'
                    );
                    return res.output;
                  } catch (err) {
                    return err instanceof Error ? err.message : 'Execution failed';
                  }
                }}
                onRefreshState={() => void fetchOverview(true)}
              />
            )}

            {route === '/tools' && (
              <ToolsView
                state={state}
                lang={lang}
                t={t}
                selectedGpu={selectedGpu}
                onSelectGpu={setSelectedGpu}
                onRequestStartGpu={(gpu, opts) => {
                  navigate('/');
                  openStartGpuModal(gpu, opts);
                }}
                quickDeployRecipeId={quickDeployRecipeId}
                onClearQuickDeploy={() => setQuickDeployRecipeId(null)}
                onRecipeLaunched={() => void fetchOverview(true)}
                onNotifyError={(title, detail) => pushToast('error', title, detail)}
              />
            )}

            {route === '/queue' && (
              <QueueView
                state={state}
                canAllocateGpu={canAllocateGpu}
                t={t}
                onRequestStartWorkerGpu={(gpu) =>
                  openStartGpuModal(gpu, { allowScheduler: true })
                }
                onQueueChanged={() => {
                  void fetchOverview(false);
                  void fetchSettings();
                }}
                onToastSuccess={(msg) => pushToast('success', msg)}
                onToastError={(title, detail) => pushToast('error', title, detail)}
              />
            )}

            {route === '/learn' && (
              <LearnView
                lang={lang}
                t={t}
                onToastSuccess={(msg) => pushToast('success', msg)}
                onToastError={(title, detail) => pushToast('error', title, detail)}
                onDirtyStateChange={(dirty) => {
                  learnEditorDirtyRef.current = dirty;
                  setLearnEditorDirty(dirty);
                }}
              />
            )}

            {route === '/analytics' && (
              <AnalyticsView
                state={state}
                settings={settings}
                theme={theme}
                lang={lang}
                t={t}
                onSaveSettings={handleSaveSettingsFromForm}
                onNoChangesNotify={() => pushToast('info', t.settingsNoChangesToast)}
                onSetTheme={applyTheme}
                onSetLang={applyLang}
              />
            )}
          </main>
        </div>
      </div>

      {/* Persistent Collapsible Live Terminal & SSE Event Drawer */}
      <TerminalDrawer
        open={terminalOpen}
        onToggle={() => setTerminalOpen((o) => !o)}
        events={events}
        sseConnected={sseConnected}
        t={t}
        onCopiedToast={() => pushToast('info', t.toastCopied)}
        onCopyFailedToast={() => pushToast('warn', t.toastCopyFailed)}
      />

      {/* Mobile 5-Item Bottom Tab Bar (>=44px touch targets, full accessible names, zero overflow) */}
      <nav
        aria-label={t.cmdGroupNav}
        data-testid="mobile-bottom-nav"
        className="lg:hidden fixed bottom-0 left-0 right-0 h-16 z-40 border-t lab-surface grid grid-cols-5 px-1"
      >
        {navItems.map((item) => {
          const Icon = item.icon;
          const active = route === item.path;
          return (
            <a
              key={item.path}
              href={item.path}
              data-testid={`mobile-${item.testId}`}
              aria-label={item.label}
              title={item.label}
              aria-current={active ? 'page' : undefined}
              onClick={(e) => {
                if (!e.metaKey && !e.ctrlKey && e.button === 0) {
                  e.preventDefault();
                  navigate(item.path);
                }
              }}
              className={`min-h-[48px] min-w-[44px] my-auto rounded-lg flex flex-col items-center justify-center gap-0.5 px-1 ${
                active ? 'text-accent-cyan font-bold' : 'text-lab-secondary'
              }`}
            >
              <Icon className="w-4 h-4 shrink-0" />
              <span className="text-[11px] leading-tight truncate max-w-full">
                {item.shortLabel}
              </span>
            </a>
          );
        })}
      </nav>

      {/* Start GPU Cost-Preview Confirmation Modal (Cancel-first initial focus) */}
      <Modal
        open={startModalGpu !== null}
        onClose={() => {
          if (!startBusy) {
            setStartModalGpu(null);
            setStartFrozenIdentity(null);
          }
        }}
        title={t.startModalTitle}
        subtitle={t.startModalSubtitle}
        closeLabel={t.closeDialogLabel}
        testId="start-gpu-modal"
        footer={
          <>
            <button
              type="button"
              data-autofocus="true"
              disabled={startBusy}
              onClick={() => {
                setStartModalGpu(null);
                setStartFrozenIdentity(null);
              }}
              data-testid="cancel-start-gpu-btn"
              className="btn-surface min-h-11 px-4 rounded-lg text-xs font-semibold"
            >
              {t.modalCancelBtn}
            </button>
            <button
              type="button"
              disabled={
                startBusy ||
                !canAllocateGpu ||
                activeRunningConflict ||
                startIdentityDrifted ||
                !startTargetSatisfiesConstraints
              }
              onClick={handleConfirmStartGpu}
              data-testid="confirm-start-gpu-btn"
              className="btn-primary-cyan min-h-11 px-4 rounded-lg text-xs inline-flex items-center gap-2"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              <span>{startBusy ? t.startModalAllocatingBtn : t.startModalConfirmBtn}</span>
            </button>
          </>
        }
      >
        {startGpuSpec && (
          <div className="space-y-4 text-xs">
            <div className="lab-elevated rounded-xl p-4 space-y-2.5 font-mono tabular-nums">
              <div className="flex items-center justify-between gap-2">
                <span className="text-lab-secondary">{t.startModalAccelerator}</span>
                <span className="font-bold text-sm text-lab-primary">
                  {startGpuSpec.id} · {startGpuSpec.name} ({startGpuSpec.vram_gb} GB)
                </span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-lab-secondary">{t.startModalHourlyRate}</span>
                <span className="font-bold text-accent-cyan">
                  {formatCu(startGpuSpec.rate_per_hour)} CU{t.perHour}
                </span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-lab-secondary">{t.startModalMinQuarterCharge}</span>
                <span>{formatCu(minQuarterCharge)} CU</span>
              </div>
              {activeReservedCu > 0 && (
                <div className="flex items-center justify-between gap-2">
                  <span className="text-lab-secondary">{t.startModalActiveReserved}</span>
                  <span className="text-accent-amber">{formatCu(activeReservedCu)} CU</span>
                </div>
              )}
              <div className="flex items-center justify-between gap-2">
                <span className="text-lab-secondary">{t.startModalRemainingDaily}</span>
                <span>
                  {remainingDailyBudget !== null
                    ? `${formatCu(remainingDailyBudget)} CU`
                    : t.unlimitedLabel}
                </span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-lab-secondary">{t.startModalProjected1h}</span>
                <span>{formatCu(startGpuSpec.rate_per_hour)} CU</span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-lab-secondary">{t.startModalProjected4h}</span>
                <span>{formatCu(startGpuSpec.rate_per_hour * 4)} CU</span>
              </div>
              <div className="flex items-center justify-between gap-2 border-t pt-2">
                <span className="text-lab-secondary">{t.startModalBalanceAfterCap}</span>
                <span className="font-bold text-accent-emerald">
                  {authoritativeAvailableToCommit !== null
                    ? `${formatCu(Math.max(0, authoritativeAvailableToCommit - parsedStartCap))} CU`
                    : '—'}
                </span>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="space-y-1.5">
                <label htmlFor="modal-cu-cap-input" className="block font-semibold text-lab-primary">
                  {t.startModalSessionCapInput} (CU)
                </label>
                <input
                  id="modal-cu-cap-input"
                  type="number"
                  min={minQuarterCharge}
                  step="0.01"
                  value={startCapInput}
                  onChange={(e) => {
                    setStartCapInput(e.target.value);
                    startIdempotencyKeyRef.current = generateIdempotencyKey(
                      `gpu-start-${startGpuSpec.id}`
                    );
                    if (startCapError) setStartCapError(null);
                  }}
                  className="w-full min-h-11 px-3.5 rounded-lg lab-elevated font-mono text-sm text-lab-primary"
                />
              </div>

              <div className="space-y-1.5">
                <label htmlFor="modal-min-vram-select" className="block font-semibold text-lab-primary">
                  {t.startModalMinVramLabel}
                </label>
                <select
                  id="modal-min-vram-select"
                  value={startMinVramGb}
                  onChange={(e) => {
                    setStartMinVramGb(Number(e.target.value));
                    startIdempotencyKeyRef.current = generateIdempotencyKey(
                      `gpu-start-${startGpuSpec.id}`
                    );
                    if (startCapError) setStartCapError(null);
                  }}
                  className="w-full min-h-11 px-3 rounded-lg lab-elevated font-mono text-xs text-lab-primary"
                >
                  {vramFloorOptions.map((gb) => (
                    <option key={gb} value={gb}>
                      {gb === 0 ? t.startModalNoMinVram : `>= ${gb} GB VRAM`}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <label className="min-h-11 px-3 rounded-xl lab-elevated flex items-center gap-2.5 cursor-pointer">
              <input
                type="checkbox"
                checked={startRequireBf16}
                onChange={(e) => {
                  setStartRequireBf16(e.target.checked);
                  startIdempotencyKeyRef.current = generateIdempotencyKey(
                    `gpu-start-${startGpuSpec.id}`
                  );
                  if (startCapError) setStartCapError(null);
                }}
                className="w-4 h-4 accent-[#22D3EE]"
              />
              <span className="font-medium text-lab-primary">{t.startModalRequireBf16Label}</span>
            </label>

            <label className="min-h-11 px-3 rounded-xl lab-elevated flex items-center gap-2.5 cursor-pointer">
              <input
                type="checkbox"
                data-testid="modal-allow-scheduler-checkbox"
                checked={startAllowScheduler}
                onChange={(e) => {
                  setStartAllowScheduler(e.target.checked);
                  startIdempotencyKeyRef.current = generateIdempotencyKey(
                    `gpu-start-${startGpuSpec.id}`
                  );
                  if (startCapError) setStartCapError(null);
                }}
                className="w-4 h-4 accent-[#22D3EE]"
              />
              <span className="font-medium text-lab-primary">
                {t.startModalAllowSchedulerLabel}
              </span>
            </label>

            <div className="lab-elevated rounded-xl p-3 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-lab-secondary font-medium">{t.startModalFallbackStatus}</span>
                <span className="font-semibold text-lab-primary">
                  {autoFallbackEnabled && effectiveFallbackChain.length > 1
                    ? t.startModalFallbackOn
                    : t.startModalFallbackOff}
                </span>
              </div>
              <div className="font-mono text-[11px] text-accent-cyan break-anywhere">
                {t.startModalFallbackChainPrefix}: {effectiveFallbackPreview.join(' → ')}
              </div>
            </div>

            {startIdentityDrifted && (
              <div role="alert" className="badge-rose rounded-xl p-3 font-medium">
                {t.startModalIdentityChangedErr}
              </div>
            )}

            {!startTargetSatisfiesConstraints && (
              <div role="alert" className="badge-rose rounded-xl p-3 font-medium">
                {t.startModalConstraintMismatchErr}
              </div>
            )}

            {activeRunningConflict && (
              <div role="alert" className="badge-rose rounded-xl p-3 font-medium">
                {t.startModalSwitchConflict}
              </div>
            )}

            <div
              className={`rounded-xl px-3.5 py-2.5 text-xs ${
                !canAllocateGpu
                  ? 'badge-rose'
                  : startFrozenIdentity?.mockMode === true
                    ? 'badge-emerald'
                    : 'badge-amber'
              }`}
            >
              {!canAllocateGpu
                ? t.startModalUnverifiedNotice
                : startFrozenIdentity?.mockMode === true
                  ? t.startModalMockNotice
                  : t.startModalPaidNotice}
            </div>

            {startCapError && (
              <div role="alert" className="badge-rose rounded-lg px-3.5 py-2.5 font-medium">
                {startCapError}
              </div>
            )}
          </div>
        )}
      </Modal>

      {/* Stop Single Session Modal (Cancel-first initial focus) */}
      <Modal
        open={stopSessionId !== null}
        onClose={() => {
          if (!stopBusy) setStopSessionId(null);
        }}
        title={t.stopModalTitle}
        closeLabel={t.closeDialogLabel}
        testId="stop-session-modal"
        footer={
          <>
            <button
              type="button"
              data-autofocus="true"
              disabled={stopBusy}
              onClick={() => setStopSessionId(null)}
              className="btn-surface min-h-11 px-4 rounded-lg text-xs font-semibold"
            >
              {t.modalCancelBtn}
            </button>
            <button
              type="button"
              disabled={stopBusy}
              onClick={handleConfirmStopSession}
              data-testid="confirm-stop-session-btn"
              className="btn-danger-rose min-h-11 px-4 rounded-lg text-xs inline-flex items-center gap-2"
            >
              <Square className="w-3.5 h-3.5 fill-current" />
              <span>{t.stopModalConfirmBtn}</span>
            </button>
          </>
        }
      >
        <p className="text-xs sm:text-sm text-lab-secondary leading-relaxed">{t.stopModalDesc}</p>
      </Modal>

      {/* Emergency Stop All Modal (Cancel-first initial focus) */}
      <Modal
        open={emergencyOpen}
        onClose={() => {
          if (!emergencyBusy) setEmergencyOpen(false);
        }}
        title={t.emergencyModalTitle}
        closeLabel={t.closeDialogLabel}
        testId="emergency-stop-modal"
        footer={
          <>
            <button
              type="button"
              data-autofocus="true"
              disabled={emergencyBusy}
              onClick={() => setEmergencyOpen(false)}
              className="btn-surface min-h-11 px-4 rounded-lg text-xs font-semibold"
            >
              {t.modalCancelBtn}
            </button>
            <button
              type="button"
              disabled={emergencyBusy}
              onClick={handleConfirmEmergencyStop}
              data-testid="confirm-emergency-stop-btn"
              className="btn-danger-rose min-h-11 px-4 rounded-lg text-xs inline-flex items-center gap-2"
            >
              <OctagonAlert className="w-4 h-4" />
              <span>{t.emergencyModalConfirmBtn}</span>
            </button>
          </>
        }
      >
        <div className="badge-rose rounded-xl p-4 flex items-start gap-3 text-xs leading-relaxed">
          <AlertTriangle className="w-5 h-5 shrink-0 mt-0.5" />
          <span>{t.emergencyModalDesc}</span>
        </div>
      </Modal>

      {/* Cancel-First Dirty Dataset Editor Route/History Navigation Discard Confirmation Modal */}
      <Modal
        open={pendingRouteTransition !== null}
        onClose={() => setPendingRouteTransition(null)}
        title={t.dsDiscardTitle}
        closeLabel={t.closeDialogLabel}
        testId="discard-route-confirm-modal"
        footer={
          <>
            <button
              type="button"
              data-autofocus="true"
              onClick={() => setPendingRouteTransition(null)}
              className="btn-surface min-h-11 px-4 rounded-lg text-xs font-semibold"
            >
              {t.modalGenericCancelBtn}
            </button>
            <button
              type="button"
              onClick={() => {
                const fn = pendingRouteTransition;
                setPendingRouteTransition(null);
                fn?.();
              }}
              data-testid="confirm-discard-route-btn"
              className="btn-danger-rose min-h-11 px-4 rounded-lg text-xs"
            >
              {t.dsDiscardConfirmBtn}
            </button>
          </>
        }
      >
        <p className="text-xs sm:text-sm text-lab-secondary leading-relaxed">{t.dsDiscardDesc}</p>
      </Modal>

      {/* Ctrl+K Command Palette */}
      <CommandPalette
        open={cmdOpen}
        onClose={() => setCmdOpen(false)}
        t={t}
        canAllocateGpu={canAllocateGpu}
        onNavigate={navigate}
        onOpenStartGpu={(gpu) => openStartGpuModal(gpu)}
        onOpenEmergencyStop={() => setEmergencyOpen(true)}
        onRefreshState={() => void fetchOverview(true)}
        onRunNvidiaSmi={async () => {
          try {
            const res = await api.execPreset('nvidia-smi', state.active_session?.name ?? 'main');
            mergeEvents([
              {
                id: Date.now(),
                created_at: Date.now(),
                level: 'info',
                type: 'nvidia-smi',
                message: res.output.slice(0, 240),
              },
            ]);
            setTerminalOpen(true);
          } catch (err) {
            pushToast('error', 'nvidia-smi', err instanceof Error ? err.message : undefined);
          }
        }}
        onToggleTheme={handleToggleTheme}
        onToggleLang={handleToggleLang}
        onToggleTerminal={() => setTerminalOpen((o) => !o)}
        onDeployToolQuick={(recipeId) => setQuickDeployRecipeId(recipeId)}
      />

      {/* Drawer-Geometry-Aware Notification Stack Above Modal Overlays */}
      <ToastStack
        toasts={toasts}
        onDismiss={dismissToast}
        dismissLabel={t.closeDialogLabel}
        terminalOpen={terminalOpen}
      />
    </div>
  );
};
