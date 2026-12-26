import {
  api,
  ApiClientError,
  buildUnresolvedOverviewState,
  clearCachedOverviewState,
  loadCachedOverviewState,
  saveCachedOverviewState,
} from '../api';
import type { EventLogItem, LogoutState, OverviewState } from '../types';
import type {
  OverviewCoordinatorContract,
  OverviewStoreState,
  SseConnectionState,
  Unsubscribe,
} from './contracts';

const STALE_WARN_MS = 10_000;
const STALE_LOCK_PAID_START_MS = 30_000;

function shallowOverviewFingerprint(s: OverviewState): string {
  const act = s.active_session;
  const caps = s.user.capabilities;
  return [
    s.bootstrapped ? 1 : 0,
    s.instance_id ?? '',
    s.event_watermark ?? 0,
    s.event_epoch ?? '',
    s.emergency_stop_locked ? 1 : 0,
    s.drain_verified ? 1 : 0,
    s.lock_revision ?? 0,
    s.accept_paid_starts === false ? 0 : 1,
    s.mock_mode ?? '',
    s.busy ? 1 : 0,
    s.user.id,
    s.user.mode,
    s.user.pending_admin_count ?? 0,
    caps ? `${caps.use_compute ? 1 : 0}${caps.stop_all_gpu ? 1 : 0}${caps.manage_members ? 1 : 0}${caps.manage_settings ? 1 : 0}` : '',
    s.quota?.revision ?? 0,
    s.quota?.access_epoch ?? 0,
    s.quota?.available_to_commit_cu ?? '',
    s.usage.balance ?? '',
    s.usage.rate_per_hour,
    s.usage.daily_used,
    s.usage.stale ? 1 : 0,
    act?.id ?? '',
    act?.status ?? '',
    act?.cu_used ?? '',
    act?.gpu_util ?? '',
    act?.vram_used_mb ?? '',
    s.sessions.length,
    s.queue.pending,
    s.queue.running,
    s.queue.paused ? 1 : 0,
    s.queue.revision ?? 0,
    s.logs.length,
    s.logs[s.logs.length - 1]?.id ?? 0,
    s.recipes.map((r) => `${r.id}:${r.status}:${r.progress_pct}`).join(','),
  ].join('|');
}

function createOverviewCoordinator() {
  const initial = loadCachedOverviewState();
  let state: OverviewStoreState = {
    overview: initial,
    lastSuccessfulSyncAt: null,
    isStale: !initial.bootstrapped,
    paidStartLockedByStaleness: false,
    sseStatus: 'connecting',
    lastSseFrameAt: null,
    eventWatermark: initial.event_watermark ?? 0,
    authEpoch: 1,
    logoutState: 'idle',
  };

  let lastFingerprint = shallowOverviewFingerprint(initial);
  let inflightPromise: Promise<OverviewState | null> | null = null;
  let dirtyForce = false;
  let dirtyPending = false;
  let authRequiredHandler: ((err: ApiClientError) => void) | null = null;

  const listeners = new Set<() => void>();
  const emit = () => {
    for (const fn of listeners) fn();
  };

  // Staleness ticker checks every 2s without re-rendering when unchanged
  if (typeof window !== 'undefined') {
    window.setInterval(() => {
      if (state.lastSuccessfulSyncAt === null) return;
      const age = Date.now() - state.lastSuccessfulSyncAt;
      const nextStale = age > STALE_WARN_MS;
      const nextLock = age > STALE_LOCK_PAID_START_MS;
      if (nextStale !== state.isStale || nextLock !== state.paidStartLockedByStaleness) {
        state = {
          ...state,
          isStale: nextStale,
          paidStartLockedByStaleness: nextLock,
        };
        emit();
      }
    }, 2000);
  }

  async function runFetch(force: boolean): Promise<OverviewState | null> {
    const epochAtStart = state.authEpoch;
    try {
      const nextOverview = await api.getState(force);
      if (epochAtStart !== state.authEpoch) {
        return null;
      }
      saveCachedOverviewState(nextOverview);
      const nextFp = shallowOverviewFingerprint(nextOverview);
      const now = Date.now();
      const watermark = Math.max(state.eventWatermark, nextOverview.event_watermark ?? 0);

      if (nextFp === lastFingerprint) {
        if (state.isStale || state.paidStartLockedByStaleness || state.lastSuccessfulSyncAt === null) {
          state = {
            ...state,
            lastSuccessfulSyncAt: now,
            isStale: false,
            paidStartLockedByStaleness: false,
            eventWatermark: watermark,
          };
          emit();
        } else {
          state = { ...state, lastSuccessfulSyncAt: now, eventWatermark: watermark };
        }
        return state.overview;
      }

      lastFingerprint = nextFp;
      state = {
        ...state,
        overview: nextOverview,
        lastSuccessfulSyncAt: now,
        isStale: false,
        paidStartLockedByStaleness: false,
        eventWatermark: watermark,
      };
      emit();
      return nextOverview;
    } catch (err) {
      if (err instanceof ApiClientError && err.status === 401 && err.code !== 'auth_error') {
        authRequiredHandler?.(err);
      }
      return null;
    }
  }

  const coordinator: OverviewCoordinatorContract & {
    setAuthRequiredHandler: (fn: ((err: ApiClientError) => void) | null) => void;
    resetCursorForEventEpoch: (nextEventEpoch: string) => void;
  } = {
    getSnapshot: () => state,
    subscribe(listener: () => void): Unsubscribe {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    setAuthRequiredHandler(fn) {
      authRequiredHandler = fn;
    },
    async refresh(opts = {}): Promise<OverviewState | null> {
      const force = Boolean(opts.force);
      if (inflightPromise) {
        dirtyPending = true;
        if (force) dirtyForce = true;
        return inflightPromise;
      }
      inflightPromise = (async () => {
        try {
          let result = await runFetch(force);
          while (dirtyPending) {
            const nextForce = dirtyForce;
            dirtyPending = false;
            dirtyForce = false;
            result = await runFetch(nextForce);
          }
          return result;
        } finally {
          inflightPromise = null;
        }
      })();
      return inflightPromise;
    },
    applyEvent(event: EventLogItem): void {
      const existing = state.overview.logs;
      if (existing.some((e) => e.id === event.id && event.id > 0)) return;
      const nextLogs = [...existing, event].slice(-300);
      const nextOverview: OverviewState = {
        ...state.overview,
        logs: nextLogs,
      };
      lastFingerprint = shallowOverviewFingerprint(nextOverview);
      state = {
        ...state,
        overview: nextOverview,
        lastSseFrameAt: Date.now(),
        eventWatermark: Math.max(state.eventWatermark, event.id),
      };
      emit();
    },
    markSseHeartbeat(serverWatermark?: number | null): { resyncNeeded: boolean } {
      const now = Date.now();
      const resyncNeeded =
        typeof serverWatermark === 'number' &&
        Number.isFinite(serverWatermark) &&
        serverWatermark > state.eventWatermark;
      // Bare transport heartbeat NEVER clears business-data staleness lock (BP-OPS-MAJ-04)
      if (state.sseStatus !== 'live' || state.lastSseFrameAt === null) {
        state = { ...state, sseStatus: 'live', lastSseFrameAt: now };
        emit();
      } else {
        state = { ...state, lastSseFrameAt: now };
      }
      return { resyncNeeded };
    },
    setSseStatus(sseStatus: SseConnectionState): void {
      if (state.sseStatus === sseStatus) return;
      state = {
        ...state,
        sseStatus,
        ...(sseStatus === 'live' ? { lastSseFrameAt: Date.now() } : {}),
      };
      emit();
    },
    setLogoutState(logoutState: LogoutState): void {
      if (state.logoutState === logoutState) return;
      state = { ...state, logoutState };
      emit();
    },
    resetCursorForEventEpoch(nextEventEpoch: string): void {
      state = {
        ...state,
        eventWatermark: 0,
        overview: { ...state.overview, event_epoch: nextEventEpoch },
      };
      emit();
    },
    resetForAuthTransition(nextEpoch: number): void {
      clearCachedOverviewState();
      const fresh = buildUnresolvedOverviewState();
      lastFingerprint = shallowOverviewFingerprint(fresh);
      dirtyPending = false;
      dirtyForce = false;
      state = {
        overview: fresh,
        lastSuccessfulSyncAt: null,
        isStale: true,
        paidStartLockedByStaleness: false,
        sseStatus: 'connecting',
        lastSseFrameAt: null,
        eventWatermark: 0,
        authEpoch: nextEpoch,
        logoutState: 'idle',
      };
      emit();
    },
  };

  return coordinator;
}

export const overviewCoordinator = createOverviewCoordinator();
