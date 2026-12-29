import { normalizeEventLog } from '../api';
import { overviewCoordinator } from '../stores/overviewCoordinator';
import type { EventLogItem } from '../types';

export const HEARTBEAT_SUSPECT_MS = 27_000;
export const HEARTBEAT_RECONNECT_MS = 39_000;
export const IDLE_SYNC_INTERVAL_MS = 8_000;
export const IDLE_SYNC_RETRY_MS = 4_000;
const HIDDEN_DISCONNECT_MS = 15_000;
const COALESCE_REFRESH_MS = 200;
const MAX_BACKOFF_MS = 16_000;

const IMMEDIATE_EVENT_PREFIXES = ['operation.', 'session.stop', 'gpu.stop', 'emergency', 'revoke'];

let globalSseGeneration = 0;

function isImmediateEvent(type: string): boolean {
  const lower = type.toLowerCase();
  return IMMEDIATE_EVENT_PREFIXES.some((prefix) => lower.startsWith(prefix) || lower.includes(prefix));
}

function parseValidEpoch(raw: unknown): string | null {
  return typeof raw === 'string' && raw.trim().length > 0 ? raw.trim() : null;
}

export interface SseClientOptions {
  onOperationEvent?: (ev: EventLogItem) => void;
  onAuthRevoked?: () => void;
  authEpoch?: number;
}

export interface SseClientController {
  start(): void;
  stop(): void;
  reconnectNow(): void;
  isDisposed(): boolean;
  readonly generation: number;
}

/**
 * Reliable StrictMode-safe SSE client (BP-OPS-MAJ-04 & C-11):
 * - Full-chain string `event_epoch: string | null` (zero numeric fallback)
 * - 27s suspect / 39s forced reconnect aligned with server 12s monotonic heartbeat
 * - ONLY valid, epoch-matching frames refresh transport health
 * - Watermark lag on heartbeat triggers full state resync (bare heartbeat NEVER clears staleness lock)
 * - Epoch change discards cursor, fetches full state, resumes incremental stream only after resync succeeds
 * - Equal Jitter backoff
 * - Irreversible `disposed=true` + generation guard; use `replaceSseClient()` on re-auth / logout recovery
 */
export function createSseClient(opts: SseClientOptions = {}): SseClientController {
  const generation = ++globalSseGeneration;
  let source: EventSource | null = null;
  let running = false;
  let disposed = false;
  let attempt = 0;
  let consecutiveErrors = 0;
  let probingAuth = false;
  let resyncInFlight = false;
  let idleSyncInFlight = false;
  let lastActivityAt = 0;
  let knownEventEpoch: string | null = parseValidEpoch(
    overviewCoordinator.getSnapshot().overview.event_epoch
  );
  const boundAuthEpoch = opts.authEpoch ?? overviewCoordinator.getSnapshot().authEpoch;
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  let watchdogTimer: ReturnType<typeof setInterval> | null = null;
  let idleSyncTimer: ReturnType<typeof setInterval> | null = null;
  let idleSyncRetryTimer: ReturnType<typeof setTimeout> | null = null;
  let hiddenTimer: ReturnType<typeof setTimeout> | null = null;
  let coalesceTimer: ReturnType<typeof setTimeout> | null = null;
  let pollTimer: ReturnType<typeof setTimeout> | null = null;

  const isStaleInstance = () =>
    disposed ||
    !running ||
    generation !== globalSseGeneration ||
    overviewCoordinator.getSnapshot().authEpoch !== boundAuthEpoch;

  const clearIdleSyncTimer = () => {
    if (idleSyncTimer !== null) {
      globalThis.clearInterval(idleSyncTimer);
      idleSyncTimer = null;
    }
    if (idleSyncRetryTimer !== null) {
      globalThis.clearTimeout(idleSyncRetryTimer);
      idleSyncRetryTimer = null;
    }
  };

  const clearTimers = () => {
    if (reconnectTimer !== null) {
      globalThis.clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    if (watchdogTimer !== null) {
      globalThis.clearInterval(watchdogTimer);
      watchdogTimer = null;
    }
    clearIdleSyncTimer();
    if (hiddenTimer !== null) {
      globalThis.clearTimeout(hiddenTimer);
      hiddenTimer = null;
    }
    if (coalesceTimer !== null) {
      globalThis.clearTimeout(coalesceTimer);
      coalesceTimer = null;
    }
    if (pollTimer !== null) {
      globalThis.clearTimeout(pollTimer);
      pollTimer = null;
    }
  };

  const closeSource = () => {
    clearIdleSyncTimer();
    if (source) {
      source.onopen = null;
      source.onmessage = null;
      source.onerror = null;
      source.close();
      source = null;
    }
  };

  const runIdleSync = (isRetry = false) => {
    if (
      isStaleInstance() ||
      !source ||
      (typeof document !== 'undefined' && document.visibilityState === 'hidden')
    ) {
      clearIdleSyncTimer();
      return;
    }
    if (resyncInFlight || idleSyncInFlight) return;
    idleSyncInFlight = true;
    void overviewCoordinator
      .refresh({ silent: true })
      .then((synced) => {
        if (synced) {
          if (idleSyncRetryTimer !== null) {
            globalThis.clearTimeout(idleSyncRetryTimer);
            idleSyncRetryTimer = null;
          }
        } else if (
          !isRetry &&
          !isStaleInstance() &&
          source &&
          (typeof document === 'undefined' || document.visibilityState !== 'hidden') &&
          idleSyncRetryTimer === null
        ) {
          idleSyncRetryTimer = globalThis.setTimeout(() => {
            idleSyncRetryTimer = null;
            runIdleSync(true);
          }, IDLE_SYNC_RETRY_MS);
        }
      })
      .finally(() => {
        idleSyncInFlight = false;
      });
  };

  const startIdleSyncTimer = () => {
    if (
      isStaleInstance() ||
      !source ||
      (typeof document !== 'undefined' && document.visibilityState === 'hidden')
    ) {
      return;
    }
    if (idleSyncTimer !== null) return;
    idleSyncTimer = globalThis.setInterval(() => {
      runIdleSync(false);
    }, IDLE_SYNC_INTERVAL_MS);
  };

  const stopInternal = () => {
    running = false;
    disposed = true;
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', onVisibilityChange);
    }
    if (typeof window !== 'undefined') {
      window.removeEventListener('online', onOnline);
      window.removeEventListener('offline', onOffline);
    }
    clearTimers();
    closeSource();
  };

  const triggerEpochResync = (nextEpoch: string) => {
    knownEventEpoch = nextEpoch;
    overviewCoordinator.resetCursorForEventEpoch(nextEpoch);
    closeSource();
    resyncInFlight = true;
    void overviewCoordinator.refresh({ force: true }).then((synced) => {
      resyncInFlight = false;
      if (isStaleInstance()) return;
      if (synced) {
        const refreshedEpoch = parseValidEpoch(synced.event_epoch);
        if (refreshedEpoch) knownEventEpoch = refreshedEpoch;
        connect();
      } else {
        scheduleReconnect();
      }
    });
  };

  /**
   * Validates incoming epoch string.
   * Returns:
   * - 'ok': epoch absent or matches knownEventEpoch (or initializes knownEventEpoch)
   * - 'changed': epoch changed -> full resync triggered (caller must abort frame handling)
   * - 'invalid': non-string epoch supplied -> frame is malformed and must NOT refresh transport health
   */
  const inspectIncomingEpoch = (rawEpoch: unknown): 'ok' | 'changed' | 'invalid' => {
    if (rawEpoch === undefined || rawEpoch === null) return 'ok';
    const parsed = parseValidEpoch(rawEpoch);
    if (!parsed) return 'invalid';
    if (knownEventEpoch === null) {
      knownEventEpoch = parsed;
      return 'ok';
    }
    if (parsed !== knownEventEpoch) {
      triggerEpochResync(parsed);
      return 'changed';
    }
    return 'ok';
  };

  const scheduleFallbackPoll = () => {
    if (isStaleInstance() || (typeof document !== 'undefined' && document.visibilityState === 'hidden')) return;
    if (pollTimer !== null) return;
    const snap = overviewCoordinator.getSnapshot();
    const delayMs = snap.overview.active_session ? 5_000 : 15_000;
    pollTimer = globalThis.setTimeout(async () => {
      pollTimer = null;
      if (isStaleInstance() || (typeof document !== 'undefined' && document.visibilityState === 'hidden')) return;
      await overviewCoordinator.refresh({ silent: true });
      if (!isStaleInstance() && !source) {
        scheduleFallbackPoll();
      }
    }, delayMs);
  };

  const scheduleCoalescedRefresh = (immediate: boolean) => {
    if (isStaleInstance()) return;
    if (immediate) {
      if (coalesceTimer !== null) {
        globalThis.clearTimeout(coalesceTimer);
        coalesceTimer = null;
      }
      void overviewCoordinator.refresh({ silent: true });
      return;
    }
    if (coalesceTimer !== null) return;
    coalesceTimer = globalThis.setTimeout(() => {
      coalesceTimer = null;
      if (!isStaleInstance()) {
        void overviewCoordinator.refresh({ silent: true });
      }
    }, COALESCE_REFRESH_MS);
  };

  const probeAuthOnErrors = async (): Promise<boolean> => {
    if (probingAuth || isStaleInstance()) return false;
    probingAuth = true;
    try {
      const res = await fetch('/api/v1/auth/me', {
        method: 'GET',
        credentials: 'same-origin',
        cache: 'no-store',
      });
      if (isStaleInstance()) return false;
      if (res.status === 401 || res.status === 403) {
        stopInternal();
        opts.onAuthRevoked?.();
        return true;
      }
    } catch {
      // network offline; keep reconnect path
    } finally {
      probingAuth = false;
    }
    return false;
  };

  const scheduleReconnect = () => {
    if (isStaleInstance()) return;
    closeSource();
    if (typeof document !== 'undefined' && document.visibilityState === 'hidden') return;
    overviewCoordinator.setSseStatus('reconnecting');
    const cap = Math.min(MAX_BACKOFF_MS, 1000 * 2 ** Math.min(attempt, 4));
    attempt += 1;
    // Equal Jitter: [cap/2, cap]
    const delay = Math.max(400, Math.round(cap / 2 + Math.random() * (cap / 2)));
    reconnectTimer = globalThis.setTimeout(() => {
      reconnectTimer = null;
      if (!isStaleInstance()) connect();
    }, delay);
    scheduleFallbackPoll();
  };

  const handleIncomingFrame = (rawData: string, es: EventSource) => {
    if (isStaleInstance() || source !== es || resyncInFlight || !rawData) return;
    let parsed: Record<string, unknown>;
    try {
      const obj = JSON.parse(rawData);
      if (!obj || typeof obj !== 'object') return;
      parsed = obj as Record<string, unknown>;
    } catch {
      // Malformed JSON never refreshes transport health
      return;
    }

    const epochStatus = inspectIncomingEpoch(parsed.event_epoch);
    if (epochStatus !== 'ok') return;

    // Valid, epoch-matching frame -> refresh transport health
    lastActivityAt = Date.now();
    attempt = 0;
    consecutiveErrors = 0;
    overviewCoordinator.setSseStatus('live');

    const ev = normalizeEventLog(parsed);
    overviewCoordinator.applyEvent(ev);
    if (ev.type.startsWith('operation.') || ev.type.includes('operation')) {
      opts.onOperationEvent?.(ev);
    }
    scheduleCoalescedRefresh(isImmediateEvent(ev.type));
  };

  const handleHeartbeatFrame = (rawData: string, es: EventSource) => {
    if (isStaleInstance() || source !== es || resyncInFlight) return;
    let parsed: Record<string, unknown> = {};
    if (rawData) {
      try {
        const obj = JSON.parse(rawData);
        if (!obj || typeof obj !== 'object') return;
        parsed = obj as Record<string, unknown>;
      } catch {
        // Malformed JSON heartbeat never refreshes transport health
        return;
      }
    }

    const epochStatus = inspectIncomingEpoch(parsed.event_epoch);
    if (epochStatus !== 'ok') return;

    lastActivityAt = Date.now();
    attempt = 0;
    consecutiveErrors = 0;

    const rawWatermark = parsed.watermark ?? parsed.event_watermark;
    const serverWatermark =
      typeof rawWatermark === 'number' && Number.isFinite(rawWatermark) ? rawWatermark : null;
    const { resyncNeeded } = overviewCoordinator.markSseHeartbeat(serverWatermark);
    if (resyncNeeded) {
      void overviewCoordinator.refresh({ force: true });
    }
  };

  const connect = () => {
    if (isStaleInstance()) return;
    if (typeof EventSource === 'undefined') {
      overviewCoordinator.setSseStatus('polling');
      scheduleFallbackPoll();
      return;
    }
    closeSource();
    if (pollTimer !== null) {
      globalThis.clearTimeout(pollTimer);
      pollTimer = null;
    }

    const snap = overviewCoordinator.getSnapshot();
    const syncedEpoch = parseValidEpoch(snap.overview.event_epoch);
    if (syncedEpoch && knownEventEpoch === null) {
      knownEventEpoch = syncedEpoch;
    }
    const watermark = snap.eventWatermark;
    const url = `/api/v1/events/stream?after=${Math.max(0, Math.trunc(watermark))}`;
    overviewCoordinator.setSseStatus('connecting');
    lastActivityAt = Date.now();

    const es = new EventSource(url, { withCredentials: true });
    source = es;

    es.onopen = () => {
      if (isStaleInstance() || source !== es) {
        es.close();
        return;
      }
      lastActivityAt = Date.now();
      attempt = 0;
      consecutiveErrors = 0;
      overviewCoordinator.setSseStatus('live');
      startIdleSyncTimer();
    };

    es.onmessage = (msg) => {
      handleIncomingFrame(msg.data, es);
    };

    es.addEventListener('heartbeat', (msg) => {
      handleHeartbeatFrame((msg as MessageEvent<string>).data ?? '', es);
    });

    es.addEventListener('resync_required', (msg) => {
      if (isStaleInstance() || source !== es) return;
      const raw = (msg as MessageEvent<string>).data;
      if (raw) {
        try {
          const parsed = JSON.parse(raw) as Record<string, unknown>;
          const epochStatus = inspectIncomingEpoch(parsed.event_epoch);
          if (epochStatus !== 'ok') return;
        } catch {
          // still force resync on explicit resync_required event
        }
      }
      lastActivityAt = Date.now();
      void overviewCoordinator.refresh({ force: true });
    });

    es.addEventListener('operation.updated', (msg) => {
      handleIncomingFrame((msg as MessageEvent<string>).data, es);
    });

    es.onerror = () => {
      if (isStaleInstance() || source !== es) {
        es.close();
        return;
      }
      consecutiveErrors += 1;
      if (consecutiveErrors >= 2) {
        void probeAuthOnErrors().then((revoked) => {
          if (!revoked && !isStaleInstance()) scheduleReconnect();
        });
        return;
      }
      scheduleReconnect();
    };
  };

  const onVisibilityChange = () => {
    if (isStaleInstance()) return;
    if (document.visibilityState === 'hidden') {
      clearIdleSyncTimer();
      if (pollTimer !== null) {
        globalThis.clearTimeout(pollTimer);
        pollTimer = null;
      }
      if (hiddenTimer === null) {
        hiddenTimer = globalThis.setTimeout(() => {
          hiddenTimer = null;
          if (!isStaleInstance() && document.visibilityState === 'hidden') {
            closeSource();
          }
        }, HIDDEN_DISCONNECT_MS);
      }
    } else {
      if (hiddenTimer !== null) {
        globalThis.clearTimeout(hiddenTimer);
        hiddenTimer = null;
      }
      if (source) {
        startIdleSyncTimer();
      }
      void overviewCoordinator.refresh({ silent: true }).then(() => {
        if (!isStaleInstance() && !source) {
          connect();
        }
      });
    }
  };

  const onOnline = () => {
    if (isStaleInstance()) return;
    attempt = 0;
    void overviewCoordinator.refresh({ force: true }).then(() => {
      if (!isStaleInstance()) connect();
    });
  };

  const onOffline = () => {
    if (isStaleInstance()) return;
    closeSource();
    overviewCoordinator.setSseStatus('reconnecting');
  };

  return {
    generation,
    start() {
      // Irreversible disposed=true guard (BP-OPS-MAJ-04)
      if (running || disposed || typeof window === 'undefined') return;
      running = true;
      attempt = 0;
      consecutiveErrors = 0;
      document.addEventListener('visibilitychange', onVisibilityChange);
      window.addEventListener('online', onOnline);
      window.addEventListener('offline', onOffline);
      watchdogTimer = globalThis.setInterval(() => {
        if (isStaleInstance() || (typeof document !== 'undefined' && document.visibilityState === 'hidden') || !source) return;
        const silentMs = Date.now() - lastActivityAt;
        if (silentMs >= HEARTBEAT_RECONNECT_MS) {
          scheduleReconnect();
        } else if (silentMs >= HEARTBEAT_SUSPECT_MS) {
          overviewCoordinator.setSseStatus('suspect');
        }
      }, 3_000);
      connect();
    },
    stop() {
      stopInternal();
    },
    reconnectNow() {
      if (isStaleInstance()) return;
      attempt = 0;
      clearTimers();
      connect();
    },
    isDisposed() {
      return disposed;
    },
  };
}

/**
 * Permanently disposes any previous SSE client and creates a fresh generation-guarded instance.
 * Required on re-authentication and logout-failure recovery because `disposed=true` is irreversible.
 */
export function replaceSseClient(
  prev: SseClientController | null,
  opts: SseClientOptions = {}
): SseClientController {
  prev?.stop();
  return createSseClient(opts);
}
