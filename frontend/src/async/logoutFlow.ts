import { api, clearCachedOverviewState, isSafeRelativePath } from '../api';
import { datasetSyncStore } from '../stores/datasetSyncStore';
import { experimentDraftStore } from '../stores/experimentDraftStore';
import { operationScope } from '../stores/operationScope';
import { overviewCoordinator } from '../stores/overviewCoordinator';
import type { LogoutState } from '../types';

const AUTH_CHANNEL_NAME = 'colab_auth_channel';
const LOGOUT_TS_KEY = 'colab_auth_logout_ts';
const VERIFY_TIMEOUT_MS = 5_000;

let sessionEstablishedAtMs = Date.now();

export function markSessionEstablished(tsMs = Date.now()): void {
  sessionEstablishedAtMs = tsMs;
}

export function getSessionEstablishedAtMs(): number {
  return sessionEstablishedAtMs;
}

export interface StrictLogoutOutcome {
  state: LogoutState;
  redirectUrl: string | null;
}

export interface SignedOutBroadcastPayload {
  type: 'signed_out';
  ts: number;
  redirect_url: string | null;
}

/**
 * Strict Logout Verification Flow (CONTRACT-00 §3.5):
 *   idle -> submitting -> verifying -> signed_out | still_authenticated | verification_failed
 *
 * 1. POST /api/v1/auth/logout requiring explicit `res.ok === true && res.session_revoked === true`.
 * 2. GET /api/v1/auth/me with `{ cache: 'no-store', redirect: 'error' }` (5s timeout)
 *    requiring HTTP 401 before claiming signed_out.
 * 3. Clear all local state/stores, broadcast via BroadcastChannel("colab_auth_channel")
 *    + localStorage fallback (`colab_auth_logout_ts`) with canonical payload.
 */
export async function executeStrictLogout(): Promise<StrictLogoutOutcome> {
  overviewCoordinator.setLogoutState('submitting');

  let redirectCandidate: string | null = null;
  try {
    const res = await api.logout();
    if (res.ok !== true || res.session_revoked !== true) {
      overviewCoordinator.setLogoutState('still_authenticated');
      return { state: 'still_authenticated', redirectUrl: null };
    }
    redirectCandidate = res.redirect_url ?? res.login_url ?? null;
  } catch {
    overviewCoordinator.setLogoutState('verification_failed');
    return { state: 'verification_failed', redirectUrl: null };
  }

  overviewCoordinator.setLogoutState('verifying');

  const controller = new AbortController();
  const timeoutId = globalThis.setTimeout(() => controller.abort(), VERIFY_TIMEOUT_MS);

  try {
    const verifyRes = await fetch('/api/v1/auth/me', {
      method: 'GET',
      credentials: 'same-origin',
      cache: 'no-store',
      redirect: 'error',
      signal: controller.signal,
    });
    globalThis.clearTimeout(timeoutId);

    if (verifyRes.status === 401) {
      const safeRedirect = isSafeRelativePath(redirectCandidate) ? redirectCandidate : null;
      finalizeSignedOutState();
      broadcastSignedOut(safeRedirect);
      return { state: 'signed_out', redirectUrl: safeRedirect };
    }

    overviewCoordinator.setLogoutState('still_authenticated');
    return { state: 'still_authenticated', redirectUrl: null };
  } catch {
    globalThis.clearTimeout(timeoutId);
    overviewCoordinator.setLogoutState('verification_failed');
    return { state: 'verification_failed', redirectUrl: null };
  }
}

export function finalizeSignedOutState(): void {
  const nextEpoch = overviewCoordinator.getSnapshot().authEpoch + 1;
  clearCachedOverviewState();
  operationScope.clearForAuthTransition(nextEpoch);
  datasetSyncStore.resetForAuthTransition({
    authEpoch: nextEpoch,
    instanceId: null,
    principalId: null,
  });
  experimentDraftStore.clearDraft();
  overviewCoordinator.resetForAuthTransition(nextEpoch);
  overviewCoordinator.setLogoutState('signed_out');
}

export function broadcastSignedOut(redirectUrl: string | null = null): void {
  const payload: SignedOutBroadcastPayload = {
    type: 'signed_out',
    ts: Date.now(),
    redirect_url: isSafeRelativePath(redirectUrl) ? redirectUrl : null,
  };
  if (typeof BroadcastChannel !== 'undefined') {
    try {
      const channel = new BroadcastChannel(AUTH_CHANNEL_NAME);
      channel.postMessage(payload);
      channel.close();
    } catch {
      // ignore unsupported contexts
    }
  }
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(LOGOUT_TS_KEY, JSON.stringify(payload));
    }
  } catch {
    // ignore storage errors
  }
}

export function shouldIgnoreStaleLogoutEvent(eventTs: number | undefined): boolean {
  return typeof eventTs === 'number' && Number.isFinite(eventTs) && eventTs < sessionEstablishedAtMs;
}

export function parseLogoutStorageValue(
  raw: string | null | undefined
): Partial<SignedOutBroadcastPayload> | null {
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as unknown;
    if (parsed && typeof parsed === 'object') {
      return parsed as Partial<SignedOutBroadcastPayload>;
    }
    if (typeof parsed === 'number' && Number.isFinite(parsed)) {
      return { type: 'signed_out', ts: parsed, redirect_url: null };
    }
  } catch {
    const numTs = Number(raw);
    if (Number.isFinite(numTs)) {
      return { type: 'signed_out', ts: numTs, redirect_url: null };
    }
  }
  return null;
}

export function subscribeCrossTabLogout(
  onRemoteSignedOut: (redirectUrl: string | null) => void
): () => void {
  const handlePayload = (data: Partial<SignedOutBroadcastPayload> | null | undefined) => {
    if (!data || data.type !== 'signed_out') return;
    if (shouldIgnoreStaleLogoutEvent(data.ts)) return;
    const safeRedirect = isSafeRelativePath(data.redirect_url) ? data.redirect_url : null;
    finalizeSignedOutState();
    onRemoteSignedOut(safeRedirect);
  };

  let channel: BroadcastChannel | null = null;
  if (typeof BroadcastChannel !== 'undefined') {
    try {
      channel = new BroadcastChannel(AUTH_CHANNEL_NAME);
      channel.onmessage = (event: MessageEvent<Partial<SignedOutBroadcastPayload>>) => {
        handlePayload(event.data);
      };
    } catch {
      channel = null;
    }
  }

  const onStorage = (ev: StorageEvent) => {
    if (ev.key !== LOGOUT_TS_KEY || !ev.newValue) return;
    handlePayload(parseLogoutStorageValue(ev.newValue));
  };

  if (typeof window !== 'undefined') {
    window.addEventListener('storage', onStorage);
  }

  return () => {
    channel?.close();
    if (typeof window !== 'undefined') {
      window.removeEventListener('storage', onStorage);
    }
  };
}
