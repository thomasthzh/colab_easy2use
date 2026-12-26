import {
  apiRequest,
  ApiClientError,
  normalizeOperation,
  normalizeQuotaSummary,
  normalizeSession,
  triggerBlobDownload,
} from '../api';
import type {
  AdminFleetItem,
  AdminFleetResponse,
  AdminOverviewSummary,
  AdminQuotaPolicyRecord,
  AllocationPhase,
  AnalyticsResponse,
  AppSettings,
  JuicerMode,
  MemberQuotaSummary,
  OperationResponse,
} from '../types';

const asNum = (v: unknown, fb = 0): number => {
  const n = typeof v === 'number' ? v : typeof v === 'string' && v.trim() ? Number(v) : NaN;
  return Number.isFinite(n) ? n : fb;
};
const asOptNum = (v: unknown): number | null => {
  if (v === null || v === undefined || v === '') return null;
  const n = typeof v === 'number' ? v : Number(v);
  return Number.isFinite(n) ? n : null;
};

function normalizeSettings(res: Record<string, unknown>): AppSettings {
  const jRaw = String(res.juicer_mode ?? 'balanced').toLowerCase();
  const juicer_mode: JuicerMode =
    jRaw === 'economy' || jRaw === 'fastest' ? jRaw : 'balanced';
  return {
    revision: asNum(res.revision, 1),
    watchdog_enabled: typeof res.watchdog_enabled === 'boolean' ? res.watchdog_enabled : true,
    idle_minutes: asNum(res.idle_minutes, 15),
    gpu_busy_pct: asNum(res.gpu_busy_pct, 5),
    daily_cu_cap:
      res.daily_cu_cap === null || res.daily_cu_cap === undefined ? null : asNum(res.daily_cu_cap, 100),
    session_cu_cap:
      res.session_cu_cap === null || res.session_cu_cap === undefined ? null : asNum(res.session_cu_cap, 40),
    auto_fallback: typeof res.auto_fallback === 'boolean' ? res.auto_fallback : true,
    fallback_chain: Array.isArray(res.fallback_chain)
      ? res.fallback_chain.map((x) => String(x).toUpperCase())
      : ['L4', 'T4'],
    auto_stop_on_drain:
      typeof res.auto_stop_on_drain === 'boolean' ? res.auto_stop_on_drain : true,
    juicer_mode,
    theme: res.theme === 'dark' ? 'dark' : 'light',
    language: res.language === 'en' ? 'en' : 'zh',
    proxy_configured: Boolean(res.proxy_configured),
    auth_mode: String(res.auth_mode ?? 'none'),
    mock_mode: typeof res.mock_mode === 'boolean' ? res.mock_mode : false,
  };
}

export async function getAnalytics(): Promise<AnalyticsResponse> {
  const res = await apiRequest<Record<string, unknown>>('/api/v1/analytics');
  const sum = (res.summary && typeof res.summary === 'object' ? res.summary : {}) as Record<string, unknown>;
  const sessions = Array.isArray(res.sessions) ? res.sessions.map(normalizeSession) : [];
  const snapshots = Array.isArray(res.snapshots)
    ? res.snapshots.map((s) => {
        const item = (s && typeof s === 'object' ? s : {}) as Record<string, unknown>;
        return {
          id: item.id as number | string | undefined,
          session_id: item.session_id ? String(item.session_id) : null,
          sampled_at: (item.sampled_at as string | number | undefined) ?? Date.now(),
          balance: asNum(item.balance, 0),
          rate_per_hour: asNum(item.rate_per_hour, 0),
          delta: asNum(item.delta, 0),
          source: item.source ? String(item.source) : 'poll',
        };
      })
    : [];
  const by_accelerator = Array.isArray(res.by_accelerator)
    ? res.by_accelerator.map((b) => {
        const item = (b && typeof b === 'object' ? b : {}) as Record<string, unknown>;
        return {
          accelerator: String(item.accelerator ?? 'L4').toUpperCase(),
          cu_spent: asNum(item.cu_spent ?? item.total_cu, 0),
          sessions_count: asNum(item.sessions_count ?? item.sessions ?? item.count, 0),
        };
      })
    : [];

  return {
    summary: {
      total_cu_spent: asNum(sum.total_cu_spent, 0),
      total_sessions: asNum(sum.total_sessions, sessions.length),
      completed_jobs: asNum(sum.completed_jobs, 0),
      estimated_cu_saved: asNum(sum.estimated_cu_saved, 0),
      avg_cu_per_job: asNum(sum.avg_cu_per_job, 0),
    },
    sessions,
    snapshots,
    by_accelerator,
    global_usage_redacted: Boolean(res.global_usage_redacted),
  };
}

export async function getSettings(signal?: AbortSignal): Promise<AppSettings> {
  const res = await apiRequest<Record<string, unknown>>('/api/v1/settings', { signal });
  return normalizeSettings(res);
}

export async function patchSettings(
  patch: Partial<AppSettings> & { expected_revision?: number }
): Promise<AppSettings> {
  const cleanPatch: Record<string, unknown> = {};
  for (const key of [
    'revision',
    'watchdog_enabled',
    'idle_minutes',
    'gpu_busy_pct',
    'daily_cu_cap',
    'session_cu_cap',
    'auto_fallback',
    'fallback_chain',
    'auto_stop_on_drain',
    'juicer_mode',
    'theme',
    'language',
  ] as const) {
    if (patch[key] !== undefined) cleanPatch[key] = patch[key];
  }
  const rev = patch.expected_revision ?? patch.revision;
  if (typeof rev === 'number') {
    cleanPatch.expected_revision = rev;
    cleanPatch.revision = rev;
  }
  const res = await apiRequest<Record<string, unknown>>('/api/v1/settings', {
    method: 'PATCH',
    body: JSON.stringify(cleanPatch),
  });
  return normalizeSettings(res);
}

export async function getAdminOverview(): Promise<AdminOverviewSummary | null> {
  try {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/admin/overview');
    return {
      owner_floor_cu: asOptNum(res.owner_floor_cu),
      effective_balance_cu: asOptNum(res.effective_balance_cu),
      shared_headroom_cu: asOptNum(res.shared_headroom_cu),
    };
  } catch (err) {
    if (err instanceof ApiClientError && err.status === 404) return null;
    throw err;
  }
}

export async function getAdminFleet(): Promise<AdminFleetResponse> {
  const res = await apiRequest<Record<string, unknown>>('/api/v1/admin/fleet');
  const rawItems = Array.isArray(res.items)
    ? res.items
    : Array.isArray(res.active_sessions)
      ? res.active_sessions
      : [];
  const items: AdminFleetItem[] = rawItems.map((entry) => {
    const e = (entry && typeof entry === 'object' ? entry : {}) as Record<string, unknown>;
    return {
      session_id: String(e.session_id ?? e.id ?? ''),
      provider_id: e.provider_id ? String(e.provider_id) : null,
      owner: String(e.owner ?? 'unknown'),
      owner_display_name: e.owner_display_name ? String(e.owner_display_name) : null,
      name: String(e.name ?? 'main'),
      accelerator: String(e.accelerator ?? 'L4').toUpperCase(),
      status: String(e.status ?? 'RUNNING').toUpperCase(),
      allocation_phase: String(e.allocation_phase ?? 'IDENTIFIED').toUpperCase() as AllocationPhase,
      rate_per_hour: asNum(e.rate_per_hour, 0),
      cu_used: asNum(e.cu_used, 0),
      cu_cap: asOptNum(e.cu_cap),
      stop_buffer_cu: asNum(e.stop_buffer_cu, 0),
      started_at_ms: asOptNum(e.started_at_ms),
      gpu_util: asOptNum(e.gpu_util),
      vram_used_mb: asOptNum(e.vram_used_mb),
      vram_total_mb: asOptNum(e.vram_total_mb),
      active_recipes: Array.isArray(e.active_recipes) ? e.active_recipes.map(String) : [],
      external_unmanaged: Boolean(e.external_unmanaged),
      access_epoch: asNum(e.access_epoch, 1),
    };
  });
  return {
    items,
    active_count: asNum(res.active_count ?? res.total_active_count, items.length),
    max_concurrent_sessions: asNum(res.max_concurrent_sessions, 1),
    cleanup_pending_count: asNum(res.cleanup_pending_count, 0),
    deployment_role: String(res.deployment_role) === 'preview' ? 'preview' : 'active',
    accept_paid_starts: typeof res.accept_paid_starts === 'boolean' ? res.accept_paid_starts : true,
  };
}

export async function getAdminQuotas(): Promise<AdminQuotaPolicyRecord[]> {
  const res = await apiRequest<{ items?: unknown[]; members?: unknown[] }>('/api/v1/admin/quotas');
  const list = Array.isArray(res.items)
    ? res.items
    : Array.isArray(res.members)
      ? res.members
      : [];
  return list.map((raw) => {
    const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
    const base = normalizeQuotaSummary(r)!;
    return {
      ...base,
      owner: String(r.owner ?? ''),
      display_name: typeof r.display_name === 'string' ? r.display_name : null,
      policy_source: String(r.policy_source) === 'plugin' ? 'plugin' : 'core',
      source_revision: asNum(r.source_revision, 1),
      updated_by: String(r.updated_by ?? 'system'),
      updated_at_ms: asNum(r.updated_at_ms, 0),
    };
  });
}

export async function patchAdminQuota(
  owner: string,
  patch: {
    expected_revision: number;
    compute_enabled?: boolean;
    plan_name?: string;
    daily_cu_cap?: number | null;
    period_cu_cap?: number | null;
    session_cu_cap?: number | null;
    allowed_accelerators?: string[];
    max_concurrent_sessions?: number;
    unfreeze?: boolean;
    reason?: string;
  }
): Promise<MemberQuotaSummary> {
  const res = await apiRequest<Record<string, unknown>>(
    `/api/v1/admin/quotas/${encodeURIComponent(owner)}`,
    { method: 'PATCH', body: JSON.stringify(patch) }
  );
  return normalizeQuotaSummary(res.quota ?? res)!;
}

export async function terminateOwnerSessions(
  owner: string,
  payload: { reason?: string; freeze_compute?: boolean; expected_revision?: number } = {}
): Promise<OperationResponse> {
  const res = await apiRequest<Record<string, unknown>>(
    `/api/v1/admin/owners/${encodeURIComponent(owner)}/terminate`,
    {
      method: 'POST',
      body: JSON.stringify({
        reason: payload.reason ?? 'admin_revoked',
        freeze_compute: payload.freeze_compute ?? true,
        confirmed: true,
        ...(payload.expected_revision !== undefined
          ? { expected_revision: payload.expected_revision }
          : {}),
      }),
    }
  );
  return normalizeOperation(res);
}

export async function triggerDownloadFromEndpoint(
  url: string,
  fallbackFilename: string
): Promise<void> {
  const response = await fetch(url, { credentials: 'same-origin' });
  if (!response.ok) {
    throw new ApiClientError(response.status, `http_${response.status}`, `Download failed (${response.status})`);
  }
  const blob = await response.blob();
  let filename = fallbackFilename;
  const disposition = response.headers.get('content-disposition');
  if (disposition) {
    const match = /filename\*?=(?:UTF-8'')?["']?([^"';]+)["']?/i.exec(disposition);
    if (match?.[1]) filename = decodeURIComponent(match[1]);
  }
  triggerBlobDownload(blob, filename);
}
