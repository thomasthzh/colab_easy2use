import {
  CANONICAL_GPUS,
  CANONICAL_RECIPES,
  computeLocalJuicer,
  computeVramFitForValues,
} from './math';
import type {
  AcceleratorSpec,
  AnalyticsResponse,
  AppSettings,
  AuthUser,
  BatchJob,
  CreateJobPayload,
  DatasetFormat,
  DatasetItem,
  DatasetValidationResult,
  EventLogItem,
  GpuStartPayload,
  GpuStartResponse,
  JobsListResponse,
  JuicerMode,
  JuicerOutcome,
  LogoutResponse,
  LoraMathRequest,
  LoraMathResponse,
  OverviewState,
  ReadyHealth,
  RecipeItem,
  RecipeLaunchResponse,
  SessionRecord,
  StopAllResponse,
  TelemetrySample,
  VramEstimateRequest,
  VramEstimateResponse,
} from './types';

export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId?: string;
  readonly details?: Record<string, unknown>;

  constructor(
    status: number,
    code: string,
    message: string,
    requestId?: string,
    details?: Record<string, unknown>
  ) {
    super(message);
    this.name = 'ApiClientError';
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.details = details;
  }
}

const STATE_CACHE_KEY = 'colab_cached_overview_v3';
const LEGACY_CACHE_KEYS = ['colab_cached_overview_v1', 'colab_cached_overview_v2'];

export function generateIdempotencyKey(prefix = 'ui'): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}-${crypto.randomUUID()}`;
  }
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function asNumber(val: unknown, fallback = 0): number {
  if (typeof val === 'number' && Number.isFinite(val)) return val;
  if (typeof val === 'string' && val.trim() !== '') {
    const n = Number(val);
    if (Number.isFinite(n)) return n;
  }
  return fallback;
}

function asNullableNumber(val: unknown): number | null {
  if (val === null || val === undefined || val === '') return null;
  if (typeof val === 'number' && Number.isFinite(val)) return val;
  if (typeof val === 'string') {
    const n = Number(val);
    if (Number.isFinite(n)) return n;
  }
  return null;
}

export function normalizeSession(raw: unknown): SessionRecord {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  let activeRecipes: string[] = [];
  if (Array.isArray(r.active_recipes)) {
    activeRecipes = r.active_recipes.map(String);
  } else if (typeof r.active_recipes_json === 'string') {
    try {
      const parsed = JSON.parse(r.active_recipes_json);
      if (Array.isArray(parsed)) activeRecipes = parsed.map(String);
    } catch {
      activeRecipes = [];
    }
  }
  return {
    id: String(r.id ?? r.session_id ?? 'main'),
    provider_id: r.provider_id ? String(r.provider_id) : null,
    owner: r.owner ? String(r.owner) : 'local',
    name: String(r.name ?? r.session_name ?? 'main'),
    accelerator: String(r.accelerator ?? 'L4').toUpperCase(),
    high_mem: Boolean(r.high_mem),
    status: String(r.status ?? 'STOPPED').toUpperCase(),
    allow_scheduler: Boolean(r.allow_scheduler),
    external_unmanaged: Boolean(r.external_unmanaged),
    created_at: (r.created_at as string | number | null | undefined) ?? null,
    started_at: (r.started_at as string | number | null | undefined) ?? null,
    stopped_at: (r.stopped_at as string | number | null | undefined) ?? null,
    last_probe_at: asNullableNumber(r.last_probe_at),
    gpu_util: asNullableNumber(r.gpu_util),
    vram_used_mb: asNullableNumber(r.vram_used_mb),
    vram_total_mb: asNullableNumber(r.vram_total_mb),
    temp_c: asNullableNumber(r.temp_c),
    power_w: asNullableNumber(r.power_w),
    cu_used: asNumber(r.cu_used, 0),
    cu_cap: r.cu_cap === null || r.cu_cap === undefined ? null : asNumber(r.cu_cap, 20),
    rate_per_hour: asNumber(r.rate_per_hour, 0),
    stop_reason: r.stop_reason ? String(r.stop_reason) : null,
    error: r.error ? String(r.error) : null,
    active_recipes: activeRecipes,
  };
}

export function normalizeRecipe(raw: unknown, targetGpuVramGb: number | null = 24): RecipeItem {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const id = String(r.id ?? 'tool');
  const fallback = CANONICAL_RECIPES.find((item) => item.id === id);
  const minVram = asNumber(r.min_vram_gb, fallback?.min_vram_gb ?? 0);
  const recVram = asNumber(r.recommended_vram_gb, fallback?.recommended_vram_gb ?? minVram);
  const requiresGpu =
    typeof r.requires_gpu === 'boolean' ? r.requires_gpu : (fallback?.requires_gpu ?? minVram > 0);
  const computed = computeVramFitForValues(minVram, recVram, requiresGpu, targetGpuVramGb);

  const rawFit = String(r.vram_fit ?? '').toLowerCase();
  const validFit =
    rawFit === 'fits' || rawFit === 'tight' || rawFit === 'insufficient' || rawFit === 'unknown'
      ? rawFit
      : computed.fit;

  const status = String(r.status ?? fallback?.status ?? 'idle').toLowerCase();
  const stage = String(r.stage ?? status);
  const progressPct = Math.min(
    100,
    Math.max(0, asNumber(r.progress_pct, status === 'running' || status === 'ready' ? 100 : 0))
  );

  return {
    id,
    name: String(r.name ?? fallback?.name ?? id),
    stars: String(r.stars ?? fallback?.stars ?? '10k+'),
    category: String(r.category ?? fallback?.category ?? 'ops'),
    min_vram_gb: minVram,
    recommended_vram_gb: recVram,
    description_zh: String(r.description_zh ?? fallback?.description_zh ?? ''),
    description_en: String(r.description_en ?? fallback?.description_en ?? ''),
    proxy_path: String(r.proxy_path ?? fallback?.proxy_path ?? `/${id}/`),
    port_key: String(r.port_key ?? fallback?.port_key ?? id),
    requires_gpu: requiresGpu,
    status,
    stage,
    progress_pct: progressPct,
    stage_message: String(r.stage_message ?? r.message ?? ''),
    error: r.error ? String(r.error) : null,
    vram_fit: validFit,
    vram_reason_zh: String(r.vram_reason_zh || computed.reason_zh),
    vram_reason_en: String(r.vram_reason_en || computed.reason_en),
    install_eta_s: asNumber(r.install_eta_s, fallback?.install_eta_s ?? 30),
  };
}

export function normalizeEventLog(raw: unknown, fallbackId = 0): EventLogItem {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const lvl = String(r.level ?? 'info').toLowerCase();
  const level: EventLogItem['level'] =
    lvl === 'warn' || lvl === 'warning'
      ? 'warn'
      : lvl === 'error'
        ? 'error'
        : lvl === 'success'
          ? 'success'
          : 'info';

  let payload: Record<string, unknown> | null = null;
  if (r.payload && typeof r.payload === 'object') {
    payload = r.payload as Record<string, unknown>;
  } else if (typeof r.payload_json === 'string' && r.payload_json) {
    try {
      payload = JSON.parse(r.payload_json) as Record<string, unknown>;
    } catch {
      payload = null;
    }
  }

  return {
    id: asNumber(r.id, fallbackId),
    created_at: (r.created_at as string | number | undefined) ?? Date.now(),
    level,
    type: String(r.type ?? r.event_type ?? r.event ?? 'system'),
    entity_id: r.entity_id ? String(r.entity_id) : null,
    message: String(r.message ?? r.msg ?? ''),
    payload,
  };
}

export function buildUnresolvedOverviewState(): OverviewState {
  return {
    bootstrapped: false,
    instance_id: null,
    user: { id: 'local', roles: [], mode: 'unknown', can_logout: false, login_url: null },
    mock_mode: null,
    busy: false,
    busy_action: '',
    usage: {
      balance: null,
      rate_per_hour: 0,
      active_assignments: 0,
      daily_used: 0,
      daily_cap: null,
      session_cap: null,
      active_reserved: 0,
      available_to_commit: null,
      estimated_cu_saved: 0,
      stale: true,
      updated_at: null,
      error: null,
    },
    active_session: null,
    sessions: [],
    accelerators: CANONICAL_GPUS,
    juicer: null,
    telemetry_history: [],
    tunnel: {
      alive: false,
      session: null,
      ports: { marimo: false, llama: false, comfy: false, webui: false, files: false, tb: false },
    },
    watchdog: {
      enabled: true,
      idle_minutes: 45,
      gpu_busy_pct: 5,
      idle_seconds: 0,
      veto_reason: null,
    },
    queue: {
      pending: 0,
      running: 0,
      paused: false,
      auto_stop_on_drain: true,
    },
    recipes: CANONICAL_RECIPES,
    logs: [],
  };
}

export function normalizeOverviewState(raw: unknown, authoritative = true): OverviewState {
  const base = buildUnresolvedOverviewState();
  if (!raw || typeof raw !== 'object') return base;
  const r = raw as Record<string, unknown>;

  const u = (r.usage && typeof r.usage === 'object' ? r.usage : {}) as Record<string, unknown>;
  const balance = asNullableNumber(u.balance);
  const usage = {
    balance,
    rate_per_hour: asNumber(u.rate_per_hour, 0),
    active_assignments: asNumber(u.active_assignments, 0),
    daily_used: asNumber(u.daily_used, 0),
    daily_cap: u.daily_cap === null || u.daily_cap === undefined ? null : asNumber(u.daily_cap, 100),
    session_cap:
      u.session_cap === null || u.session_cap === undefined ? null : asNumber(u.session_cap, 40),
    active_reserved:
      u.active_reserved !== undefined ? asNumber(u.active_reserved, 0) : undefined,
    available_to_commit:
      u.available_to_commit !== undefined ? asNullableNumber(u.available_to_commit) : undefined,
    min_launch_cu: u.min_launch_cu !== undefined ? asNumber(u.min_launch_cu, 0) : undefined,
    estimated_cu_saved: asNumber(u.estimated_cu_saved, 0),
    stale: authoritative ? Boolean(u.stale) : true,
    updated_at: asNullableNumber(u.updated_at),
    error: u.error ? String(u.error) : null,
  };

  const userObj = (r.user && typeof r.user === 'object' ? r.user : {}) as Record<string, unknown>;
  const userMode = String(userObj.mode ?? 'none');
  const user: AuthUser = {
    id: String(userObj.id ?? 'local'),
    roles: Array.isArray(userObj.roles) ? userObj.roles.map(String) : ['user'],
    mode: userMode,
    can_logout: Boolean(userObj.can_logout ?? (userMode === 'token' || userMode === 'plugin')),
    login_url: userObj.login_url ? String(userObj.login_url) : null,
  };

  const activeSession = r.active_session ? normalizeSession(r.active_session) : null;
  const sessions = Array.isArray(r.sessions) ? r.sessions.map(normalizeSession) : [];

  const accelerators: AcceleratorSpec[] =
    Array.isArray(r.accelerators) && r.accelerators.length > 0
      ? r.accelerators.map((acc) => {
          const a = (acc && typeof acc === 'object' ? acc : {}) as Record<string, unknown>;
          const id = String(a.id ?? 'L4').toUpperCase() as AcceleratorSpec['id'];
          const canonical = CANONICAL_GPUS.find((g) => g.id === id);
          return {
            id,
            name: String(a.name ?? canonical?.name ?? id),
            vram_gb: asNumber(a.vram_gb, canonical?.vram_gb ?? 24),
            rate_per_hour: asNumber(a.rate_per_hour, canonical?.rate_per_hour ?? 1.6),
            tier: String(a.tier ?? canonical?.tier ?? 'Balanced'),
            tier_zh: String(a.tier_zh ?? canonical?.tier_zh ?? '均衡档'),
          };
        })
      : CANONICAL_GPUS;

  const jRaw = (r.juicer && typeof r.juicer === 'object' ? r.juicer : null) as Record<
    string,
    unknown
  > | null;
  const jModeRaw = String(jRaw?.mode ?? 'balanced').toLowerCase();
  const jMode: JuicerMode =
    jModeRaw === 'economy' || jModeRaw === 'fastest' ? jModeRaw : 'balanced';
  const fallbackJuicer = balance !== null ? computeLocalJuicer(balance, jMode) : null;
  const juicer: JuicerOutcome | null = jRaw
    ? {
        lora_runs: asNumber(jRaw.lora_runs, fallbackJuicer?.lora_runs ?? 0),
        video_clips: asNumber(jRaw.video_clips, fallbackJuicer?.video_clips ?? 0),
        image_gens: asNumber(jRaw.image_gens, fallbackJuicer?.image_gens ?? 0),
        hours_by_gpu:
          jRaw.hours_by_gpu && typeof jRaw.hours_by_gpu === 'object'
            ? Object.fromEntries(
                Object.entries(jRaw.hours_by_gpu as Record<string, unknown>).map(([k, v]) => [
                  k,
                  asNumber(v, 0),
                ])
              )
            : (fallbackJuicer?.hours_by_gpu ?? {}),
        recommended_gpu: String(jRaw.recommended_gpu ?? fallbackJuicer?.recommended_gpu ?? 'L4'),
        mode: jMode,
      }
    : fallbackJuicer;

  const telemetry_history: TelemetrySample[] = Array.isArray(r.telemetry_history)
    ? r.telemetry_history.map((s) => {
        const item = (s && typeof s === 'object' ? s : {}) as Record<string, unknown>;
        const rawTs = asNullableNumber(item.ts);
        const vramMb = asNullableNumber(item.vram_used_mb);
        const vramTotalMb = asNullableNumber(item.vram_total_mb);
        return {
          ts: rawTs !== null && rawTs > 0 ? rawTs : 0,
          gpu_util: asNullableNumber(item.gpu_util),
          vram_used_gb:
            asNullableNumber(item.vram_used_gb) ??
            (vramMb !== null ? Number((vramMb / 1024).toFixed(2)) : null),
          vram_total_gb:
            asNullableNumber(item.vram_total_gb) ??
            (vramTotalMb !== null ? Number((vramTotalMb / 1024).toFixed(2)) : null),
          temp_c: asNullableNumber(item.temp_c),
          power_w: asNullableNumber(item.power_w),
        };
      })
    : [];

  const tRaw = (r.tunnel && typeof r.tunnel === 'object' ? r.tunnel : {}) as Record<
    string,
    unknown
  >;
  const portsRaw = (tRaw.ports && typeof tRaw.ports === 'object' ? tRaw.ports : {}) as Record<
    string,
    unknown
  >;
  const tunnel = {
    alive: Boolean(tRaw.alive),
    session: tRaw.session ? String(tRaw.session) : null,
    ports: {
      marimo: Boolean(portsRaw.marimo),
      llama: Boolean(portsRaw.llama),
      comfy: Boolean(portsRaw.comfy),
      webui: Boolean(portsRaw.webui),
      files: Boolean(portsRaw.files),
      tb: Boolean(portsRaw.tb),
    },
  };

  const wRaw = (r.watchdog && typeof r.watchdog === 'object' ? r.watchdog : {}) as Record<
    string,
    unknown
  >;
  const watchdog = {
    enabled: typeof wRaw.enabled === 'boolean' ? wRaw.enabled : true,
    idle_minutes: asNumber(wRaw.idle_minutes, 45),
    gpu_busy_pct: asNumber(wRaw.gpu_busy_pct, 5),
    idle_seconds: asNumber(wRaw.idle_seconds, 0),
    veto_reason: wRaw.veto_reason ? String(wRaw.veto_reason) : null,
  };

  const qRaw = (r.queue && typeof r.queue === 'object' ? r.queue : {}) as Record<string, unknown>;
  const queue = {
    pending: asNumber(qRaw.pending, 0),
    running: asNumber(qRaw.running, 0),
    paused: Boolean(qRaw.paused),
    auto_stop_on_drain:
      typeof qRaw.auto_stop_on_drain === 'boolean' ? qRaw.auto_stop_on_drain : true,
  };

  const activeGpuVram = activeSession
    ? (accelerators.find((g) => g.id === activeSession.accelerator)?.vram_gb ?? 24)
    : 24;

  const recipes =
    Array.isArray(r.recipes) && r.recipes.length > 0
      ? r.recipes.map((item) => normalizeRecipe(item, activeGpuVram))
      : CANONICAL_RECIPES.map((item) => normalizeRecipe(item, activeGpuVram));

  const logs = Array.isArray(r.logs)
    ? r.logs.map((item, idx) => normalizeEventLog(item, idx + 1))
    : [];

  return {
    bootstrapped: authoritative,
    instance_id: authoritative && r.instance_id ? String(r.instance_id) : null,
    user,
    mock_mode: authoritative && typeof r.mock_mode === 'boolean' ? r.mock_mode : null,
    busy: Boolean(r.busy),
    busy_action: String(r.busy_action ?? ''),
    usage,
    active_session: activeSession,
    sessions,
    accelerators,
    juicer,
    telemetry_history,
    tunnel,
    watchdog,
    queue,
    recipes,
    logs,
  };
}

export function clearCachedOverviewState(): void {
  try {
    localStorage.removeItem(STATE_CACHE_KEY);
    for (const k of LEGACY_CACHE_KEYS) {
      localStorage.removeItem(k);
    }
  } catch {
    // ignore
  }
}

export function loadCachedOverviewState(): OverviewState {
  try {
    for (const k of LEGACY_CACHE_KEYS) {
      localStorage.removeItem(k);
    }
    const raw = localStorage.getItem(STATE_CACHE_KEY);
    if (!raw) return buildUnresolvedOverviewState();
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    const userObj = (parsed?.user && typeof parsed.user === 'object' ? parsed.user : {}) as Record<
      string,
      unknown
    >;
    if (String(userObj.mode ?? 'none') !== 'none') {
      localStorage.removeItem(STATE_CACHE_KEY);
      return buildUnresolvedOverviewState();
    }
    return normalizeOverviewState(parsed, false);
  } catch {
    return buildUnresolvedOverviewState();
  }
}

export function saveCachedOverviewState(state: OverviewState): void {
  try {
    if (state.user.mode !== 'none') {
      localStorage.removeItem(STATE_CACHE_KEY);
      return;
    }
    const sanitized = {
      user: { id: 'local', roles: state.user.roles, mode: 'none' },
      usage: state.usage,
      juicer: state.juicer,
      watchdog: state.watchdog,
      queue: state.queue,
    };
    localStorage.setItem(STATE_CACHE_KEY, JSON.stringify(sanitized));
  } catch {
    // ignore storage quota errors
  }
}

async function apiRequest<T>(
  path: string,
  options: RequestInit & { idempotencyKey?: string } = {}
): Promise<T> {
  const headers = new Headers(options.headers ?? {});
  if (!headers.has('Accept')) {
    headers.set('Accept', 'application/json');
  }
  if (options.body && typeof options.body === 'string' && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  if (options.idempotencyKey) {
    headers.set('Idempotency-Key', options.idempotencyKey);
  }

  const response = await fetch(path, {
    ...options,
    headers,
    credentials: 'same-origin',
  });

  if (response.status === 204) {
    return undefined as T;
  }

  const contentType = response.headers.get('content-type') ?? '';
  const isJson = contentType.includes('application/json');
  const body = isJson
    ? await response.json().catch(() => null)
    : await response.text().catch(() => '');

  if (!response.ok) {
    if (body && typeof body === 'object' && 'error' in body) {
      const env = body as {
        error?: { code?: string; message?: string; details?: Record<string, unknown> };
        request_id?: string;
        detail?: string;
      };
      throw new ApiClientError(
        response.status,
        env.error?.code ?? `http_${response.status}`,
        env.error?.message ?? env.detail ?? `HTTP ${response.status}`,
        env.request_id,
        env.error?.details
      );
    }
    const detailMsg =
      body && typeof body === 'object' && 'detail' in body
        ? String((body as { detail: unknown }).detail)
        : typeof body === 'string' && body.trim()
          ? body.slice(0, 180)
          : `Request failed with status ${response.status}`;
    throw new ApiClientError(response.status, `http_${response.status}`, detailMsg);
  }

  return body as T;
}

export function normalizeBatchJob(raw: unknown): BatchJob {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  let payload: Record<string, unknown> = {};
  if (r.payload && typeof r.payload === 'object') {
    payload = r.payload as Record<string, unknown>;
  } else if (typeof r.payload_json === 'string' && r.payload_json) {
    try {
      payload = JSON.parse(r.payload_json) as Record<string, unknown>;
    } catch {
      payload = {};
    }
  }
  const jt = String(r.job_type ?? 'lora_finetune');
  const job_type: BatchJob['job_type'] =
    jt === 'comfy_batch' || jt === 'hf_download' || jt === 'custom_python' ? jt : 'lora_finetune';

  return {
    id: String(r.id ?? ''),
    owner: r.owner ? String(r.owner) : 'local',
    session_id: r.session_id ? String(r.session_id) : null,
    dataset_id: r.dataset_id ? String(r.dataset_id) : null,
    name: String(r.name ?? 'Untitled Job'),
    job_type,
    payload,
    accelerator_pref: String(r.accelerator_pref ?? 'L4').toUpperCase(),
    estimated_cu: asNumber(r.estimated_cu, 1.5),
    cu_used: asNumber(r.cu_used, 0),
    status: String(r.status ?? 'QUEUED').toUpperCase(),
    priority: asNumber(r.priority, 50),
    retries: asNumber(r.retries, 0),
    max_retries: asNumber(r.max_retries, 2),
    progress_pct: Math.min(100, Math.max(0, asNumber(r.progress_pct, 0))),
    created_at: (r.created_at as string | number | undefined) ?? Date.now(),
    started_at: (r.started_at as string | number | null | undefined) ?? null,
    finished_at: (r.finished_at as string | number | null | undefined) ?? null,
    exit_code: asNullableNumber(r.exit_code),
    log_text: String(r.log_text ?? ''),
    artifact_checksum: r.artifact_checksum ? String(r.artifact_checksum) : null,
    error: r.error ? String(r.error) : null,
  };
}

export function normalizeDatasetItem(raw: unknown): DatasetItem {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const fmtRaw = String(r.format ?? 'alpaca').toLowerCase();
  const format: DatasetFormat =
    fmtRaw === 'sharegpt' || fmtRaw === 'jsonl' ? fmtRaw : 'alpaca';
  let validation_errors: DatasetItem['validation_errors'] = [];
  if (Array.isArray(r.validation_errors)) {
    validation_errors = r.validation_errors as DatasetItem['validation_errors'];
  } else if (typeof r.validation_errors_json === 'string' && r.validation_errors_json) {
    try {
      const parsed = JSON.parse(r.validation_errors_json);
      if (Array.isArray(parsed)) validation_errors = parsed;
    } catch {
      validation_errors = [];
    }
  }
  return {
    id: String(r.id ?? ''),
    owner: r.owner ? String(r.owner) : 'local',
    name: String(r.name ?? 'Dataset'),
    format,
    row_count: asNumber(r.row_count, 0),
    valid_rows: asNumber(r.valid_rows, 0),
    invalid_rows: asNumber(r.invalid_rows, 0),
    size_bytes: asNumber(r.size_bytes, 0),
    sha256: String(r.sha256 ?? ''),
    content_text: typeof r.content_text === 'string' ? r.content_text : undefined,
    validation_errors,
    created_at: (r.created_at as string | number | undefined) ?? Date.now(),
    updated_at: (r.updated_at as string | number | undefined) ?? Date.now(),
    server_updated_at: asNullableNumber(r.updated_at),
  };
}

export const api = {
  async getAuthMe(): Promise<AuthUser> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/auth/me');
    const mode = String(res.mode ?? 'none');
    return {
      id: String(res.id ?? 'local'),
      roles: Array.isArray(res.roles) ? res.roles.map(String) : ['user'],
      mode,
      can_logout: Boolean(res.can_logout ?? (mode === 'token' || mode === 'plugin')),
      login_url: res.login_url ? String(res.login_url) : null,
    };
  },

  async loginWithToken(tokenValue: string): Promise<{ authenticated: boolean }> {
    return apiRequest<{ authenticated: boolean }>('/api/v1/auth/login', {
      method: 'POST',
      body: JSON.stringify({ token: tokenValue }),
    });
  },

  async logout(): Promise<LogoutResponse> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/auth/logout', {
      method: 'POST',
    });
    return {
      ok: Boolean(res?.ok ?? true),
      redirect_url: res?.redirect_url ? String(res.redirect_url) : null,
      login_url: res?.login_url ? String(res.login_url) : null,
    };
  },

  async getReadyHealth(): Promise<ReadyHealth> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/health/ready');
    return {
      ok: Boolean(res.ok),
      db: Boolean(res.db ?? false),
      provider: String(res.provider ?? 'mock'),
      mock: Boolean(res.mock ?? false),
      auth_mode: String(res.auth_mode ?? 'none'),
      instance_id: res.instance_id ? String(res.instance_id) : null,
    };
  },

  /**
   * Fetches /api/v1/state WITHOUT writing cache prematurely — caller gates cache commit
   * by sequence number & auth epoch so superseded responses can never poison storage!
   */
  async getState(refresh = false, signal?: AbortSignal): Promise<OverviewState> {
    const raw = await apiRequest<unknown>(`/api/v1/state${refresh ? '?refresh=1' : ''}`, {
      signal,
    });
    return normalizeOverviewState(raw, true);
  },

  async startGpu(payload: GpuStartPayload, idempotencyKey: string): Promise<GpuStartResponse> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/gpu/start', {
      method: 'POST',
      idempotencyKey,
      body: JSON.stringify(payload),
    });
    return {
      ok: Boolean(res.ok ?? true),
      session: normalizeSession(res.session),
      fallback_used: Boolean(res.fallback_used),
      requested_accelerator: String(res.requested_accelerator ?? payload.accelerator),
      actual_accelerator: String(
        res.actual_accelerator ??
          (res.session as Record<string, unknown> | undefined)?.accelerator ??
          payload.accelerator
      ),
    };
  },

  async stopGpu(sessionId: string): Promise<{ ok: boolean; session: SessionRecord }> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/gpu/stop', {
      method: 'POST',
      body: JSON.stringify({ session_id: sessionId }),
    });
    return {
      ok: Boolean(res.ok ?? true),
      session: normalizeSession(res.session),
    };
  },

  async stopAllGpus(): Promise<StopAllResponse> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/gpu/stop-all', {
      method: 'POST',
      body: JSON.stringify({ confirmed: true }),
    });
    const cleanupPendingCount = asNumber(res.cleanup_pending_count, 0);
    return {
      ok: typeof res.ok === 'boolean' ? res.ok : cleanupPendingCount === 0,
      stopped_count: asNumber(res.stopped_count, 0),
      cleanup_pending_count: cleanupPendingCount,
      error: res.error ? String(res.error) : null,
    };
  },

  async restartTunnel(sessionName = 'main'): Promise<{ ok: boolean }> {
    return apiRequest<{ ok: boolean }>('/api/v1/tunnel/restart', {
      method: 'POST',
      body: JSON.stringify({ session_name: sessionName }),
    });
  },

  async execPreset(
    preset: 'nvidia-smi' | 'llama-log' | 'comfy-log' | 'webui-log' | 'disk-usage',
    sessionName = 'main'
  ): Promise<{ ok: boolean; output: string }> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/exec', {
      method: 'POST',
      body: JSON.stringify({ session_name: sessionName, preset }),
    });
    return {
      ok: Boolean(res.ok ?? true),
      output: String(res.output ?? ''),
    };
  },

  async getRecipes(gpu: string, gpuVramGb: number, signal?: AbortSignal): Promise<RecipeItem[]> {
    const res = await apiRequest<{ items?: unknown[] }>(
      `/api/v1/recipes?gpu=${encodeURIComponent(gpu)}`,
      { signal }
    );
    const items = Array.isArray(res.items) ? res.items : [];
    return items.length > 0
      ? items.map((item) => normalizeRecipe(item, gpuVramGb))
      : CANONICAL_RECIPES.map((item) => normalizeRecipe(item, gpuVramGb));
  },

  async launchRecipe(
    recipeId: string,
    sessionName = 'main',
    sessionId?: string | null
  ): Promise<RecipeLaunchResponse> {
    const payload: Record<string, unknown> = {
      session_name: sessionName,
      confirmed: true,
    };
    if (sessionId) {
      payload.session_id = sessionId;
    }
    const res = await apiRequest<Record<string, unknown>>(
      `/api/v1/recipes/${encodeURIComponent(recipeId)}/launch`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      }
    );
    return {
      ok: Boolean(res.ok ?? true),
      recipe_id: String(res.recipe_id ?? recipeId),
      status: String(res.status ?? 'deploying'),
      error: res.error ? String(res.error) : null,
    };
  },

  async getJobs(): Promise<JobsListResponse> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/jobs');
    const items = Array.isArray(res.items) ? res.items.map(normalizeBatchJob) : [];
    return {
      items,
      paused: Boolean(res.paused),
      auto_stop_on_drain:
        typeof res.auto_stop_on_drain === 'boolean' ? res.auto_stop_on_drain : true,
      estimated_total_cu: asNumber(
        res.estimated_total_cu,
        items.reduce((acc, item) => acc + item.estimated_cu, 0)
      ),
    };
  },

  async createJob(payload: CreateJobPayload): Promise<BatchJob> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/jobs', {
      method: 'POST',
      idempotencyKey: generateIdempotencyKey('job'),
      body: JSON.stringify(payload),
    });
    return normalizeBatchJob(res.item ?? res);
  },

  async updateJob(
    jobId: string,
    patch: { priority?: number; name?: string; accelerator_pref?: string }
  ): Promise<BatchJob> {
    const res = await apiRequest<Record<string, unknown>>(
      `/api/v1/jobs/${encodeURIComponent(jobId)}`,
      {
        method: 'PATCH',
        body: JSON.stringify(patch),
      }
    );
    return normalizeBatchJob(res.item ?? res);
  },

  async cancelJob(jobId: string): Promise<BatchJob> {
    const res = await apiRequest<Record<string, unknown>>(
      `/api/v1/jobs/${encodeURIComponent(jobId)}/cancel`,
      { method: 'POST' }
    );
    return normalizeBatchJob(res.item ?? res);
  },

  async retryJob(jobId: string): Promise<BatchJob> {
    const res = await apiRequest<Record<string, unknown>>(
      `/api/v1/jobs/${encodeURIComponent(jobId)}/retry`,
      { method: 'POST' }
    );
    return normalizeBatchJob(res.item ?? res);
  },

  async deleteJob(jobId: string): Promise<void> {
    await apiRequest(`/api/v1/jobs/${encodeURIComponent(jobId)}`, { method: 'DELETE' });
  },

  async controlQueue(
    action: 'pause' | 'resume' | 'drain_now' | 'toggle_auto_stop',
    autoStopOnDrain?: boolean
  ): Promise<void> {
    await apiRequest('/api/v1/jobs/control', {
      method: 'POST',
      body: JSON.stringify({
        action,
        ...(autoStopOnDrain !== undefined ? { auto_stop_on_drain: autoStopOnDrain } : {}),
      }),
    });
  },

  async estimateVram(
    payload: VramEstimateRequest,
    signal?: AbortSignal
  ): Promise<VramEstimateResponse> {
    return apiRequest<VramEstimateResponse>('/api/v1/learning/vram-estimate', {
      method: 'POST',
      signal,
      body: JSON.stringify(payload),
    });
  },

  async calcLoraMath(
    payload: LoraMathRequest,
    signal?: AbortSignal
  ): Promise<LoraMathResponse> {
    return apiRequest<LoraMathResponse>('/api/v1/learning/lora-math', {
      method: 'POST',
      signal,
      body: JSON.stringify(payload),
    });
  },

  async calcJuicer(balance: number, mode: JuicerMode): Promise<JuicerOutcome> {
    return apiRequest<JuicerOutcome>('/api/v1/learning/cu-juicer', {
      method: 'POST',
      body: JSON.stringify({ balance, mode }),
    });
  },

  async getDatasets(): Promise<DatasetItem[]> {
    const res = await apiRequest<{ items?: unknown[] }>('/api/v1/datasets');
    return Array.isArray(res.items) ? res.items.map(normalizeDatasetItem) : [];
  },

  async createDataset(payload: {
    name: string;
    format: DatasetFormat;
    content_text: string;
  }): Promise<DatasetItem> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/datasets', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
    return normalizeDatasetItem(res.item ?? res);
  },

  async updateDataset(
    datasetId: string,
    payload: {
      name: string;
      format: DatasetFormat;
      content_text: string;
      expected_updated_at?: number | null;
      expected_sha256?: string | null;
    }
  ): Promise<DatasetItem> {
    const bodyObj: Record<string, unknown> = {
      name: payload.name,
      format: payload.format,
      content_text: payload.content_text,
    };
    if (
      typeof payload.expected_updated_at === 'number' &&
      Number.isFinite(payload.expected_updated_at) &&
      payload.expected_updated_at >= 0
    ) {
      bodyObj.expected_updated_at = Math.trunc(payload.expected_updated_at);
    }
    if (typeof payload.expected_sha256 === 'string' && payload.expected_sha256.trim().length > 0) {
      bodyObj.expected_sha256 = payload.expected_sha256.trim();
    }
    const res = await apiRequest<Record<string, unknown>>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}`,
      {
        method: 'PUT',
        body: JSON.stringify(bodyObj),
      }
    );
    return normalizeDatasetItem(res.item ?? res);
  },

  async validateDataset(
    format: DatasetFormat,
    content_text: string,
    signal?: AbortSignal
  ): Promise<DatasetValidationResult> {
    return apiRequest<DatasetValidationResult>('/api/v1/datasets/validate', {
      method: 'POST',
      signal,
      body: JSON.stringify({ format, content_text }),
    });
  },

  async seedStarterDataset(signal?: AbortSignal): Promise<DatasetItem> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/datasets/starter', {
      method: 'POST',
      signal,
    });
    return normalizeDatasetItem(res.item ?? res);
  },

  async deleteDataset(datasetId: string): Promise<void> {
    await apiRequest(`/api/v1/datasets/${encodeURIComponent(datasetId)}`, {
      method: 'DELETE',
    });
  },

  async getAnalytics(): Promise<AnalyticsResponse> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/analytics');
    const sum = (res.summary && typeof res.summary === 'object' ? res.summary : {}) as Record<
      string,
      unknown
    >;
    const sessions = Array.isArray(res.sessions) ? res.sessions.map(normalizeSession) : [];
    const snapshots = Array.isArray(res.snapshots)
      ? res.snapshots.map((s) => {
          const item = (s && typeof s === 'object' ? s : {}) as Record<string, unknown>;
          return {
            id: item.id as number | string | undefined,
            session_id: item.session_id ? String(item.session_id) : null,
            sampled_at: (item.sampled_at as string | number | undefined) ?? Date.now(),
            balance: asNumber(item.balance, 0),
            rate_per_hour: asNumber(item.rate_per_hour, 0),
            delta: asNumber(item.delta, 0),
            source: item.source ? String(item.source) : 'poll',
          };
        })
      : [];
    const by_accelerator = Array.isArray(res.by_accelerator)
      ? res.by_accelerator.map((b) => {
          const item = (b && typeof b === 'object' ? b : {}) as Record<string, unknown>;
          return {
            accelerator: String(item.accelerator ?? 'L4').toUpperCase(),
            cu_spent: asNumber(item.cu_spent ?? item.total_cu, 0),
            sessions_count: asNumber(item.sessions_count ?? item.sessions ?? item.count, 0),
          };
        })
      : [];

    return {
      summary: {
        total_cu_spent: asNumber(sum.total_cu_spent, 0),
        total_sessions: asNumber(sum.total_sessions, sessions.length),
        completed_jobs: asNumber(sum.completed_jobs, 0),
        estimated_cu_saved: asNumber(sum.estimated_cu_saved, 0),
        avg_cu_per_job: asNumber(sum.avg_cu_per_job, 0),
      },
      sessions,
      snapshots,
      by_accelerator,
    };
  },

  async getSettings(signal?: AbortSignal): Promise<AppSettings> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/settings', { signal });
    return normalizeSettings(res);
  },

  async patchSettings(patch: Partial<AppSettings>): Promise<AppSettings> {
    const allowedKeys: (keyof AppSettings)[] = [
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
    ];
    const cleanPatch: Record<string, unknown> = {};
    for (const key of allowedKeys) {
      if (patch[key] !== undefined) {
        cleanPatch[key] = patch[key];
      }
    }
    const res = await apiRequest<Record<string, unknown>>('/api/v1/settings', {
      method: 'PATCH',
      body: JSON.stringify(cleanPatch),
    });
    return normalizeSettings(res);
  },

  async getEvents(after = 0, limit = 100): Promise<EventLogItem[]> {
    const res = await apiRequest<{ items?: unknown[] }>(
      `/api/v1/events?after=${after}&limit=${limit}`
    );
    return Array.isArray(res.items)
      ? res.items.map((item, idx) => normalizeEventLog(item, after + idx + 1))
      : [];
  },
};

function normalizeSettings(res: Record<string, unknown>): AppSettings {
  const jRaw = String(res.juicer_mode ?? 'balanced').toLowerCase();
  const juicer_mode: JuicerMode =
    jRaw === 'economy' || jRaw === 'fastest' ? jRaw : 'balanced';
  const theme = res.theme === 'light' ? 'light' : 'dark';
  const language = res.language === 'en' ? 'en' : 'zh';
  return {
    revision: asNumber(res.revision, 1),
    watchdog_enabled: typeof res.watchdog_enabled === 'boolean' ? res.watchdog_enabled : true,
    idle_minutes: asNumber(res.idle_minutes, 45),
    gpu_busy_pct: asNumber(res.gpu_busy_pct, 5),
    daily_cu_cap:
      res.daily_cu_cap === null || res.daily_cu_cap === undefined
        ? null
        : asNumber(res.daily_cu_cap, 100),
    session_cu_cap:
      res.session_cu_cap === null || res.session_cu_cap === undefined
        ? null
        : asNumber(res.session_cu_cap, 40),
    auto_fallback: typeof res.auto_fallback === 'boolean' ? res.auto_fallback : true,
    fallback_chain: Array.isArray(res.fallback_chain)
      ? res.fallback_chain.map((x) => String(x).toUpperCase())
      : ['L4', 'A100', 'T4'],
    auto_stop_on_drain:
      typeof res.auto_stop_on_drain === 'boolean' ? res.auto_stop_on_drain : true,
    juicer_mode,
    theme,
    language,
    proxy_configured: Boolean(res.proxy_configured),
    auth_mode: String(res.auth_mode ?? 'none'),
    mock_mode: typeof res.mock_mode === 'boolean' ? res.mock_mode : false,
  };
}

export async function triggerDownloadFromEndpoint(
  url: string,
  fallbackFilename: string
): Promise<void> {
  const response = await fetch(url, { credentials: 'same-origin' });
  if (!response.ok) {
    throw new ApiClientError(
      response.status,
      `http_${response.status}`,
      `Export failed (${response.status})`
    );
  }
  const blob = await response.blob();
  let filename = fallbackFilename;
  const disposition = response.headers.get('content-disposition');
  if (disposition) {
    const match = /filename\*?=(?:UTF-8'')?["']?([^"';]+)["']?/i.exec(disposition);
    if (match?.[1]) {
      filename = decodeURIComponent(match[1]);
    }
  }
  triggerBlobDownload(blob, filename);
}

export function triggerBlobDownload(blob: Blob, filename: string): void {
  const objUrl = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = objUrl;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => URL.revokeObjectURL(objUrl), 2000);
}
