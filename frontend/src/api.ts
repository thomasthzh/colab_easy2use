import type {
  AcceleratorId,
  AcceleratorSpec,
  AllocationPhase,
  ApiErrorDetail,
  AuthCapabilities,
  AuthMode,
  AuthUser,
  DatasetFormat,
  DatasetItem,
  DeploymentRole,
  EmergencyLockClearResponse,
  EventLogItem,
  ExperimentSpec,
  GpuStartPayload,
  GpuStartPayloadV2,
  GpuStartResponse,
  LaunchQuote,
  LogoutResponse,
  MemberQuotaSummary,
  OperationResponse,
  OperationStatus,
  OverviewState,
  RecipeCompileResponse,
  RecipeItem,
  SessionRecord,
  StopAllResponse,
  TelemetrySample,
  VramFitStatus,
} from './types';

export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly diagCode?: string | null;
  readonly billingImpact?: string | null;
  readonly remediation?: string | null;
  readonly retryable?: boolean;
  readonly ambiguousAllocation?: boolean;
  readonly requestId?: string;
  readonly details?: Record<string, unknown>;
  readonly current?: Record<string, unknown> | null;

  constructor(
    status: number,
    code: string,
    message: string,
    requestId?: string,
    details?: Record<string, unknown>,
    extra?: Partial<ApiErrorDetail>
  ) {
    super(message);
    this.name = 'ApiClientError';
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.details = details;
    this.diagCode = extra?.diag_code ?? null;
    this.billingImpact = extra?.billing_impact ?? null;
    this.remediation = extra?.remediation ?? null;
    this.retryable = extra?.retryable;
    this.ambiguousAllocation = extra?.ambiguous_allocation;
    this.current = extra?.current ?? null;
  }
}

const STATE_CACHE_KEY = 'colab_cached_overview_v4';
const LEGACY_CACHE_KEYS = [
  'colab_cached_overview_v1',
  'colab_cached_overview_v2',
  'colab_cached_overview_v3',
];

const FALLBACK_GPUS: AcceleratorSpec[] = [
  { id: 'T4', name: 'NVIDIA T4', vram_gb: 16, usable_vram_gib: 15, rate_per_hour: 1.1, tier: 'Entry', tier_zh: '入门', tflops_fp16: 65, supports_bf16: false, arch: 'sm_75' },
  { id: 'L4', name: 'NVIDIA L4', vram_gb: 24, usable_vram_gib: 22.5, rate_per_hour: 1.6, tier: 'Balanced', tier_zh: '均衡', tflops_fp16: 121, supports_bf16: true, arch: 'sm_89' },
  { id: 'A100', name: 'NVIDIA A100', vram_gb: 40, usable_vram_gib: 39, rate_per_hour: 7.5, tier: 'Pro', tier_zh: '专业', tflops_fp16: 312, supports_bf16: true, arch: 'sm_80' },
  { id: 'G4', name: 'RTX PRO 6000 (G4)', vram_gb: 96, usable_vram_gib: 94.5, rate_per_hour: 10.0, tier: 'Large VRAM', tier_zh: '大显存', tflops_fp16: null, supports_bf16: true, arch: 'sm_120' },
  { id: 'H100', name: 'NVIDIA H100', vram_gb: 80, usable_vram_gib: 79, rate_per_hour: 12.5, tier: 'Flagship', tier_zh: '旗舰', tflops_fp16: 989, supports_bf16: true, arch: 'sm_90' },
];

export function isSafeRelativePath(path: string | null | undefined): path is string {
  if (typeof path !== 'string' || path.length === 0) return false;
  if (!path.startsWith('/') || path.startsWith('//') || path.startsWith('/\\')) return false;
  if (/[\x00\r\n\\]/.test(path)) return false;
  if (path.split('?')[0]?.split('/').includes('..')) return false;
  return true;
}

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

function computeSimpleVramFit(
  minVram: number,
  recVram: number,
  requiresGpu: boolean,
  targetVram: number | null
): { fit: VramFitStatus; reason_zh: string; reason_en: string } {
  if (!requiresGpu || minVram <= 0) return { fit: 'fits', reason_zh: '0-CU 本地', reason_en: 'No GPU VRAM' };
  if (targetVram === null || targetVram <= 0) return { fit: 'unknown', reason_zh: '待选显卡', reason_en: 'Select GPU' };
  if (targetVram < minVram) return { fit: 'insufficient', reason_zh: `需 ≥${minVram}G (${targetVram}G)`, reason_en: `Need >=${minVram}G (${targetVram}G)` };
  if (targetVram < recVram) return { fit: 'tight', reason_zh: `最低 ${minVram}G/推 ${recVram}G`, reason_en: `Min ${minVram}G / Rec ${recVram}G` };
  return { fit: 'fits', reason_zh: `充裕 (${targetVram}G)`, reason_en: `Fits (${targetVram}G)` };
}

export function normalizeQuotaSummary(raw: unknown): MemberQuotaSummary | null {
  if (!raw || typeof raw !== 'object') return null;
  const q = raw as Record<string, unknown>;
  return {
    plan_name: String(q.plan_name ?? 'learner'),
    compute_enabled: Boolean(q.compute_enabled),
    daily_cap_cu: asNullableNumber(q.daily_cap_cu),
    daily_used_cu: asNumber(q.daily_used_cu, 0),
    period_cap_cu: asNullableNumber(q.period_cap_cu),
    period_used_cu: asNumber(q.period_used_cu, 0),
    session_cap_cu: asNullableNumber(q.session_cap_cu),
    reserved_cu: asNumber(q.reserved_cu, 0),
    available_to_commit_cu: asNumber(q.available_to_commit_cu, 0),
    allowed_accelerators: Array.isArray(q.allowed_accelerators)
      ? q.allowed_accelerators.map((x) => String(x).toUpperCase())
      : [],
    max_concurrent_sessions: asNumber(q.max_concurrent_sessions, 1),
    expires_at_ms: asNullableNumber(q.expires_at_ms),
    access_epoch: asNumber(q.access_epoch, 1),
    revision: asNumber(q.revision, 1),
  };
}

export function normalizeAuthUser(raw: unknown): AuthUser {
  const u = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const modeRaw = String(u.mode ?? 'none');
  const mode: AuthMode | string =
    modeRaw === 'token' || modeRaw === 'forward_auth' || modeRaw === 'plugin' || modeRaw === 'none'
      ? modeRaw
      : modeRaw;
  const roles = Array.isArray(u.roles) ? u.roles.map(String) : ['user'];
  const isAdmin = roles.includes('admin') || roles.includes('owner');
  const rawCaps = (u.capabilities && typeof u.capabilities === 'object'
    ? u.capabilities
    : {}) as Record<string, unknown>;
  const quota = normalizeQuotaSummary(u.quota);

  const capabilities: AuthCapabilities = {
    use_compute: rawCaps.use_compute === true,
    stop_all_gpu: rawCaps.stop_all_gpu === true,
    manage_settings: rawCaps.manage_settings === true,
    manage_members: rawCaps.manage_members === true,
    view_global_usage: rawCaps.view_global_usage === true,
  };

  const rawAdminUrl = typeof u.admin_url === 'string' ? u.admin_url : null;
  const rawAccountUrl = typeof u.account_url === 'string' ? u.account_url : null;

  return {
    id: String(u.id ?? 'local'),
    display_name: typeof u.display_name === 'string' ? u.display_name : undefined,
    roles,
    mode,
    can_logout: Boolean(u.can_logout ?? (mode === 'token' || mode === 'plugin')),
    login_url: typeof u.login_url === 'string' ? u.login_url : null,
    admin_url: isAdmin && isSafeRelativePath(rawAdminUrl) ? rawAdminUrl : null,
    account_url: isSafeRelativePath(rawAccountUrl) ? rawAccountUrl : null,
    pending_admin_count:
      isAdmin && typeof u.pending_admin_count === 'number' ? u.pending_admin_count : undefined,
    capabilities,
    quota,
  };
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
  const phaseRaw = String(r.allocation_phase ?? 'IDENTIFIED').toUpperCase();
  const allocation_phase: AllocationPhase =
    phaseRaw === 'RESERVED' ||
    phaseRaw === 'DISPATCHED' ||
    phaseRaw === 'IDENTIFIED' ||
    phaseRaw === 'VERIFIED_ABSENT'
      ? phaseRaw
      : 'IDENTIFIED';

  const stopBufferUc = asNullableNumber(r.stop_buffer_uc);
  return {
    id: String(r.id ?? r.session_id ?? 'main'),
    provider_id: r.provider_id ? String(r.provider_id) : null,
    owner: r.owner ? String(r.owner) : 'local',
    billing_owner: r.billing_owner ? String(r.billing_owner) : null,
    name: String(r.name ?? r.session_name ?? 'main'),
    accelerator: String(r.accelerator ?? 'L4').toUpperCase(),
    high_mem: Boolean(r.high_mem),
    status: String(r.status ?? 'STOPPED').toUpperCase(),
    allocation_phase,
    allow_scheduler: Boolean(r.allow_scheduler),
    external_unmanaged: Boolean(r.external_unmanaged),
    created_at: (r.created_at as string | number | null | undefined) ?? null,
    started_at: (r.started_at as string | number | null | undefined) ?? null,
    stopped_at: (r.stopped_at as string | number | null | undefined) ?? null,
    stop_decided_at_ms: asNullableNumber(r.stop_decided_at_ms),
    stop_requested_at_ms: asNullableNumber(r.stop_requested_at_ms),
    release_verified_at_ms: asNullableNumber(r.release_verified_at_ms),
    last_probe_at: asNullableNumber(r.last_probe_at),
    gpu_util: asNullableNumber(r.gpu_util),
    vram_used_mb: asNullableNumber(r.vram_used_mb),
    vram_total_mb: asNullableNumber(r.vram_total_mb),
    temp_c: asNullableNumber(r.temp_c),
    power_w: asNullableNumber(r.power_w),
    cu_used: asNumber(r.cu_used, 0),
    cu_cap: r.cu_cap === null || r.cu_cap === undefined ? null : asNumber(r.cu_cap, 20),
    stop_buffer_uc: stopBufferUc ?? undefined,
    stop_buffer_cu:
      asNullableNumber(r.stop_buffer_cu) ??
      (stopBufferUc !== null ? stopBufferUc / 1_000_000 : undefined),
    uncertain_exposure_cu: asNullableNumber(r.uncertain_exposure_cu) ?? undefined,
    access_epoch: asNullableNumber(r.access_epoch) ?? undefined,
    quota_revision: asNullableNumber(r.quota_revision),
    rate_per_hour: asNumber(r.rate_per_hour, 0),
    stop_reason: r.stop_reason ? String(r.stop_reason) : null,
    error: r.error ? String(r.error) : null,
    active_recipes: activeRecipes,
  };
}

export function isVerifiedStoppedOperation(op: Pick<OperationResponse, 'status' | 'all_confirmed_stopped' | 'billing_may_continue' | 'cleanup_pending_count'> | null | undefined): boolean {
  if (!op) return false;
  return (
    op.status === 'VERIFIED_STOPPED' &&
    op.all_confirmed_stopped === true &&
    op.billing_may_continue === false &&
    op.cleanup_pending_count === 0
  );
}

export function normalizeOperation(raw: unknown): OperationResponse {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const stRaw = String(r.status ?? 'PENDING').toUpperCase();
  const status: OperationStatus =
    stRaw === 'VERIFIED_STARTED' ||
    stRaw === 'VERIFIED_STOPPED' ||
    stRaw === 'CLEANUP_PENDING' ||
    stRaw === 'FAILED'
      ? stRaw
      : 'PENDING';
  // NEVER coerce missing/null cleanup_pending_count -> 0 (CONTRACT-00 §3.2)
  const cleanupPendingCount =
    r.cleanup_pending_count === null || r.cleanup_pending_count === undefined
      ? null
      : asNullableNumber(r.cleanup_pending_count);
  return {
    operation_id: String(r.operation_id ?? r.id ?? ''),
    op_type: (r.op_type as OperationResponse['op_type']) ?? 'stop',
    session_id: r.session_id ? String(r.session_id) : r.target_session_id ? String(r.target_session_id) : null,
    target_session_id: r.target_session_id ? String(r.target_session_id) : r.session_id ? String(r.session_id) : null,
    status,
    access_revoked: Boolean(r.access_revoked),
    all_confirmed_stopped: r.all_confirmed_stopped === true,
    billing_may_continue:
      typeof r.billing_may_continue === 'boolean'
        ? r.billing_may_continue
        : status !== 'VERIFIED_STOPPED',
    cleanup_pending_count: cleanupPendingCount,
    result: r.result && typeof r.result === 'object' ? (r.result as Record<string, unknown>) : {},
    error_code: r.error_code ? String(r.error_code) : null,
    created_at_ms: asNullableNumber(r.created_at_ms) ?? undefined,
    updated_at_ms: asNullableNumber(r.updated_at_ms) ?? undefined,
  };
}

export function normalizeRecipe(raw: unknown, targetGpuVramGb: number | null = 24): RecipeItem {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const id = String(r.id ?? 'tool');
  const minVram = asNumber(r.min_vram_gb, 0);
  const recVram = asNumber(r.recommended_vram_gb, minVram);
  const requiresGpu = typeof r.requires_gpu === 'boolean' ? r.requires_gpu : minVram > 0;
  const computed = computeSimpleVramFit(minVram, recVram, requiresGpu, targetGpuVramGb);

  const rawFit = String(r.vram_fit ?? '').toLowerCase();
  const validFit: VramFitStatus =
    rawFit === 'fits' || rawFit === 'tight' || rawFit === 'insufficient' || rawFit === 'unknown'
      ? rawFit
      : computed.fit;

  const status = String(r.status ?? 'idle').toLowerCase();
  const stage = String(r.stage ?? status);
  const progressPct = Math.min(
    100,
    Math.max(0, asNumber(r.progress_pct, status === 'running' || status === 'ready' ? 100 : 0))
  );

  return {
    id,
    name: String(r.name ?? id),
    stars: String(r.stars ?? ''),
    category: String(r.category ?? 'ops'),
    min_vram_gb: minVram,
    recommended_vram_gb: recVram,
    description_zh: String(r.description_zh ?? ''),
    description_en: String(r.description_en ?? ''),
    proxy_path: String(r.proxy_path ?? `/${id}/`),
    port_key: String(r.port_key ?? id),
    requires_gpu: requiresGpu,
    status,
    stage,
    progress_pct: progressPct,
    stage_message: String(r.stage_message ?? r.message ?? ''),
    error: r.error ? String(r.error) : null,
    vram_fit: validFit,
    vram_reason_zh: String(r.vram_reason_zh || computed.reason_zh),
    vram_reason_en: String(r.vram_reason_en || computed.reason_en),
    install_eta_s: asNumber(r.install_eta_s, 30),
    simulated: typeof r.simulated === 'boolean' ? r.simulated : undefined,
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
    event_watermark: 0,
    deployment_role: 'active',
    accept_paid_starts: true,
    user: {
      id: 'local',
      roles: [],
      mode: 'none',
      can_logout: false,
      login_url: null,
      capabilities: {
        use_compute: false,
        stop_all_gpu: false,
        manage_settings: false,
        manage_members: false,
        view_global_usage: false,
      },
      quota: null,
    },
    quota: null,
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
      estimated_hours_left: null,
      global_usage_redacted: false,
      stale: true,
      updated_at: null,
      error: null,
    },
    active_session: null,
    sessions: [],
    accelerators: FALLBACK_GPUS,
    juicer: null,
    telemetry_history: [],
    tunnel: {
      alive: false,
      session: null,
      ports: { marimo: false, llama: false, comfy: false, webui: false, files: false, tb: false },
    },
    watchdog: {
      enabled: true,
      idle_minutes: 15,
      gpu_busy_pct: 5,
      idle_seconds: 0,
      veto_reason: null,
      max_runtime_minutes: 240,
    },
    queue: {
      pending: 0,
      running: 0,
      paused: false,
      auto_stop_on_drain: true,
    },
    recipes: [],
    logs: [],
  };
}

export function normalizeOverviewState(raw: unknown, authoritative = true): OverviewState {
  const base = buildUnresolvedOverviewState();
  if (!raw || typeof raw !== 'object') return base;
  const r = raw as Record<string, unknown>;

  const user = normalizeAuthUser(r.user);
  const quota = normalizeQuotaSummary(r.quota ?? user.quota);
  if (quota && !user.quota) {
    user.quota = quota;
  }

  const u = (r.usage && typeof r.usage === 'object' ? r.usage : null) as Record<
    string,
    unknown
  > | null;
  const viewGlobal = Boolean(user.capabilities?.view_global_usage);
  const redacted = u === null || (!viewGlobal && u.balance === null);

  const usage = {
    balance: viewGlobal && u ? asNullableNumber(u.balance) : null,
    rate_per_hour: u ? asNumber(u.rate_per_hour, 0) : 0,
    active_assignments: u ? asNumber(u.active_assignments, 0) : 0,
    daily_used: u ? asNumber(u.daily_used, quota?.daily_used_cu ?? 0) : (quota?.daily_used_cu ?? 0),
    daily_cap:
      u && u.daily_cap !== undefined
        ? asNullableNumber(u.daily_cap)
        : (quota?.daily_cap_cu ?? null),
    session_cap:
      u && u.session_cap !== undefined
        ? asNullableNumber(u.session_cap)
        : (quota?.session_cap_cu ?? null),
    active_reserved:
      u && u.active_reserved !== undefined
        ? asNumber(u.active_reserved, 0)
        : (quota?.reserved_cu ?? 0),
    available_to_commit:
      u && u.available_to_commit !== undefined
        ? asNullableNumber(u.available_to_commit)
        : (quota?.available_to_commit_cu ?? null),
    min_launch_cu: u && u.min_launch_cu !== undefined ? asNumber(u.min_launch_cu, 0) : undefined,
    estimated_cu_saved: u ? asNumber(u.estimated_cu_saved, 0) : 0,
    estimated_hours_left: viewGlobal && u ? asNullableNumber(u.estimated_hours_left) : null,
    global_usage_redacted: redacted,
    stale: authoritative ? Boolean(u?.stale ?? false) : true,
    updated_at: u ? asNullableNumber(u.updated_at) : null,
    error: u?.error ? String(u.error) : null,
  };

  const activeSession = r.active_session ? normalizeSession(r.active_session) : null;
  const sessions = Array.isArray(r.sessions) ? r.sessions.map(normalizeSession) : [];

  const accelerators: AcceleratorSpec[] =
    Array.isArray(r.accelerators) && r.accelerators.length > 0
      ? r.accelerators.map((acc) => {
          const a = (acc && typeof acc === 'object' ? acc : {}) as Record<string, unknown>;
          const id = String(a.id ?? 'L4').toUpperCase() as AcceleratorId;
          const canonical = FALLBACK_GPUS.find((g) => g.id === id);
          return {
            id,
            name: String(a.name ?? canonical?.name ?? id),
            vram_gb: asNumber(a.vram_gb, canonical?.vram_gb ?? 24),
            usable_vram_gib:
              asNullableNumber(a.usable_vram_gib ?? a.usable_vram_gb) ??
              canonical?.usable_vram_gib,
            rate_per_hour: asNumber(a.rate_per_hour, canonical?.rate_per_hour ?? 1.6),
            tier: String(a.tier ?? canonical?.tier ?? 'Balanced'),
            tier_zh: String(a.tier_zh ?? canonical?.tier_zh ?? '均衡'),
            tflops_fp16:
              'tflops_fp16' in a
                ? asNullableNumber(a.tflops_fp16)
                : (canonical?.tflops_fp16 ?? null),
            supports_bf16:
              typeof a.supports_bf16 === 'boolean'
                ? a.supports_bf16
                : (canonical?.supports_bf16 ?? id !== 'T4'),
            arch: typeof a.arch === 'string' ? a.arch : canonical?.arch,
          };
        })
      : FALLBACK_GPUS;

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
          rate_per_hour: asNullableNumber(item.rate_per_hour),
        };
      })
    : [];

  const normTunnel = (raw: unknown) => {
    const t = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
    const p = (t.ports && typeof t.ports === 'object' ? t.ports : {}) as Record<string, unknown>;
    return {
      alive: Boolean(t.alive),
      session: t.session ? String(t.session) : null,
      session_id: t.session_id ? String(t.session_id) : null,
      generation: asNullableNumber(t.generation) ?? undefined,
      degraded: Boolean(t.degraded),
      ports: {
        marimo: Boolean(p.marimo),
        llama: Boolean(p.llama),
        comfy: Boolean(p.comfy),
        webui: Boolean(p.webui),
        files: Boolean(p.files),
        tb: Boolean(p.tb),
      },
    };
  };
  const tunnel = normTunnel(r.tunnel);

  const wRaw = (r.watchdog && typeof r.watchdog === 'object' ? r.watchdog : {}) as Record<
    string,
    unknown
  >;
  const watchdog = {
    enabled: typeof wRaw.enabled === 'boolean' ? wRaw.enabled : true,
    idle_minutes: asNumber(wRaw.idle_minutes, 15),
    gpu_busy_pct: asNumber(wRaw.gpu_busy_pct, 5),
    idle_seconds: asNumber(wRaw.idle_seconds, 0),
    veto_reason: wRaw.veto_reason ? String(wRaw.veto_reason) : null,
    max_runtime_minutes: asNullableNumber(wRaw.max_runtime_minutes),
  };

  const qRaw = (r.queue && typeof r.queue === 'object' ? r.queue : {}) as Record<string, unknown>;
  const queue = {
    pending: asNumber(qRaw.pending, 0),
    running: asNumber(qRaw.running, 0),
    paused: Boolean(qRaw.paused),
    auto_stop_on_drain:
      typeof qRaw.auto_stop_on_drain === 'boolean' ? qRaw.auto_stop_on_drain : true,
    revision: asNullableNumber(qRaw.revision) ?? undefined,
  };

  const activeGpuVram = activeSession
    ? (accelerators.find((g) => g.id === activeSession.accelerator)?.vram_gb ?? 24)
    : 24;

  const recipes = Array.isArray(r.recipes)
    ? r.recipes.map((item) => normalizeRecipe(item, activeGpuVram))
    : [];

  const logs = Array.isArray(r.logs)
    ? r.logs.map((item, idx) => normalizeEventLog(item, idx + 1))
    : [];

  const maxLogId = logs.reduce((acc, item) => Math.max(acc, item.id), 0);
  const event_watermark = asNumber(r.event_watermark, maxLogId);
  const event_epoch =
    typeof r.event_epoch === 'string' && r.event_epoch.trim().length > 0
      ? r.event_epoch.trim()
      : null;
  const deployment_role: DeploymentRole =
    String(r.deployment_role ?? 'active') === 'preview' ? 'preview' : 'active';
  const canStopAll = user.capabilities?.stop_all_gpu === true;

  const active_sessions = Array.isArray(r.active_sessions)
    ? r.active_sessions.map((item) => normalizeSession(item)).filter((s): s is SessionRecord => s !== null)
    : undefined;
  const tunnels_by_session =
    r.tunnels_by_session && typeof r.tunnels_by_session === 'object' && !Array.isArray(r.tunnels_by_session)
      ? Object.fromEntries(
          Object.entries(r.tunnels_by_session as Record<string, unknown>).map(([k, v]) => [k, normTunnel(v)])
        )
      : undefined;
  const slot_status =
    r.slot_status && typeof r.slot_status === 'object' && !Array.isArray(r.slot_status)
      ? (r.slot_status as OverviewState['slot_status'])
      : typeof r.slot_status === 'string'
        ? r.slot_status
        : null;

  return {
    bootstrapped: authoritative,
    ...(typeof r.version === 'string' ? { version: r.version } : {}),
    instance_id: authoritative && r.instance_id ? String(r.instance_id) : null,
    event_watermark,
    event_epoch,
    stop_buffer_seconds: asNullableNumber(r.stop_buffer_seconds) ?? undefined,
    slot_status,
    ...(active_sessions !== undefined ? { active_sessions } : {}),
    ...(tunnels_by_session !== undefined ? { tunnels_by_session } : {}),
    ...(canStopAll && typeof r.emergency_stop_locked === 'boolean'
      ? { emergency_stop_locked: r.emergency_stop_locked }
      : {}),
    ...(canStopAll && typeof r.drain_verified === 'boolean'
      ? { drain_verified: r.drain_verified }
      : {}),
    ...(canStopAll && asNullableNumber(r.lock_revision) !== null
      ? { lock_revision: asNullableNumber(r.lock_revision)! }
      : {}),
    deployment_role,
    accept_paid_starts: typeof r.accept_paid_starts === 'boolean' ? r.accept_paid_starts : true,
    user,
    quota,
    mock_mode: authoritative && typeof r.mock_mode === 'boolean' ? r.mock_mode : null,
    busy: Boolean(r.busy),
    busy_action: String(r.busy_action ?? ''),
    usage,
    active_session: activeSession,
    sessions,
    accelerators,
    juicer: null,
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
    for (const k of LEGACY_CACHE_KEYS) localStorage.removeItem(k);
  } catch { /* ignore */ }
}

export function loadCachedOverviewState(): OverviewState {
  try {
    for (const k of LEGACY_CACHE_KEYS) localStorage.removeItem(k);
    const raw = localStorage.getItem(STATE_CACHE_KEY);
    if (!raw) return buildUnresolvedOverviewState();
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    const u = (parsed?.user && typeof parsed.user === 'object' ? parsed.user : {}) as Record<string, unknown>;
    if (String(u.mode ?? 'none') !== 'none') {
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
    localStorage.setItem(STATE_CACHE_KEY, JSON.stringify({
      user: { id: 'local', roles: state.user.roles, mode: 'none' },
      usage: state.usage,
      watchdog: state.watchdog,
      queue: state.queue,
    }));
  } catch { /* ignore */ }
}

function resolveDefaultTimeoutMs(path: string, method?: string): number {
  if (path.startsWith('/health/') || path.startsWith('/api/v1/auth/')) {
    return 8_000;
  }
  const upperMethod = (method ?? 'GET').toUpperCase();
  if (
    upperMethod === 'POST' &&
    (path.startsWith('/api/v1/gpu/') ||
      path.includes('/launch') ||
      path.includes('/compile') ||
      path.includes('/terminate') ||
      path === '/api/v1/exec')
  ) {
    return 45_000;
  }
  return 15_000;
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit & { idempotencyKey?: string; timeoutMs?: number } = {}
): Promise<T> {
  const { idempotencyKey, timeoutMs, signal: callerSignal, ...fetchOpts } = options;
  const headers = new Headers(fetchOpts.headers ?? {});
  if (!headers.has('Accept')) {
    headers.set('Accept', 'application/json');
  }
  if (fetchOpts.body && typeof fetchOpts.body === 'string' && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  if (idempotencyKey) {
    headers.set('Idempotency-Key', idempotencyKey);
  }

  const effectiveTimeoutMs = timeoutMs ?? resolveDefaultTimeoutMs(path, fetchOpts.method);
  const controller = new AbortController();
  let timedOut = false;
  const onCallerAbort = () => controller.abort();
  if (callerSignal) {
    if (callerSignal.aborted) {
      controller.abort();
    } else {
      callerSignal.addEventListener('abort', onCallerAbort, { once: true });
    }
  }
  const timerId =
    effectiveTimeoutMs > 0
      ? globalThis.setTimeout(() => {
          timedOut = true;
          controller.abort();
        }, effectiveTimeoutMs)
      : null;

  let response: Response;
  try {
    response = await fetch(path, {
      ...fetchOpts,
      headers,
      signal: controller.signal,
      credentials: 'same-origin',
    });
  } catch (err) {
    if (timedOut) {
      throw new ApiClientError(408, 'timeout_error', `Request timed out after ${effectiveTimeoutMs}ms`);
    }
    throw err;
  } finally {
    if (timerId !== null) globalThis.clearTimeout(timerId);
    if (callerSignal) callerSignal.removeEventListener('abort', onCallerAbort);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  const contentType = response.headers.get('content-type') ?? '';
  const isJson = contentType.toLowerCase().includes('application/json');
  const body = isJson
    ? await response.json().catch(() => null)
    : await response.text().catch(() => '');

  if (!response.ok) {
    if (body && typeof body === 'object' && 'error' in body) {
      const env = body as {
        error?: Partial<ApiErrorDetail>;
        request_id?: string;
        diag_code?: string;
        billing_impact?: string;
        remediation?: string;
        detail?: string;
      };
      const errObj = env.error ?? {};
      throw new ApiClientError(
        response.status,
        errObj.code ?? `http_${response.status}`,
        errObj.message ?? env.detail ?? `HTTP ${response.status}`,
        env.request_id,
        errObj.details,
        {
          diag_code: errObj.diag_code ?? env.diag_code ?? null,
          billing_impact: errObj.billing_impact ?? env.billing_impact ?? null,
          remediation: errObj.remediation ?? env.remediation ?? null,
          retryable: errObj.retryable,
          ambiguous_allocation: errObj.ambiguous_allocation,
          current: errObj.current ?? null,
        }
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

  if (
    !isJson &&
    (contentType.toLowerCase().includes('text/html') ||
      (typeof body === 'string' && /^\s*(?:<!doctype\s+html|<html\b)/i.test(body)))
  ) {
    throw new ApiClientError(
      502,
      'unexpected_html_response',
      'Unexpected HTML response from API endpoint (check auth session or reverse proxy).'
    );
  }

  return body as T;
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
    revision: asNumber(r.revision, 1),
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
  async getAuthMe(signal?: AbortSignal): Promise<AuthUser> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/auth/me', {
      signal,
      cache: 'no-store',
    });
    return normalizeAuthUser(res);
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
      cache: 'no-store',
    });
    // Strict: NEVER default missing session_revoked -> true (CONTRACT-00 §3.5)
    return {
      ok: res?.ok === true,
      session_revoked: typeof res?.session_revoked === 'boolean' ? res.session_revoked : false,
      revoked_jti: typeof res?.revoked_jti === 'string' ? res.revoked_jti : null,
      redirect_url: typeof res?.redirect_url === 'string' ? res.redirect_url : null,
      login_url: typeof res?.login_url === 'string' ? res.login_url : null,
      federated_supported: Boolean(res?.federated_supported),
    };
  },

  async getState(refresh = false, signal?: AbortSignal): Promise<OverviewState> {
    const raw = await apiRequest<unknown>(`/api/v1/state${refresh ? '?refresh=1' : ''}`, {
      signal,
    });
    return normalizeOverviewState(raw, true);
  },

  async getLaunchQuote(payload: {
    accelerator: string;
    duration_minutes?: number;
    cu_cap?: number | null;
    auto_fallback?: boolean;
    fallback_chain?: string[] | null;
    allow_higher_cost_fallback?: boolean;
    max_rate_per_hour?: number | null;
    min_vram_gb?: number | null;
    require_bf16?: boolean;
  }): Promise<LaunchQuote> {
    return apiRequest<LaunchQuote>('/api/v1/gpu/quote', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  async startGpu(
    payload: GpuStartPayload | GpuStartPayloadV2,
    idempotencyKey: string
  ): Promise<GpuStartResponse> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/gpu/start', {
      method: 'POST',
      idempotencyKey,
      body: JSON.stringify(payload),
    });
    const session = res.session
      ? normalizeSession(res.session)
      : normalizeSession({
          id: res.session_id ?? res.target_session_id ?? 'main',
          name: payload.session_name,
          accelerator: payload.accelerator,
          status: 'STARTING',
        });
    return {
      ok: Boolean(res.ok ?? true),
      operation_id: typeof res.operation_id === 'string' ? res.operation_id : null,
      status: typeof res.status === 'string' ? (res.status as OperationStatus) : undefined,
      session,
      fallback_used: Boolean(res.fallback_used),
      requested_accelerator: String(res.requested_accelerator ?? payload.accelerator),
      actual_accelerator: String(res.actual_accelerator ?? session.accelerator),
    };
  },

  async stopGpu(
    sessionId: string,
    opts?: { expectedGeneration?: number | null; idempotencyKey?: string }
  ): Promise<{ ok: boolean; session?: SessionRecord; operation?: OperationResponse }> {
    const body: Record<string, unknown> = { session_id: sessionId };
    if (opts?.expectedGeneration !== undefined && opts.expectedGeneration !== null) {
      body.expected_generation = opts.expectedGeneration;
    }
    const res = await apiRequest<Record<string, unknown>>('/api/v1/gpu/stop', {
      method: 'POST',
      idempotencyKey: opts?.idempotencyKey ?? generateIdempotencyKey('stop'),
      body: JSON.stringify(body),
    });
    return {
      ok: Boolean(res.ok ?? true),
      session: res.session ? normalizeSession(res.session) : undefined,
      operation: res.operation_id || res.status ? normalizeOperation(res) : undefined,
    };
  },

  async stopAllGpus(idempotencyKey?: string): Promise<StopAllResponse> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/gpu/stop-all', {
      method: 'POST',
      idempotencyKey: idempotencyKey ?? generateIdempotencyKey('stop-all'),
      body: JSON.stringify({ confirmed: true }),
    });
    const cleanupPendingCount =
      res.cleanup_pending_count === null || res.cleanup_pending_count === undefined
        ? null
        : asNullableNumber(res.cleanup_pending_count);
    return {
      ok: typeof res.ok === 'boolean' ? res.ok : cleanupPendingCount === 0,
      operation_id: typeof res.operation_id === 'string' ? res.operation_id : null,
      status: typeof res.status === 'string' ? (res.status as OperationStatus) : undefined,
      stopped_count: asNumber(res.stopped_count, 0),
      cleanup_pending_count: cleanupPendingCount,
      all_confirmed_stopped:
        typeof res.all_confirmed_stopped === 'boolean' ? res.all_confirmed_stopped : undefined,
      billing_may_continue:
        typeof res.billing_may_continue === 'boolean' ? res.billing_may_continue : undefined,
      emergency_stop_locked:
        typeof res.emergency_stop_locked === 'boolean' ? res.emergency_stop_locked : undefined,
      drain_verified:
        typeof res.drain_verified === 'boolean' ? res.drain_verified : undefined,
      lock_revision: asNullableNumber(res.lock_revision) ?? undefined,
      error: res.error ? String(res.error) : null,
    };
  },

  async clearEmergencyLock(expectedLockRevision: number): Promise<EmergencyLockClearResponse> {
    const res = await apiRequest<Record<string, unknown>>('/api/v1/gpu/emergency-lock/clear', {
      method: 'POST',
      body: JSON.stringify({ expected_lock_revision: Math.trunc(expectedLockRevision) }),
    });
    return {
      emergency_stop_locked: Boolean(res.emergency_stop_locked),
      drain_verified: Boolean(res.drain_verified),
      lock_revision: asNumber(res.lock_revision, expectedLockRevision + 1),
    };
  },

  async getOperation(operationId: string, signal?: AbortSignal): Promise<OperationResponse> {
    const res = await apiRequest<Record<string, unknown>>(
      `/api/v1/operations/${encodeURIComponent(operationId)}`,
      { signal }
    );
    return normalizeOperation(res);
  },

  async compileRecipe(
    spec: ExperimentSpec,
    opts?: {
      target?: 'llama_factory' | 'comfyui' | 'marimo' | 'queue_job' | 'all';
      accelerator?: string;
      duration_minutes?: number;
    }
  ): Promise<RecipeCompileResponse> {
    return apiRequest<RecipeCompileResponse>('/api/v1/recipes/compile', {
      method: 'POST',
      body: JSON.stringify({
        spec,
        target: opts?.target ?? 'all',
        ...(opts?.accelerator ? { accelerator: opts.accelerator } : {}),
        ...(opts?.duration_minutes ? { duration_minutes: opts.duration_minutes } : {}),
      }),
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
      expected_revision?: number;
      expected_updated_at?: number | null;
      expected_sha256?: string | null;
    }
  ): Promise<DatasetItem> {
    const bodyObj: Record<string, unknown> = {
      name: payload.name,
      format: payload.format,
      content_text: payload.content_text,
    };
    const headers: Record<string, string> = {};
    if (typeof payload.expected_revision === 'number') {
      const rev = Math.trunc(payload.expected_revision);
      bodyObj.expected_revision = rev;
      headers['If-Match'] = String(rev);
    }
    if (
      typeof payload.expected_updated_at === 'number' &&
      Number.isFinite(payload.expected_updated_at) &&
      payload.expected_updated_at >= 0
    ) {
      bodyObj.expected_updated_at = Math.trunc(payload.expected_updated_at);
    }
    if (typeof payload.expected_sha256 === 'string' && payload.expected_sha256.trim()) {
      bodyObj.expected_sha256 = payload.expected_sha256.trim();
    }
    const res = await apiRequest<Record<string, unknown>>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}`,
      { method: 'PUT', headers, body: JSON.stringify(bodyObj) }
    );
    return normalizeDatasetItem(res.item ?? res);
  },

  async deleteDataset(datasetId: string, expectedRevision?: number): Promise<void> {
    const headers: Record<string, string> = {};
    let qs = '';
    if (typeof expectedRevision === 'number') {
      const rev = Math.trunc(expectedRevision);
      headers['If-Match'] = String(rev);
      qs = `?expected_revision=${rev}`;
    }
    await apiRequest(`/api/v1/datasets/${encodeURIComponent(datasetId)}${qs}`, {
      method: 'DELETE',
      headers,
    });
  },
};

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
