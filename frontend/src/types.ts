export type ThemeMode = 'dark' | 'light';
export type Lang = 'zh' | 'en';
export type RoutePath = '/' | '/tools' | '/queue' | '/learn' | '/analytics';
export type AcceleratorId = 'T4' | 'L4' | 'A100' | 'G4' | 'H100';
export type JuicerMode = 'economy' | 'balanced' | 'fastest';
export type VramFitStatus = 'fits' | 'tight' | 'insufficient' | 'unknown';
export type DatasetFormat = 'alpaca' | 'sharegpt' | 'jsonl';
export type JobType = 'lora_finetune' | 'comfy_batch' | 'hf_download' | 'custom_python';

export interface AuthUser {
  id: string;
  roles: string[];
  mode: string;
  can_logout: boolean;
  login_url?: string | null;
}

export interface LogoutResponse {
  ok: boolean;
  redirect_url?: string | null;
  login_url?: string | null;
}

export interface AcceleratorSpec {
  id: AcceleratorId;
  name: string;
  vram_gb: number;
  rate_per_hour: number;
  tier: string;
  tier_zh: string;
}

export interface UsageSummary {
  balance: number | null;
  rate_per_hour: number;
  active_assignments: number;
  daily_used: number;
  daily_cap: number | null;
  session_cap: number | null;
  active_reserved?: number;
  available_to_commit?: number | null;
  min_launch_cu?: number;
  estimated_cu_saved: number;
  stale: boolean;
  updated_at: number | null;
  error: string | null;
}

export interface SessionRecord {
  id: string;
  provider_id?: string | null;
  owner?: string;
  name: string;
  accelerator: string;
  high_mem: boolean;
  status: string;
  allow_scheduler?: boolean;
  external_unmanaged?: boolean;
  created_at?: string | number | null;
  started_at?: string | number | null;
  stopped_at?: string | number | null;
  last_probe_at?: number | null;
  gpu_util: number | null;
  vram_used_mb: number | null;
  vram_total_mb: number | null;
  temp_c: number | null;
  power_w: number | null;
  cu_used: number;
  cu_cap: number | null;
  rate_per_hour: number;
  stop_reason?: string | null;
  error?: string | null;
  active_recipes: string[];
}

export interface JuicerOutcome {
  lora_runs: number;
  video_clips: number;
  image_gens: number;
  hours_by_gpu: Record<string, number>;
  recommended_gpu: string;
  mode: JuicerMode;
}

export interface TelemetrySample {
  ts: number;
  gpu_util: number | null;
  vram_used_gb: number | null;
  vram_total_gb: number | null;
  temp_c: number | null;
  power_w: number | null;
}

export interface TunnelStatus {
  alive: boolean;
  session: string | null;
  ports: Record<string, boolean>;
}

export interface WatchdogStatus {
  enabled: boolean;
  idle_minutes: number;
  gpu_busy_pct: number;
  idle_seconds: number;
  veto_reason: string | null;
}

export interface QueueSummary {
  pending: number;
  running: number;
  paused: boolean;
  auto_stop_on_drain: boolean;
}

export interface RecipeItem {
  id: string;
  name: string;
  stars: string;
  category: string;
  min_vram_gb: number;
  recommended_vram_gb: number;
  description_zh: string;
  description_en: string;
  proxy_path: string;
  port_key: string;
  requires_gpu: boolean;
  status: string;
  stage: string;
  progress_pct: number;
  stage_message: string;
  error?: string | null;
  vram_fit: VramFitStatus;
  vram_reason_zh: string;
  vram_reason_en: string;
  install_eta_s: number;
}

export interface RecipeLaunchResponse {
  ok: boolean;
  recipe_id: string;
  status: string;
  error?: string | null;
}

export interface EventLogItem {
  id: number;
  created_at: string | number;
  level: 'info' | 'warn' | 'error' | 'success';
  type: string;
  entity_id?: string | null;
  message: string;
  payload?: Record<string, unknown> | null;
}

export interface OverviewState {
  bootstrapped: boolean;
  instance_id: string | null;
  user: AuthUser;
  mock_mode: boolean | null;
  busy: boolean;
  busy_action: string;
  usage: UsageSummary;
  active_session: SessionRecord | null;
  sessions: SessionRecord[];
  accelerators: AcceleratorSpec[];
  juicer: JuicerOutcome | null;
  telemetry_history: TelemetrySample[];
  tunnel: TunnelStatus;
  watchdog: WatchdogStatus;
  queue: QueueSummary;
  recipes: RecipeItem[];
  logs: EventLogItem[];
}

export interface GpuStartPayload {
  accelerator: string;
  session_name: string;
  high_mem: boolean;
  auto_fallback?: boolean | null;
  fallback_chain?: string[] | null;
  min_vram_gb?: number | null;
  require_bf16?: boolean;
  allow_scheduler?: boolean;
  cu_cap?: number | null;
  expected_mock_mode?: boolean | null;
  expected_instance_id?: string | null;
  confirmed: boolean;
}

export interface GpuStartResponse {
  ok: boolean;
  session: SessionRecord;
  fallback_used: boolean;
  requested_accelerator: string;
  actual_accelerator: string;
}

export interface StopAllResponse {
  ok: boolean;
  stopped_count: number;
  cleanup_pending_count: number;
  error?: string | null;
}

export interface BatchJob {
  id: string;
  owner?: string;
  session_id?: string | null;
  dataset_id?: string | null;
  name: string;
  job_type: JobType;
  payload?: Record<string, unknown>;
  accelerator_pref: string;
  estimated_cu: number;
  cu_used: number;
  status: string;
  priority: number;
  retries: number;
  max_retries: number;
  progress_pct: number;
  created_at: string | number;
  started_at?: string | number | null;
  finished_at?: string | number | null;
  exit_code?: number | null;
  log_text: string;
  artifact_checksum?: string | null;
  error?: string | null;
}

export interface JobsListResponse {
  items: BatchJob[];
  paused: boolean;
  auto_stop_on_drain: boolean;
  estimated_total_cu: number;
}

export interface CreateJobPayload {
  name: string;
  job_type: JobType;
  accelerator_pref: string;
  dataset_id?: string | null;
  priority?: number;
  max_retries?: number;
  estimated_cu?: number;
  payload: Record<string, unknown>;
}

export interface DatasetValidationError {
  line: number;
  message: string;
}

export interface DatasetValidationResult {
  valid: boolean;
  total_rows: number;
  valid_rows: number;
  invalid_rows?: number;
  errors: DatasetValidationError[];
}

export interface DatasetItem {
  id: string;
  owner?: string;
  name: string;
  format: DatasetFormat;
  row_count: number;
  valid_rows: number;
  invalid_rows: number;
  size_bytes: number;
  sha256: string;
  content_text?: string;
  validation_errors?: DatasetValidationError[];
  created_at: string | number;
  updated_at: string | number;
  server_updated_at?: number | null;
}

export interface VramEstimateRequest {
  params_b: number;
  quant: 'fp16' | 'bf16' | 'int8' | 'nf4';
  lora_rank: number;
  seq_len: number;
  batch_size: number;
  mode: 'lora' | 'inference' | 'full';
}

export interface GpuCompatEntry {
  id: AcceleratorId;
  name: string;
  vram_gb: number;
  status: 'fits' | 'tight' | 'insufficient';
  headroom_gb: number;
}

export interface VramEstimateResponse {
  weights_gb: number;
  kv_cache_gb: number;
  gradients_gb: number;
  optimizer_gb: number;
  activations_gb: number;
  total_gb: number;
  gpu_compat: GpuCompatEntry[];
  recommended_gpu: string | null;
}

export interface LoraMathRequest {
  hidden_size: number;
  num_layers: number;
  rank: number;
  alpha: number;
  target_modules: number;
}

export interface LoraMathResponse {
  base_params: number;
  trainable_params: number;
  reduction_pct: number;
  adapter_mb: number;
  scaling_factor: number;
}

export interface AcceleratorSpend {
  accelerator: string;
  cu_spent: number;
  sessions_count: number;
}

export interface CuSnapshot {
  id?: number | string;
  session_id?: string | null;
  sampled_at: string | number;
  balance: number;
  rate_per_hour: number;
  delta?: number;
  source?: string;
}

export interface AnalyticsSummary {
  total_cu_spent: number;
  total_sessions: number;
  completed_jobs: number;
  estimated_cu_saved: number;
  avg_cu_per_job: number;
}

export interface AnalyticsResponse {
  summary: AnalyticsSummary;
  sessions: SessionRecord[];
  snapshots: CuSnapshot[];
  by_accelerator: AcceleratorSpend[];
}

export interface AppSettings {
  revision: number;
  watchdog_enabled: boolean;
  idle_minutes: number;
  gpu_busy_pct: number;
  daily_cu_cap: number | null;
  session_cu_cap: number | null;
  auto_fallback: boolean;
  fallback_chain: string[];
  auto_stop_on_drain: boolean;
  juicer_mode: JuicerMode;
  theme: ThemeMode;
  language: Lang;
  proxy_configured: boolean;
  auth_mode: string;
  mock_mode: boolean;
}

export interface ReadyHealth {
  ok: boolean;
  db: boolean;
  provider: string;
  mock: boolean;
  auth_mode: string;
  instance_id?: string | null;
}

export interface ToastMessage {
  id: string;
  key?: string;
  level: 'info' | 'success' | 'warn' | 'error';
  title: string;
  detail?: string;
  persistent?: boolean;
  actionLabel?: string;
  onAction?: () => void;
}
