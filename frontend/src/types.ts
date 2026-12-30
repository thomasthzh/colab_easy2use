export type ThemeMode = 'dark' | 'light';
export type Lang = 'zh' | 'en';
export type RoutePath = '/' | '/tools' | '/queue' | '/learn' | '/analytics' | '/admin';
export type AcceleratorId = 'T4' | 'L4' | 'A100' | 'G4' | 'H100';
export type JuicerMode = 'economy' | 'balanced' | 'fastest';
export type VramFitStatus = 'fits' | 'tight' | 'insufficient' | 'unknown';
export type VramFitStatusV2 =
  | 'unsupported'
  | 'insufficient'
  | 'uncertain'
  | 'tight'
  | 'fits'
  | 'measured';
export type EvidenceLevel = 'exact' | 'heuristic' | 'simulation';
export type QuantMethod = 'fp32' | 'fp16' | 'bf16' | 'fp8' | 'int8' | 'nf4' | 'q4_k_m';
export type DatasetFormat = 'alpaca' | 'sharegpt' | 'jsonl';
export type JobType = 'lora_finetune' | 'comfy_batch' | 'hf_download' | 'custom_python';
export type AuthMode = 'none' | 'token' | 'forward_auth' | 'plugin';
export type DeploymentRole = 'active' | 'preview';

export type AllocationPhase = 'RESERVED' | 'DISPATCHED' | 'IDENTIFIED' | 'VERIFIED_ABSENT';
export type OperationType = 'start' | 'stop' | 'stop_all' | 'revoke_owner';
export type OperationStatus =
  | 'PENDING'
  | 'VERIFIED_STARTED'
  | 'VERIFIED_STOPPED'
  | 'CLEANUP_PENDING'
  | 'FAILED';

export type FallbackMode = 'strict_non_increasing' | 'explicit_higher_cap';

export type JobStatusV2 =
  | 'QUEUED'
  | 'WAITING_GPU'
  | 'RUNNING'
  | 'CANCELLING'
  | 'BLOCKED_QUOTA'
  | 'RECOVERING'
  | 'VERIFYING_ARTIFACT'
  | 'RETRYABLE'
  | 'RECOVERY_PENDING'
  | 'SUCCEEDED'
  | 'FAILED'
  | 'CANCELLED'
  | 'PAUSED';

/**
 * 10 canonical CLI / Provider diagnostic codes (Blueprint Section 6.4 P2-02).
 * Every error maps to human-readable { diag_code, billing_impact, remediation }.
 */
export type DiagCode =
  | 'auth_error'
  | 'capacity_exhausted'
  | 'provider_unavailable'
  | 'allocation_outcome_unknown'
  | 'quota_exceeded'
  | 'config_error'
  | 'not_found'
  | 'malformed_usage'
  | 'malformed_inventory'
  | 'timeout_error';

export interface ApiErrorDetail {
  code: string;
  diag_code?: DiagCode | string | null;
  message: string;
  billing_impact?: string | null;
  remediation?: string | null;
  retryable?: boolean;
  ambiguous_allocation?: boolean;
  details?: Record<string, unknown>;
  current?: Record<string, unknown> | null;
}

export interface ApiErrorEnvelope {
  error: ApiErrorDetail;
  request_id?: string | null;
}

/* =========================================================================
 * Identity, Capabilities & Windowed Quota Projection (Blueprint Section 2.2)
 * ========================================================================= */

export interface AuthCapabilities {
  use_compute: boolean;
  stop_all_gpu: boolean;
  manage_settings: boolean;
  manage_members: boolean;
  view_global_usage: boolean;
}

export interface MemberQuotaSummary {
  plan_name: string;
  compute_enabled: boolean;
  daily_cap_cu: number | null;
  daily_used_cu: number;
  period_cap_cu: number | null;
  period_used_cu: number;
  session_cap_cu: number | null;
  /** Includes persisted 90s stop_buffer_uc risk reserve. */
  reserved_cu: number;
  /** H(u) across all active quota windows (strictly non-negative). */
  available_to_commit_cu: number;
  allowed_accelerators: string[];
  max_concurrent_sessions: number;
  expires_at_ms: number | null;
  access_epoch: number;
  revision: number;
}

/**
 * Unified AuthUser DTO serialized by serialize_auth_user().
 * Never carries email or raw plugin metadata.
 * `capabilities` is optional during Wave 0 for v1 api.ts compatibility;
 * Wave 1 normalizes it via AuthUserV2.
 */
export interface AuthUser {
  id: string;
  display_name?: string;
  roles: string[];
  mode: AuthMode | string;
  can_logout: boolean;
  login_url?: string | null;
  /** Non-null ONLY when is_admin() && is_safe_relative_path(). */
  admin_url?: string | null;
  account_url?: string | null;
  /** Admin-only approval badge; render with --sig-notice (never --sig-active). */
  pending_admin_count?: number;
  capabilities?: AuthCapabilities;
  quota?: MemberQuotaSummary | null;
}

export interface AuthUserV2 extends AuthUser {
  mode: AuthMode;
  capabilities: AuthCapabilities;
}

export interface LogoutResponse {
  ok: boolean;
  session_revoked?: boolean;
  revoked_jti?: string | null;
  redirect_url?: string | null;
  login_url?: string | null;
  federated_supported?: boolean;
}

export type LogoutState =
  | 'idle'
  | 'submitting'
  | 'verifying'
  | 'signed_out'
  | 'still_authenticated'
  | 'verification_failed';

/* =========================================================================
 * Hardware, Usage, Sessions & Async Operations (Blueprint Sections 4 & 5)
 * ========================================================================= */

export interface AcceleratorSpec {
  id: AcceleratorId;
  name: string;
  vram_gb: number;
  usable_vram_gib?: number;
  rate_per_hour: number;
  tier: string;
  tier_zh: string;
  /** Explicit null for G4 (render em-dash, never fabricate TFLOPS). */
  tflops_fp16?: number | null;
  supports_bf16?: boolean;
  arch?: string;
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
  estimated_hours_left?: number | null;
  global_usage_redacted?: boolean;
  stale: boolean;
  updated_at: number | null;
  error: string | null;
}

export interface SessionRecord {
  id: string;
  provider_id?: string | null;
  owner?: string;
  billing_owner?: string | null;
  name: string;
  accelerator: string;
  high_mem: boolean;
  status: string;
  allocation_phase?: AllocationPhase;
  allow_scheduler?: boolean;
  external_unmanaged?: boolean;
  created_at?: string | number | null;
  started_at?: string | number | null;
  stopped_at?: string | number | null;
  stop_decided_at_ms?: number | null;
  stop_requested_at_ms?: number | null;
  release_verified_at_ms?: number | null;
  last_probe_at?: number | null;
  gpu_util: number | null;
  vram_used_mb: number | null;
  vram_total_mb: number | null;
  temp_c: number | null;
  power_w: number | null;
  cu_used: number;
  cu_cap: number | null;
  stop_buffer_uc?: number;
  stop_buffer_cu?: number;
  uncertain_exposure_cu?: number;
  access_epoch?: number;
  quota_revision?: number | null;
  rate_per_hour: number;
  stop_reason?: string | null;
  error?: string | null;
  active_recipes: string[];
}

export interface OperationResponse {
  operation_id: string;
  op_type?: OperationType | 'terminate_owner';
  session_id?: string | null;
  target_session_id?: string | null;
  status: OperationStatus;
  access_revoked: boolean;
  all_confirmed_stopped: boolean;
  billing_may_continue: boolean;
  cleanup_pending_count: number | null;
  result?: Record<string, unknown>;
  error_code?: string | null;
  created_at_ms?: number;
  updated_at_ms?: number;
}

export interface LaunchQuote {
  accelerator: AcceleratorId | string;
  duration_minutes: number;
  rate_per_hour: number;
  /** Run budget Q_i (CU). */
  run_budget_cu: number;
  /** Release risk buffer G_i (CU) — risk buffer, not upstream release guarantee. */
  stop_buffer_cu: number;
  stop_buffer_seconds?: number;
  /** Total atomic reservation Q_i + G_i (CU). */
  total_reservation_cu: number;
  max_case_total_reservation_cu?: number;
  /** Available headroom H(u) across active quota windows. */
  available_to_commit_cu: number | null;
  quota_ok: boolean;
  blocking_reason?: string | null;
  blocking_code?: string | null;
  fallback_mode: FallbackMode;
  allow_higher_cost_fallback: boolean;
  max_rate_per_hour?: number | null;
  candidate_chain: string[];
  mock_mode: boolean;
  vram_fit?: VramFitStatusV2;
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
  rate_per_hour?: number | null;
}

export interface TunnelStatus {
  alive: boolean;
  session: string | null;
  session_id?: string | null;
  generation?: number;
  degraded?: boolean;
  ports: Record<string, boolean>;
}

export interface WatchdogStatus {
  enabled: boolean;
  idle_minutes: number;
  gpu_busy_pct: number;
  idle_seconds: number;
  veto_reason: string | null;
  max_runtime_minutes?: number | null;
}

export interface QueueSummary {
  pending: number;
  running: number;
  paused: boolean;
  auto_stop_on_drain: boolean;
  revision?: number;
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
  simulated?: boolean;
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

export interface SlotStatus {
  max_concurrent_sessions: number;
  active_count: number;
  available_slots: number;
  occupied_by_self: boolean;
  occupied_by_other: boolean;
  at_capacity: boolean;
}

export interface SshInfo {
  session_id: string;
  session_name?: string;
  host?: string;
  port?: number;
  user?: string;
  bastion_host?: string | null;
  proxy_host?: string | null;
  host_alias?: string;
  ssh_command: string;
  ssh_config: string;
  vscode_uri?: string | null;
  tunnel_alive?: boolean;
  mock_mode?: boolean;
  note?: string | null;
}

export interface RemoteFileItem {
  name: string;
  path: string;
  is_dir: boolean;
  size: number;
  mtime?: number | null;
}

export interface OverviewState {
  bootstrapped: boolean;
  version?: string;
  instance_id: string | null;
  event_watermark?: number;
  event_epoch?: string | null;
  stop_buffer_seconds?: number;
  slot_status?: SlotStatus | string | null;
  /** Admin-only persistent Emergency Stop-All lock fields (omitted for non-admins). */
  emergency_stop_locked?: boolean;
  drain_verified?: boolean;
  lock_revision?: number;
  deployment_role?: DeploymentRole;
  accept_paid_starts?: boolean;
  user: AuthUser;
  quota?: MemberQuotaSummary | null;
  mock_mode: boolean | null;
  busy: boolean;
  busy_action: string;
  usage: UsageSummary;
  active_session: SessionRecord | null;
  active_sessions?: SessionRecord[];
  sessions: SessionRecord[];
  accelerators: AcceleratorSpec[];
  juicer: JuicerOutcome | null;
  telemetry_history: TelemetrySample[];
  tunnel: TunnelStatus;
  tunnels_by_session?: Record<string, TunnelStatus>;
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

export interface GpuStartPayloadV2 extends GpuStartPayload {
  duration_minutes?: number | null;
  /** Mode A (false/default): strict non-increasing rate; Mode B (true): explicit higher cap. */
  allow_higher_cost_fallback?: boolean;
  max_rate_per_hour?: number | null;
  expected_access_epoch?: number | null;
  expected_quota_revision?: number | null;
}

export interface GpuStartResponse {
  ok: boolean;
  operation_id?: string | null;
  status?: OperationStatus;
  session: SessionRecord;
  fallback_used: boolean;
  requested_accelerator: string;
  actual_accelerator: string;
}

export interface StopAllResponse {
  ok: boolean;
  operation_id?: string | null;
  status?: OperationStatus;
  stopped_count: number;
  cleanup_pending_count: number | null;
  all_confirmed_stopped?: boolean;
  billing_may_continue?: boolean;
  emergency_stop_locked?: boolean;
  drain_verified?: boolean;
  lock_revision?: number;
  error?: string | null;
}

export interface EmergencyLockClearResponse {
  emergency_stop_locked: boolean;
  drain_verified: boolean;
  lock_revision: number;
}

/* =========================================================================
 * ExperimentSpec, Recipe Compilation & Full-Hyperparam Batch Jobs (Section 5)
 * ========================================================================= */

export type ExperimentTaskType =
  | 'lora_finetune'
  | 'full_finetune'
  | 'comfy_batch'
  | 'inference'
  | 'notebook';

export type LoraTargetModule =
  | 'q_proj'
  | 'k_proj'
  | 'v_proj'
  | 'o_proj'
  | 'gate_proj'
  | 'up_proj'
  | 'down_proj';

export interface ExperimentSpec {
  model_id: string;
  task_type: ExperimentTaskType;
  params_b?: number;
  num_layers?: number;
  hidden_size?: number;
  kv_dim?: number;
  intermediate_size?: number;
  num_kv_heads?: number;
  head_dim?: number;
  lora_rank?: number;
  lora_alpha?: number;
  rs_lora?: boolean;
  target_modules?: string[];
  quant?: QuantMethod;
  seq_len?: number;
  batch_size?: number;
  diffusion_steps?: number;
  diffusion_cfg?: number;
  diffusion_eta?: number;
  diffusion_seed?: number;
  diffusion_model_family?: 'sdxl' | 'flux' | 'video' | 'wan21';
  diffusion_width?: number;
  diffusion_height?: number;
  diffusion_frames?: number;
  nfe_one_distilled?: boolean;
  dataset_id?: string | null;
  dataset_sha256?: string | null;
  recommended_accelerator?: AcceleratorId | string | null;
  duration_minutes?: number | null;
}

export interface LoraJobPayload {
  model: string;
  lora_rank?: number;
  lora_alpha?: number;
  rs_lora?: boolean;
  target_modules?: string[];
  quant?: QuantMethod;
  seq_len?: number;
  batch_size?: number;
  learning_rate?: number;
  epochs?: number;
  dataset_snapshot_sha256?: string | null;
  timeout_s?: number;
  [key: string]: unknown;
}

export interface ComfyJobPayload {
  workflow?: Record<string, unknown> | string;
  diffusion_steps?: number;
  diffusion_cfg?: number;
  width?: number;
  height?: number;
  frames?: number;
  timeout_s?: number;
  [key: string]: unknown;
}

export interface HfDownloadJobPayload {
  repo_id: string;
  revision?: string;
  timeout_s?: number;
  [key: string]: unknown;
}

export interface CustomPythonJobPayload {
  script: string;
  timeout_s?: number;
  [key: string]: unknown;
}

export type JobPayload =
  | LoraJobPayload
  | ComfyJobPayload
  | HfDownloadJobPayload
  | CustomPythonJobPayload
  | Record<string, unknown>;

export interface RecipeCompileResponse {
  ok: boolean;
  spec: ExperimentSpec;
  task_type?: ExperimentTaskType;
  job_type?: JobType | null;
  queue_eligible?: boolean;
  blocking_reason?: string | null;
  use_cache?: boolean | null;
  quote: LaunchQuote;
  vram_estimate?: VramEstimateResponseV2 | null;
  llama_factory_yaml?: string | null;
  comfy_preset?: Record<string, unknown> | null;
  marimo_query?: string | null;
  job_payload?: JobPayload | null;
  warnings: string[];
}

export interface BatchJob {
  id: string;
  owner?: string;
  session_id?: string | null;
  dataset_id?: string | null;
  dataset_snapshot_sha256?: string | null;
  name: string;
  job_type: JobType;
  payload?: JobPayload;
  accelerator_pref: string;
  estimated_cu: number | null;
  cu_used: number;
  status: JobStatusV2 | string;
  priority: number;
  retries: number;
  max_retries: number;
  progress_pct: number;
  progress_seq?: number;
  created_at: string | number;
  started_at?: string | number | null;
  finished_at?: string | number | null;
  exit_code?: number | null;
  log_text: string;
  artifact_id?: string | null;
  artifact_checksum?: string | null;
  artifact_download_url?: string | null;
  error?: string | null;
}

export interface JobsListResponse {
  items: BatchJob[];
  paused: boolean;
  auto_stop_on_drain: boolean;
  estimated_total_cu: number;
  revision?: number;
}

export interface JobLogsResponse {
  job_id: string;
  cursor: number;
  content: string;
  truncated?: boolean;
}

export interface CreateJobPayload {
  name: string;
  job_type: JobType;
  accelerator_pref: string;
  dataset_id?: string | null;
  expected_dataset_sha256?: string | null;
  priority?: number;
  max_retries?: number;
  estimated_cu?: number;
  payload: JobPayload;
}

export interface DatasetValidationError {
  line: number;
  message: string;
  duplicate_keys?: boolean;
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
  revision?: number;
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
  quant: 'fp16' | 'bf16' | 'int8' | 'nf4' | 'q4_k_m' | 'fp32' | 'fp8';
  lora_rank: number;
  seq_len: number;
  batch_size: number;
  mode: 'lora' | 'inference' | 'full';
  num_layers?: number;
  kv_dim?: number;
}

export interface GpuCompatEntry {
  id: AcceleratorId;
  name: string;
  vram_gb: number;
  usable_vram_gib?: number;
  status: 'fits' | 'tight' | 'insufficient' | 'unsupported' | 'uncertain' | 'measured';
  headroom_gb: number;
  reason?: string | null;
  tflops_fp16?: number | null;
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

export interface VramEstimateResponseV2 extends VramEstimateResponse {
  weights_gib: number;
  kv_cache_gib: number;
  gradients_gib: number;
  optimizer_gib: number;
  activations_gib: number;
  total_gib: number;
  weights_evidence: EvidenceLevel;
  kv_evidence: EvidenceLevel;
  kv_cache_bytes: number;
  training_kv_disabled_note?: string | null;
}

export interface LoraMathRequest {
  hidden_size: number;
  num_layers: number;
  rank: number;
  alpha: number;
  target_modules: number;
  target_module_names?: string[];
  rs_lora?: boolean;
  kv_dim?: number;
  ffn_dim?: number;
  total_model_params?: number;
}

export interface LoraMathRequestV2 {
  hidden_size: number;
  num_layers: number;
  rank: number;
  alpha: number;
  target_modules: string[];
  rs_lora?: boolean;
  kv_dim?: number;
  ffn_dim?: number;
  total_model_params?: number;
}

export interface LoraMathResponse {
  base_params: number;
  total_model_params?: number;
  trainable_params: number;
  reduction_pct: number;
  ratio_of_target_pct?: number;
  ratio_of_model_pct?: number;
  adapter_mb: number;
  adapter_mib?: number;
  scaling_factor: number;
  rs_lora?: boolean;
  evidence_level?: EvidenceLevel;
}

/* =========================================================================
 * Analytics, Settings (OCC), Admin Fleet & Health Probes
 * ========================================================================= */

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
  global_usage_redacted?: boolean;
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

export interface AdminFleetItem {
  session_id: string;
  provider_id: string | null;
  owner: string;
  owner_display_name?: string | null;
  name: string;
  accelerator: string;
  status: string;
  allocation_phase: AllocationPhase;
  rate_per_hour: number;
  cu_used: number;
  cu_cap: number | null;
  stop_buffer_cu: number;
  started_at_ms: number | null;
  gpu_util: number | null;
  vram_used_mb: number | null;
  vram_total_mb: number | null;
  active_recipes: string[];
  external_unmanaged: boolean;
  access_epoch: number;
}

export interface AdminFleetResponse {
  items: AdminFleetItem[];
  active_count: number;
  max_concurrent_sessions: number;
  cleanup_pending_count: number;
  deployment_role: DeploymentRole;
  accept_paid_starts: boolean;
}

export interface AdminOverviewSummary {
  owner_floor_cu: number | null;
  effective_balance_cu?: number | null;
  shared_headroom_cu?: number | null;
}

export interface AdminQuotaPolicyRecord extends MemberQuotaSummary {
  owner: string;
  display_name?: string | null;
  policy_source: 'core' | 'plugin';
  source_revision: number;
  updated_by: string;
  updated_at_ms: number;
}

export interface ReadyHealth {
  ok: boolean;
  status?: string;
  db?: boolean;
  provider?: string;
  mock?: boolean;
  auth_mode?: string;
  instance_id?: string | null;
}

export interface ProtectionHealth {
  ok: boolean;
  accept_paid_starts: boolean;
  deployment_role: DeploymentRole;
  watchdog_heartbeat_age_ms: number | null;
  cleanup_backlog: number;
  write_lock_wait_p95_ms: number | null;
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
