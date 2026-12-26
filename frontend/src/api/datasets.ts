import { apiRequest, generateIdempotencyKey } from '../api';
import { triggerDownloadFromEndpoint } from './admin';
import type {
  BatchJob,
  CreateJobPayload,
  JobLogsResponse,
  JobsListResponse,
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

  const id = String(r.id ?? '');
  const artifactId = r.artifact_id ? String(r.artifact_id) : r.artifact_checksum ? id : null;

  return {
    id,
    owner: r.owner ? String(r.owner) : 'local',
    session_id: r.session_id ? String(r.session_id) : null,
    dataset_id: r.dataset_id ? String(r.dataset_id) : null,
    dataset_snapshot_sha256: r.dataset_snapshot_sha256 ? String(r.dataset_snapshot_sha256) : null,
    name: String(r.name ?? 'Untitled Job'),
    job_type,
    payload,
    accelerator_pref: String(r.accelerator_pref ?? 'L4').toUpperCase(),
    estimated_cu: asOptNum(r.estimated_cu),
    cu_used: asNum(r.cu_used, 0),
    status: String(r.status ?? 'QUEUED').toUpperCase(),
    priority: asNum(r.priority, 50),
    retries: asNum(r.retries, 0),
    max_retries: asNum(r.max_retries, 2),
    progress_pct: Math.min(100, Math.max(0, asNum(r.progress_pct, 0))),
    progress_seq: asOptNum(r.progress_seq) ?? undefined,
    created_at: (r.created_at as string | number | undefined) ?? Date.now(),
    started_at: (r.started_at as string | number | null | undefined) ?? null,
    finished_at: (r.finished_at as string | number | null | undefined) ?? null,
    exit_code: asOptNum(r.exit_code),
    log_text: String(r.log_text ?? ''),
    artifact_id: artifactId,
    artifact_checksum: r.artifact_checksum ? String(r.artifact_checksum) : null,
    artifact_download_url:
      r.artifact_download_url && typeof r.artifact_download_url === 'string'
        ? r.artifact_download_url
        : artifactId
          ? `/api/v1/artifacts/${encodeURIComponent(artifactId)}/download`
          : null,
    error: r.error ? String(r.error) : null,
  };
}

export async function getJobs(): Promise<JobsListResponse> {
  const res = await apiRequest<Record<string, unknown>>('/api/v1/jobs');
  const items = Array.isArray(res.items) ? res.items.map(normalizeBatchJob) : [];
  return {
    items,
    paused: Boolean(res.paused),
    auto_stop_on_drain: typeof res.auto_stop_on_drain === 'boolean' ? res.auto_stop_on_drain : true,
    estimated_total_cu: asNum(
      res.estimated_total_cu,
      items.reduce((acc, item) => acc + (item.estimated_cu ?? 0), 0)
    ),
    revision: asOptNum(res.revision) ?? undefined,
  };
}

export async function getJobLogs(
  jobId: string,
  after = 0,
  signal?: AbortSignal
): Promise<JobLogsResponse> {
  const res = await apiRequest<Record<string, unknown>>(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/logs?after=${Math.max(0, Math.trunc(after))}`,
    { signal }
  );
  return {
    job_id: String(res.job_id ?? jobId),
    cursor: asNum(res.cursor, after),
    content: String(res.content ?? res.log_text ?? ''),
    truncated: Boolean(res.truncated),
  };
}

export async function createJob(
  payload: CreateJobPayload,
  idempotencyKey?: string
): Promise<BatchJob> {
  const res = await apiRequest<Record<string, unknown>>('/api/v1/jobs', {
    method: 'POST',
    idempotencyKey: idempotencyKey ?? generateIdempotencyKey('job'),
    body: JSON.stringify(payload),
  });
  return normalizeBatchJob(res.item ?? res);
}

export async function cancelJob(jobId: string): Promise<BatchJob> {
  const res = await apiRequest<Record<string, unknown>>(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/cancel`,
    { method: 'POST' }
  );
  return normalizeBatchJob(res.item ?? res);
}

export async function retryJob(jobId: string): Promise<BatchJob> {
  const res = await apiRequest<Record<string, unknown>>(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/retry`,
    { method: 'POST' }
  );
  return normalizeBatchJob(res.item ?? res);
}

export async function deleteJob(jobId: string): Promise<void> {
  await apiRequest(`/api/v1/jobs/${encodeURIComponent(jobId)}`, { method: 'DELETE' });
}

export async function controlQueue(
  action: 'pause' | 'resume' | 'drain_now' | 'set_auto_stop' | 'toggle_auto_stop',
  opts?: { autoStopOnDrain?: boolean; expectedRevision?: number }
): Promise<void> {
  await apiRequest('/api/v1/jobs/control', {
    method: 'POST',
    body: JSON.stringify({
      action,
      ...(opts?.autoStopOnDrain !== undefined ? { auto_stop_on_drain: opts.autoStopOnDrain } : {}),
      ...(opts?.expectedRevision !== undefined ? { expected_revision: opts.expectedRevision } : {}),
    }),
  });
}

export async function downloadArtifact(
  artifactId: string,
  fallbackName = 'artifact.tar.gz'
): Promise<void> {
  await triggerDownloadFromEndpoint(
    `/api/v1/artifacts/${encodeURIComponent(artifactId)}/download`,
    fallbackName
  );
}
