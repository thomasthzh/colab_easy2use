import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Download,
  FileText,
  ListOrdered,
  Pause,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Trash2,
  XCircle,
} from 'lucide-react';
import { api, ApiClientError, generateIdempotencyKey } from '../api';
import {
  cancelJob,
  controlQueue,
  createJob,
  deleteJob,
  downloadArtifact,
  getJobs,
  retryJob,
} from '../api/datasets';
import { LabEmptyState } from '../components/LabEmptyState';
import { formatCuDisplay } from '../components/MetricNumber';
import { Modal } from '../components/Modal';
import { datasetSyncStore, experimentDraftStore, toastStore, useStore } from '../stores';
import type {
  AcceleratorId,
  BatchJob,
  CreateJobPayload,
  DatasetItem,
  JobType,
  Lang,
  OverviewState,
  QuantMethod,
  RoutePath,
} from '../types';

interface QueueViewProps {
  overview: OverviewState;
  lang: Lang;
  onNavigate?: (path: RoutePath) => void;
  onInspectJobLogs: (jobId: string) => void;
  onRequestStartWorkerGpu: (gpu: AcceleratorId) => void;
  onRefreshState: (force?: boolean) => Promise<void>;
}

const JOB_STATE_META: Record<string, { zh: string; en: string; badge: string }> = {
  QUEUED: { zh: '排队中', en: 'QUEUED', badge: 'lab-badge-neutral' },
  WAITING_GPU: { zh: '等待算力', en: 'WAITING_GPU', badge: 'lab-badge-notice' },
  RUNNING: { zh: '运行中', en: 'RUNNING', badge: 'lab-badge-active' },
  CANCELLING: { zh: '取消中', en: 'CANCELLING', badge: 'lab-badge-warn' },
  BLOCKED_QUOTA: { zh: '配额受限', en: 'BLOCKED_QUOTA', badge: 'lab-badge-warn' },
  RECOVERING: { zh: '恢复中', en: 'RECOVERING', badge: 'lab-badge-warn' },
  VERIFYING_ARTIFACT: { zh: '校验产物', en: 'VERIFYING_ARTIFACT', badge: 'lab-badge-notice' },
  RETRYABLE: { zh: '待重试', en: 'RETRYABLE', badge: 'lab-badge-warn' },
  RECOVERY_PENDING: { zh: '待恢复确认', en: 'RECOVERY_PENDING', badge: 'lab-badge-warn' },
  SUCCEEDED: { zh: '已完成', en: 'SUCCEEDED', badge: 'lab-badge-live' },
  FAILED: { zh: '失败', en: 'FAILED', badge: 'lab-badge-danger' },
  CANCELLED: { zh: '已取消', en: 'CANCELLED', badge: 'lab-badge-neutral' },
  PAUSED: { zh: '已暂停', en: 'PAUSED', badge: 'lab-badge-neutral' },
};
const DEFAULT_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj'];
const ALL_MODULES = [
  'q_proj',
  'k_proj',
  'v_proj',
  'o_proj',
  'gate_proj',
  'up_proj',
  'down_proj',
];

/**
 * Unattended Batch Queue View (Blueprint Section 5.5):
 * - Prefills FULL ExperimentSpec hyperparameters from experimentDraftStore (ZERO hardcoded lora_rank:16).
 * - Sends expected_dataset_sha256 for immutable dataset_snapshots binding at enqueue time.
 * - Uses explicit OCC expected_revision on queue controls and job patches.
 * - Supports offline artifact download via GET /api/v1/artifacts/{id}/download even when GPU is stopped.
 */
export const QueueView: React.FC<QueueViewProps> = ({
  overview,
  lang,
  onNavigate,
  onInspectJobLogs,
  onRequestStartWorkerGpu,
  onRefreshState,
}) => {
  const isZh = lang === 'zh';
  const draft = useStore(experimentDraftStore);
  const dsSync = useStore(datasetSyncStore);

  const [jobs, setJobs] = useState<BatchJob[]>([]);
  const [paused, setPaused] = useState(overview.queue.paused);
  const [autoStop, setAutoStop] = useState(overview.queue.auto_stop_on_drain);
  const [queueRev, setQueueRev] = useState<number>(overview.queue.revision ?? 1);
  const [loading, setLoading] = useState(true);
  const [loadErr, setLoadErr] = useState<string | null>(null);
  const [datasets, setDatasets] = useState<DatasetItem[]>(dsSync.items);

  // Create Job Modal state
  const [createOpen, setCreateOpen] = useState(false);
  const [jobName, setJobName] = useState('');
  const [jobType, setJobType] = useState<JobType>('lora_finetune');
  const [accPref, setAccPref] = useState<AcceleratorId>('L4');
  const [selectedDsId, setSelectedDsId] = useState<string>('');
  const [estCu, setEstCu] = useState<number | null>(null);
  const fetchSeqRef = useRef(0);
  const [modelId, setModelId] = useState('Qwen/Qwen2.5-7B-Instruct');
  const [loraRank, setLoraRank] = useState<number>(32);
  const [loraAlpha, setLoraAlpha] = useState<number>(64);
  const [rsLora, setRsLora] = useState<boolean>(false);
  const [targetModules, setTargetModules] = useState<string[]>(DEFAULT_MODULES);
  const [quant, setQuant] = useState<QuantMethod>('nf4');
  const [seqLen, setSeqLen] = useState<number>(2048);
  const [batchSize, setBatchSize] = useState<number>(2);
  const [customScript, setCustomScript] = useState('');
  const [repoId, setRepoId] = useState('');
  const [comfyWorkflow, setComfyWorkflow] = useState('{}');
  const [submitting, setSubmitting] = useState(false);
  const [formErr, setFormErr] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<BatchJob | null>(null);
  const jobIdemKeyRef = useRef<string>('');
  const canManageQueue = overview.user.capabilities?.manage_settings === true;

  const fetchQueue = useCallback(async () => {
    const seq = ++fetchSeqRef.current;
    setLoading(true);
    setLoadErr(null);
    try {
      const res = await getJobs();
      if (seq !== fetchSeqRef.current) return;
      setJobs(res.items);
      setPaused(res.paused);
      setAutoStop(res.auto_stop_on_drain);
      if (res.revision !== undefined) setQueueRev(res.revision);
    } catch (err) {
      if (seq !== fetchSeqRef.current) return;
      setLoadErr(
        err instanceof ApiClientError
          ? err.message
          : isZh
            ? '无法加载批处理队列'
            : 'Failed to load batch queue'
      );
    } finally {
      if (seq === fetchSeqRef.current) setLoading(false);
    }
  }, [isZh]);

  const fetchDatasets = useCallback(async () => {
    try {
      const items = await api.getDatasets();
      setDatasets(items);
    } catch {
      // keep cached datasets
    }
  }, []);

  useEffect(() => {
    void fetchQueue();
    void fetchDatasets();
  }, [fetchQueue, fetchDatasets]);

  // Auto-populate form from staged ExperimentSpec (0-CU LearnView -> Compile -> Queue)
  const applyDraftToForm = useCallback(() => {
    const spec = draft.spec;
    if (
      !spec ||
      draft.compiled?.queue_eligible === false ||
      (spec.task_type !== 'lora_finetune' &&
        spec.task_type !== 'comfy_batch' &&
        spec.task_type !== 'full_finetune')
    ) {
      return;
    }
    setModelId(spec.model_id || 'Qwen/Qwen2.5-7B-Instruct');
    const isComfy = spec.task_type === 'comfy_batch';
    setJobType(isComfy ? 'comfy_batch' : 'lora_finetune');
    if (spec.recommended_accelerator) {
      setAccPref(spec.recommended_accelerator as AcceleratorId);
    }
    if (typeof spec.lora_rank === 'number') setLoraRank(spec.lora_rank);
    if (typeof spec.lora_alpha === 'number') setLoraAlpha(spec.lora_alpha);
    if (typeof spec.rs_lora === 'boolean') setRsLora(spec.rs_lora);
    if (Array.isArray(spec.target_modules) && spec.target_modules.length > 0) {
      setTargetModules(spec.target_modules);
    }
    if (spec.quant) setQuant(spec.quant);
    if (typeof spec.seq_len === 'number') setSeqLen(spec.seq_len);
    if (typeof spec.batch_size === 'number') setBatchSize(spec.batch_size);
    if (spec.dataset_id) setSelectedDsId(spec.dataset_id);
    if (draft.compiled?.quote.total_reservation_cu) {
      setEstCu(Number(draft.compiled.quote.total_reservation_cu.toFixed(4)));
    } else {
      setEstCu(null);
    }
    if (isComfy) {
      const preset = draft.compiled?.comfy_preset as Record<string, unknown> | null | undefined;
      const jobPayload = draft.compiled?.job_payload as Record<string, unknown> | null | undefined;
      const wf =
        preset?.comfy_workflow ??
        jobPayload?.workflow ?? {
          '1': {
            class_type: 'KSampler',
            inputs: {
              steps: spec.diffusion_steps ?? 24,
              cfg: spec.diffusion_cfg ?? 7.0,
              seed: spec.diffusion_seed ?? 42,
              sampler_name: spec.nfe_one_distilled ? 'euler' : 'ddim',
            },
          },
          '2': {
            class_type: 'EmptyLatentImage',
            inputs: {
              width: spec.diffusion_width ?? 1024,
              height: spec.diffusion_height ?? 1024,
              batch_size: spec.diffusion_frames ?? 1,
            },
          },
        };
      setComfyWorkflow(typeof wf === 'string' ? wf : JSON.stringify(wf, null, 2));
      setJobName(
        `${spec.diffusion_model_family ?? 'diff'}-${spec.diffusion_width ?? 1024}x${spec.diffusion_height ?? 1024}-${spec.diffusion_steps ?? 24}st`
      );
    } else {
      setJobName(
        `${spec.model_id.split('/').pop() ?? 'exp'}-r${spec.lora_rank ?? loraRank}-${spec.quant ?? quant}`
      );
    }
    setCreateOpen(true);
  }, [draft, loraRank, quant]);

  const handleControl = async (
    action: 'pause' | 'resume' | 'set_auto_stop',
    nextAutoStop?: boolean
  ) => {
    try {
      await controlQueue(action, {
        autoStopOnDrain: nextAutoStop,
        expectedRevision: queueRev,
      });
      await fetchQueue();
      await onRefreshState(true);
    } catch (err) {
      toastStore.push({
        level: 'error',
        title: isZh ? '队列控制更新失败' : 'Queue control update failed',
        detail: err instanceof ApiClientError ? err.message : undefined,
      });
    }
  };

  const handleCreateJob = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!jobName.trim()) {
      setFormErr(isZh ? '请输入任务名称' : 'Job name is required');
      return;
    }
    const chosenDataset = datasets.find((d) => d.id === selectedDsId) ?? null;
    const expectedSha = selectedDsId
      ? selectedDsId === draft.spec?.dataset_id && draft.spec?.dataset_sha256
        ? draft.spec.dataset_sha256
        : (chosenDataset?.sha256 ?? null)
      : null;

    let payload: CreateJobPayload['payload'];
    if (jobType === 'lora_finetune') {
      const spec = draft.spec;
      const draftUnchanged = Boolean(
        spec &&
          draft.compiled?.llama_factory_yaml &&
          modelId.trim() === spec.model_id &&
          loraRank === (spec.lora_rank ?? loraRank) &&
          loraAlpha === (spec.lora_alpha ?? loraAlpha) &&
          rsLora === Boolean(spec.rs_lora) &&
          quant === (spec.quant ?? quant) &&
          seqLen === (spec.seq_len ?? seqLen) &&
          batchSize === (spec.batch_size ?? batchSize) &&
          targetModules.join(',') === (spec.target_modules ?? targetModules).join(',')
      );
      payload = {
        model: modelId.trim(),
        ...(spec?.task_type === 'full_finetune' ? { task_type: 'full_finetune' } : {}),
        lora_rank: loraRank,
        lora_alpha: loraAlpha,
        rs_lora: rsLora,
        target_modules: targetModules,
        quant,
        seq_len: seqLen,
        batch_size: batchSize,
        ...(expectedSha ? { dataset_snapshot_sha256: expectedSha } : {}),
        ...(draftUnchanged ? { llamafactory_yaml: draft.compiled!.llama_factory_yaml } : {}),
      };
    } else if (jobType === 'comfy_batch') {
      try {
        const parsed = comfyWorkflow.trim().startsWith('/')
          ? comfyWorkflow.trim()
          : JSON.parse(comfyWorkflow);
        const s = draft.spec;
        payload = {
          workflow: parsed,
          ...(s?.diffusion_model_family ? { diffusion_model_family: s.diffusion_model_family } : {}),
          ...(s?.diffusion_steps !== undefined ? { diffusion_steps: s.diffusion_steps } : {}),
          ...(s?.diffusion_cfg !== undefined ? { diffusion_cfg: s.diffusion_cfg } : {}),
          ...(s?.diffusion_eta !== undefined ? { diffusion_eta: s.diffusion_eta } : {}),
          ...(s?.diffusion_width !== undefined
            ? { diffusion_width: s.diffusion_width, width: s.diffusion_width }
            : {}),
          ...(s?.diffusion_height !== undefined
            ? { diffusion_height: s.diffusion_height, height: s.diffusion_height }
            : {}),
          ...(s?.diffusion_frames !== undefined
            ? { diffusion_frames: s.diffusion_frames, frames: s.diffusion_frames }
            : {}),
          ...(s?.diffusion_seed !== undefined
            ? { diffusion_seed: s.diffusion_seed, seed: s.diffusion_seed }
            : {}),
          ...(s?.nfe_one_distilled !== undefined ? { nfe_one_distilled: s.nfe_one_distilled } : {}),
        };
      } catch {
        setFormErr(isZh ? '请输入合法的 JSON 工作流或远端路径' : 'Provide valid JSON workflow or remote path');
        return;
      }
    } else if (jobType === 'hf_download') {
      if (!repoId.trim()) {
        setFormErr(isZh ? '请输入 HuggingFace 仓库 ID' : 'Enter HuggingFace repo_id');
        return;
      }
      payload = { repo_id: repoId.trim() };
    } else {
      if (!customScript.trim()) {
        setFormErr(isZh ? '请输入 Python 执行脚本' : 'Enter Python script');
        return;
      }
      payload = { script: customScript };
    }

    const submittedDraftRevision = draft.draftRevision;
    setSubmitting(true);
    setFormErr(null);
    if (!jobIdemKeyRef.current) {
      jobIdemKeyRef.current = generateIdempotencyKey('job');
    }
    try {
      await createJob(
        {
          name: jobName.trim(),
          job_type: jobType,
          accelerator_pref: accPref,
          dataset_id: selectedDsId || null,
          expected_dataset_sha256: expectedSha,
          ...(estCu !== null && Number.isFinite(estCu) ? { estimated_cu: estCu } : {}),
          payload,
        },
        jobIdemKeyRef.current
      );
      jobIdemKeyRef.current = '';
      setCreateOpen(false);
      experimentDraftStore.clearDraftIfRevisionMatches(submittedDraftRevision);
      toastStore.push({
        level: 'success',
        title: selectedDsId
          ? isZh
            ? '批处理任务已入队（快照已锁定）'
            : 'Batch job queued (snapshot locked)'
          : isZh
            ? '批处理任务已入队'
            : 'Batch job queued',
      });
      await fetchQueue();
      await onRefreshState(true);
    } catch (err) {
      setFormErr(
        err instanceof ApiClientError
          ? err.message
          : isZh
            ? '创建任务失败'
            : 'Failed to create job'
      );
    } finally {
      setSubmitting(false);
    }
  };

  const toggleModule = (mod: string) => {
    setTargetModules((prev) =>
      prev.includes(mod) ? (prev.length > 1 ? prev.filter((m) => m !== mod) : prev) : [...prev, mod]
    );
  };

  const handleDownloadArtifact = async (job: BatchJob) => {
    if (!job.artifact_id) return;
    try {
      await downloadArtifact(job.artifact_id, `${job.name.replace(/\s+/g, '_')}.tar.gz`);
      toastStore.push({
        level: 'success',
        title: isZh ? '已开始离线下载产物（0 CU）' : 'Offline artifact download started (0 CU)',
      });
    } catch (err) {
      toastStore.push({
        level: 'error',
        title: isZh ? '产物下载失败' : 'Artifact download failed',
        detail: err instanceof ApiClientError ? err.message : undefined,
      });
    }
  };

  const hasWorkerGpu = Boolean(
    overview.active_session &&
      overview.active_session.status.toUpperCase() === 'RUNNING' &&
      overview.active_session.allow_scheduler
  );

  return (
    <div className="space-y-4">
      {/* Staged ExperimentSpec Banner */}
      {draft.spec &&
        draft.compiled?.queue_eligible !== false &&
        (draft.spec.task_type === 'lora_finetune' ||
          draft.spec.task_type === 'comfy_batch' ||
          draft.spec.task_type === 'full_finetune') && (
        <div
          data-testid="queue-staged-spec-banner"
          className="lab-panel lab-rail-notice p-4 flex flex-wrap items-center justify-between gap-3"
        >
          <div className="space-y-0.5 text-xs">
            <div className="font-semibold text-lab-primary">
              {isZh ? '已从 0-CU 学院接收完整实验超参（未自动启动 GPU）' : 'Staged ExperimentSpec Ready (0 CU — No Auto-Start)'}
            </div>
            <div className="lab-mono text-lab-secondary">
              {draft.spec.task_type === 'comfy_batch'
                ? `${draft.spec.model_id} · ${(draft.spec.diffusion_model_family ?? 'sdxl').toUpperCase()} · ${draft.spec.diffusion_width ?? 1024}×${draft.spec.diffusion_height ?? 1024}${draft.spec.diffusion_frames && draft.spec.diffusion_frames > 1 ? `×${draft.spec.diffusion_frames}f` : ''} · ${draft.spec.diffusion_steps ?? 24}st · CFG ${draft.spec.diffusion_cfg ?? 7} · η=${draft.spec.diffusion_eta ?? 0} · seed=${draft.spec.diffusion_seed ?? 42}`
                : `${draft.spec.model_id} · r=${draft.spec.lora_rank ?? '—'} · α=${draft.spec.lora_alpha ?? '—'} · ${draft.spec.rs_lora ? 'rsLoRA' : 'LoRA'} · ${draft.spec.quant ?? 'nf4'} · seq=${draft.spec.seq_len ?? 2048} · bs=${draft.spec.batch_size ?? 2}`}
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={applyDraftToForm}
              data-testid="queue-apply-draft-btn"
              className="lab-btn lab-btn-primary lab-btn-sm"
            >
              {isZh ? '载入新建任务表单' : 'Prefill New Job'}
            </button>
            <button
              type="button"
              onClick={() => experimentDraftStore.clearDraft()}
              className="lab-btn lab-btn-ghost lab-btn-sm"
            >
              {isZh ? '清除' : 'Dismiss'}
            </button>
          </div>
        </div>
      )}

      {/* Header & Queue Controls */}
      <div className="lab-panel p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <ListOrdered className="w-4 h-4 text-lab-secondary" />
          <div>
            <h1 className="text-base font-semibold text-lab-primary">
              {isZh ? '无人值守批处理队列' : 'Unattended Batch Queue'}
            </h1>
            <p className="text-xs text-lab-muted">
              {isZh
                ? 'SQLite WAL 持久化调度 · 入队锁定不可变数据集快照 · 完成后支持关卡离线下载产物'
                : 'SQLite WAL persistent scheduler · Immutable dataset snapshots · Offline artifact downloads'}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {canManageQueue ? (
            <>
              <label className="inline-flex items-center gap-2 text-xs text-lab-secondary px-2">
                <input
                  type="checkbox"
                  checked={autoStop}
                  onChange={(e) => void handleControl('set_auto_stop', e.target.checked)}
                  className="lab-checkbox"
                />
                <span>{isZh ? '排空自动停卡' : 'Auto-Stop on Drain'}</span>
              </label>

              <button
                type="button"
                onClick={() => void handleControl(paused ? 'resume' : 'pause')}
                data-testid="queue-pause-toggle-btn"
                className="lab-btn lab-btn-secondary lab-btn-sm"
              >
                {paused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
                <span>{paused ? (isZh ? '恢复调度' : 'Resume') : isZh ? '暂停调度' : 'Pause'}</span>
              </button>
            </>
          ) : (
            <span
              data-testid="queue-readonly-status"
              className={`lab-badge ${paused ? 'lab-badge-warn' : 'lab-badge-live'}`}
            >
              {paused
                ? isZh
                  ? '调度器已暂停'
                  : 'Scheduler Paused'
                : isZh
                  ? '调度器就绪'
                  : 'Scheduler Ready'}
            </span>
          )}

          {!hasWorkerGpu && overview.user.capabilities?.use_compute === true && (
            <button
              type="button"
              onClick={() => {
                const pendingJob = jobs.find((j) => j.status.toUpperCase() === 'QUEUED' || j.status.toUpperCase() === 'WAITING_GPU');
                const targetGpu = (pendingJob?.accelerator_pref || accPref || 'L4') as AcceleratorId;
                onRequestStartWorkerGpu(targetGpu);
              }}
              className="lab-btn lab-btn-secondary lab-btn-sm"
            >
              {isZh ? '预览并启动调度 GPU' : 'Preview Worker GPU'}
            </button>
          )}

          <button
            type="button"
            onClick={() => {
              jobIdemKeyRef.current = generateIdempotencyKey('job');
              setFormErr(null);
              setCreateOpen(true);
            }}
            data-testid="queue-create-job-btn"
            className="lab-btn lab-btn-primary lab-btn-sm"
          >
            <Plus className="w-4 h-4" />
            <span>{isZh ? '新建任务' : 'New Job'}</span>
          </button>
        </div>
      </div>

      {overview.active_session &&
        overview.active_session.status.toUpperCase() === 'RUNNING' &&
        !overview.active_session.allow_scheduler && (
          <div
            data-testid="queue-allow-scheduler-hint"
            className="lab-alert lab-alert-notice text-xs"
          >
            {isZh
              ? '当前运行中的 GPU 未开启「允许队列调度器消费」，排队任务不会占用此会话。'
              : 'Active GPU runtime does not allow batch queue scheduling; queued jobs will not preempt this session.'}
          </div>
        )}

      {/* Job List */}
      <div className="lab-panel overflow-hidden">
        {loading ? (
          <div className="p-8 text-center text-xs text-lab-muted">
            {isZh ? '正在同步批处理队列...' : 'Loading batch queue...'}
          </div>
        ) : loadErr ? (
          <div className="p-6 flex items-center justify-between gap-3">
            <span className="text-xs text-sig-danger">{loadErr}</span>
            <button type="button" onClick={() => void fetchQueue()} className="lab-btn lab-btn-secondary lab-btn-sm">
              <RefreshCw className="w-3.5 h-3.5" />
              <span>{isZh ? '重试' : 'Retry'}</span>
            </button>
          </div>
        ) : jobs.length === 0 ? (
          <LabEmptyState
            icon={<ListOrdered className="w-5 h-5" />}
            title={isZh ? '当前队列为空' : 'Batch queue is empty'}
            description={
              isZh
                ? '可从 0-CU 学院编译超参或点击「新建任务」添加。'
                : 'Compile hyperparameters from 0-CU Studio or click New Job to enqueue.'
            }
            action={
              onNavigate ? (
                <button
                  type="button"
                  onClick={() => onNavigate('/learn')}
                  className="lab-btn lab-btn-secondary lab-btn-sm"
                >
                  {isZh ? '前往 0-CU 学院编译超参' : 'Open 0-CU Studio'}
                </button>
              ) : undefined
            }
          />
        ) : (
          <div className="divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
            {jobs.map((job) => {
              const st = job.status.toUpperCase();
              const meta = JOB_STATE_META[st] ?? { zh: `未知状态 (${st})`, en: `UNKNOWN (${st})`, badge: 'lab-badge-neutral' };

              return (
                <div
                  key={job.id}
                  data-testid={`job-row-${job.id}`}
                  className="p-4 flex flex-wrap items-center justify-between gap-3"
                >
                  <div className="space-y-1 min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className={`lab-badge ${meta.badge}`} title={st}>{isZh ? meta.zh : meta.en}</span>
                      <span className="text-sm font-semibold text-lab-primary truncate">
                        {job.name}
                      </span>
                      <span className="lab-mono text-xs text-lab-muted">{job.accelerator_pref}</span>
                      {job.progress_pct > 0 && st === 'RUNNING' && (
                        <span className="lab-mono text-xs text-lab-secondary">{job.progress_pct}%</span>
                      )}
                      {job.retries > 0 && (
                        <span className="lab-mono text-xs text-lab-muted">
                          {isZh ? `重试 ${job.retries}/${job.max_retries}` : `Retry ${job.retries}/${job.max_retries}`}
                        </span>
                      )}
                    </div>
                    <div className="flex flex-wrap items-center gap-3 text-xs text-lab-secondary tabular-nums">
                      <span>{job.job_type}</span>
                      <span>
                        {formatCuDisplay(job.cu_used, 'ledger')} /{' '}
                        {job.estimated_cu === null ? (isZh ? '待估算' : 'Est. —') : `${formatCuDisplay(job.estimated_cu, 'ledger')} CU`}
                      </span>
                      {job.dataset_snapshot_sha256 && (
                        <span className="lab-mono text-lab-muted">
                          sha256:{job.dataset_snapshot_sha256.slice(0, 10)}
                        </span>
                      )}
                      {job.error && <span className="text-sig-danger">{job.error}</span>}
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => onInspectJobLogs(job.id)}
                      className="lab-btn lab-btn-ghost lab-btn-sm"
                    >
                      <FileText className="w-3.5 h-3.5" />
                      <span>{isZh ? '日志' : 'Logs'}</span>
                    </button>

                    {st === 'SUCCEEDED' && job.artifact_id && (
                      <button
                        type="button"
                        onClick={() => void handleDownloadArtifact(job)}
                        data-testid={`job-download-${job.id}`}
                        className="lab-btn lab-btn-secondary lab-btn-sm"
                      >
                        <Download className="w-3.5 h-3.5" />
                        <span>{isZh ? '离线下载' : 'Download'}</span>
                      </button>
                    )}

                    {(st === 'FAILED' || st === 'CANCELLED' || st === 'RETRYABLE') && (
                      <button
                        type="button"
                        onClick={async () => {
                          try {
                            await retryJob(job.id);
                            await fetchQueue();
                          } catch (err) {
                            toastStore.push({
                              level: 'error',
                              title: isZh ? '重试任务失败' : 'Retry failed',
                              detail: err instanceof ApiClientError ? err.message : undefined,
                            });
                          }
                        }}
                        className="lab-btn lab-btn-secondary lab-btn-sm"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                        <span>{isZh ? '重试' : 'Retry'}</span>
                      </button>
                    )}

                    {(st === 'QUEUED' ||
                      st === 'WAITING_GPU' ||
                      st === 'RUNNING' ||
                      st === 'PAUSED' ||
                      st === 'BLOCKED_QUOTA' ||
                      st === 'RETRYABLE') && (
                      <button
                        type="button"
                        onClick={async () => {
                          try {
                            await cancelJob(job.id);
                            await fetchQueue();
                          } catch (err) {
                            toastStore.push({
                              level: 'error',
                              title: isZh ? '取消任务失败' : 'Cancel failed',
                              detail: err instanceof ApiClientError ? err.message : undefined,
                            });
                          }
                        }}
                        className="lab-btn lab-btn-ghost lab-btn-sm"
                      >
                        <XCircle className="w-3.5 h-3.5" />
                        <span>{isZh ? '取消' : 'Cancel'}</span>
                      </button>
                    )}

                    <button
                      type="button"
                      onClick={() => setDeleteTarget(job)}
                      aria-label={isZh ? '删除任务' : 'Delete job'}
                      className="lab-btn lab-btn-ghost lab-btn-sm text-sig-danger"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Create Batch Job Modal (Full Hyperparameters) */}
      <Modal
        open={createOpen}
        onClose={() => !submitting && setCreateOpen(false)}
        title={isZh ? '新建批处理任务（全超参透传）' : 'Create Batch Job (Full Hyperparams)'}
        maxWidthClass="max-w-xl"
        testId="create-job-modal"
        footer={
          <>
            <button
              type="button"
              data-cancel-focus="true"
              onClick={() => setCreateOpen(false)}
              disabled={submitting}
              className="lab-btn lab-btn-secondary"
            >
              {isZh ? '取消' : 'Cancel'}
            </button>
            <button
              type="submit"
              form="create-job-form"
              disabled={submitting}
              data-testid="create-job-submit"
              className="lab-btn lab-btn-primary"
            >
              {submitting ? (isZh ? '正在入队...' : 'Enqueueing...') : isZh ? '加入队列 (0 CU)' : 'Enqueue Job (0 CU)'}
            </button>
          </>
        }
      >
        <form id="create-job-form" onSubmit={handleCreateJob} className="space-y-3 text-xs">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label className="space-y-1">
              <span className="text-lab-secondary">{isZh ? '任务名称' : 'Job Name'}</span>
              <input
                type="text"
                value={jobName}
                onChange={(e) => setJobName(e.target.value)}
                placeholder="qwen2.5-7b-qlora"
                className="lab-input"
              />
            </label>
            <label className="space-y-1">
              <span className="text-lab-secondary">{isZh ? '任务类型' : 'Job Type'}</span>
              <select
                value={jobType}
                onChange={(e) => setJobType(e.target.value as JobType)}
                className="lab-select"
              >
                <option value="lora_finetune">LoRA / QLoRA Fine-Tune</option>
                <option value="comfy_batch">ComfyUI Batch</option>
                <option value="hf_download">HuggingFace Prefetch</option>
                <option value="custom_python">Custom Python</option>
              </select>
            </label>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <label className="space-y-1">
              <span className="text-lab-secondary">{isZh ? '偏好显卡' : 'Preferred GPU'}</span>
              <select
                value={accPref}
                onChange={(e) => setAccPref(e.target.value as AcceleratorId)}
                className="lab-select"
              >
                {overview.accelerators.map((g) => (
                  <option key={g.id} value={g.id}>
                    {g.id} ({g.usable_vram_gib ?? g.vram_gb} GiB)
                  </option>
                ))}
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-lab-secondary">{isZh ? '预估 CU（留空待估算）' : 'Est. CU (blank = TBD)'}</span>
              <input
                type="number"
                min={0}
                step={0.01}
                placeholder={isZh ? '待估算' : 'TBD'}
                value={estCu === null ? '' : estCu}
                onChange={(e) => {
                  const v = e.target.value.trim();
                  setEstCu(v === '' ? null : Number(v));
                }}
                className="lab-input tabular-nums"
              />
            </label>

            <label className="space-y-1">
              <span className="text-lab-secondary">{isZh ? '绑定数据集快照' : 'Dataset Snapshot'}</span>
              <select
                value={selectedDsId}
                onChange={(e) => setSelectedDsId(e.target.value)}
                className="lab-select"
              >
                <option value="">{isZh ? '不绑定' : 'None'}</option>
                {datasets.map((ds) => (
                  <option key={ds.id} value={ds.id}>
                    {ds.name} ({ds.row_count} rows)
                  </option>
                ))}
              </select>
            </label>
          </div>

          {jobType === 'lora_finetune' && (
            <div className="lab-elevated p-3 space-y-3">
              <label className="block space-y-1">
                <span className="text-lab-secondary">{isZh ? '基座模型 ID' : 'Base Model ID'}</span>
                <input
                  type="text"
                  value={modelId}
                  onChange={(e) => setModelId(e.target.value)}
                  className="lab-input lab-mono"
                />
              </label>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                <label className="space-y-1">
                  <span className="text-lab-secondary">Rank (r)</span>
                  <input
                    type="number"
                    min={1}
                    max={512}
                    value={loraRank}
                    onChange={(e) => setLoraRank(Number(e.target.value))}
                    className="lab-input tabular-nums"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-lab-secondary">Alpha (α)</span>
                  <input
                    type="number"
                    min={1}
                    max={1024}
                    value={loraAlpha}
                    onChange={(e) => setLoraAlpha(Number(e.target.value))}
                    className="lab-input tabular-nums"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-lab-secondary">SeqLen</span>
                  <input
                    type="number"
                    min={128}
                    max={65536}
                    step={128}
                    value={seqLen}
                    onChange={(e) => setSeqLen(Number(e.target.value))}
                    className="lab-input tabular-nums"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-lab-secondary">Batch Size</span>
                  <input
                    type="number"
                    min={1}
                    max={128}
                    value={batchSize}
                    onChange={(e) => setBatchSize(Number(e.target.value))}
                    className="lab-input tabular-nums"
                  />
                </label>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 items-center">
                <label className="space-y-1">
                  <span className="text-lab-secondary">{isZh ? '量化精度' : 'Quantization'}</span>
                  <select
                    value={quant}
                    onChange={(e) => setQuant(e.target.value as QuantMethod)}
                    className="lab-select"
                  >
                    <option value="nf4">NF4 (QLoRA)</option>
                    <option value="int8">INT8</option>
                    <option value="bf16">BF16</option>
                    <option value="fp16">FP16</option>
                    <option value="fp32">FP32</option>
                  </select>
                </label>
                <label className="flex items-center gap-2 pt-4 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={rsLora}
                    onChange={(e) => setRsLora(e.target.checked)}
                    className="lab-checkbox"
                  />
                  <span>{isZh ? '启用 rsLoRA (α / √r)' : 'Enable rsLoRA (α / √r)'}</span>
                </label>
              </div>

              <div className="space-y-1">
                <span className="text-lab-secondary">
                  {isZh ? '注入目标投影层 (target_modules)' : 'Target Modules'}
                </span>
                <div className="flex flex-wrap gap-1.5">
                  {ALL_MODULES.map((mod) => {
                    const active = targetModules.includes(mod);
                    return (
                      <button
                        key={mod}
                        type="button"
                        onClick={() => toggleModule(mod)}
                        className={`lab-badge lab-mono cursor-pointer ${
                          active ? 'lab-badge-notice' : 'lab-badge-neutral'
                        }`}
                      >
                        {mod}
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          )}

          {jobType === 'comfy_batch' && (
            <label className="block space-y-1">
              <span className="text-lab-secondary">ComfyUI Workflow JSON / Path</span>
              <textarea
                rows={4}
                value={comfyWorkflow}
                onChange={(e) => setComfyWorkflow(e.target.value)}
                className="lab-textarea lab-mono"
              />
            </label>
          )}

          {jobType === 'hf_download' && (
            <label className="block space-y-1">
              <span className="text-lab-secondary">HuggingFace Repo ID</span>
              <input
                type="text"
                value={repoId}
                onChange={(e) => setRepoId(e.target.value)}
                placeholder="Qwen/Qwen2.5-7B-Instruct"
                className="lab-input lab-mono"
              />
            </label>
          )}

          {jobType === 'custom_python' && (
            <label className="block space-y-1">
              <span className="text-lab-secondary">Python Script</span>
              <textarea
                rows={4}
                value={customScript}
                onChange={(e) => setCustomScript(e.target.value)}
                className="lab-textarea lab-mono"
              />
            </label>
          )}

          {formErr && (
            <div role="alert" className="lab-alert lab-alert-danger">
              {formErr}
            </div>
          )}
        </form>
      </Modal>

      {/* Delete Job Confirmation Modal */}
      <Modal
        open={Boolean(deleteTarget)}
        onClose={() => setDeleteTarget(null)}
        title={isZh ? '确认删除批处理任务' : 'Confirm Job Deletion'}
        footer={
          <>
            <button
              type="button"
              data-cancel-focus="true"
              onClick={() => setDeleteTarget(null)}
              className="lab-btn lab-btn-secondary"
            >
              {isZh ? '取消' : 'Cancel'}
            </button>
            <button
              type="button"
              onClick={async () => {
                if (!deleteTarget) return;
                await deleteJob(deleteTarget.id);
                setDeleteTarget(null);
                await fetchQueue();
              }}
              className="lab-btn lab-btn-danger"
            >
              {isZh ? '确认删除' : 'Delete'}
            </button>
          </>
        }
      >
        <p className="text-xs text-lab-secondary">
          {deleteTarget
            ? isZh
              ? `确定删除任务「${deleteTarget.name}」吗？该操作不可撤销。`
              : `Permanently delete job "${deleteTarget.name}"? This cannot be undone.`
            : ''}
        </p>
      </Modal>
    </div>
  );
};

export default QueueView;
