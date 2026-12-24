import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  CheckCircle2,
  FileText,
  Pause,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Trash2,
  XCircle,
} from 'lucide-react';
import { api } from '../api';
import { Modal } from '../components/Modal';
import type { TranslationDict } from '../i18n';
import { CANONICAL_GPUS, formatCu } from '../math';
import type {
  AcceleratorId,
  BatchJob,
  DatasetItem,
  JobType,
  OverviewState,
} from '../types';

interface QueueViewProps {
  state: OverviewState;
  canAllocateGpu?: boolean;
  t: TranslationDict;
  onRequestStartWorkerGpu?: (gpu: AcceleratorId) => void;
  onQueueChanged: () => void;
  onToastSuccess: (msg: string) => void;
  onToastError: (title: string, detail?: string) => void;
}

const DEFAULT_COMFY_API_PROMPT = JSON.stringify({
  '1': {
    class_type: 'CheckpointLoaderSimple',
    inputs: { ckpt_name: 'sd_xl_base_1.0.safetensors' },
  },
  '2': {
    class_type: 'CLIPTextEncode',
    inputs: { text: 'precision telemetry cockpit, crisp studio lighting', clip: ['1', 1] },
  },
  '3': {
    class_type: 'CLIPTextEncode',
    inputs: { text: 'blurry, low quality, artifacts', clip: ['1', 1] },
  },
  '4': {
    class_type: 'EmptyLatentImage',
    inputs: { width: 1024, height: 1024, batch_size: 1 },
  },
  '5': {
    class_type: 'KSampler',
    inputs: {
      seed: 42,
      steps: 24,
      cfg: 7.0,
      sampler_name: 'euler',
      scheduler: 'normal',
      denoise: 1.0,
      model: ['1', 0],
      positive: ['2', 0],
      negative: ['3', 0],
      latent_image: ['4', 0],
    },
  },
  '6': {
    class_type: 'VAEDecode',
    inputs: { samples: ['5', 0], vae: ['1', 2] },
  },
  '7': {
    class_type: 'SaveImage',
    inputs: { filename_prefix: 'colab_juicer', images: ['6', 0] },
  },
});

type ComfyDataType =
  | 'MODEL'
  | 'CLIP'
  | 'CLIP_VISION'
  | 'VAE'
  | 'CONDITIONING'
  | 'LATENT'
  | 'IMAGE'
  | 'VIDEO'
  | 'MASK'
  | 'AUDIO'
  | 'CONTROL_NET'
  | 'UPSCALE_MODEL'
  | 'FLOAT';

const KNOWN_COMFY_NODE_OUTPUTS: Record<string, readonly ComfyDataType[]> = {
  CheckpointLoaderSimple: ['MODEL', 'CLIP', 'VAE'],
  CheckpointLoader: ['MODEL', 'CLIP', 'VAE'],
  unCLIPCheckpointLoader: ['MODEL', 'CLIP', 'VAE', 'CLIP_VISION'],
  UNETLoader: ['MODEL'],
  DiffusionModelLoader: ['MODEL'],
  CLIPLoader: ['CLIP'],
  DualCLIPLoader: ['CLIP'],
  TripleCLIPLoader: ['CLIP'],
  VAELoader: ['VAE'],
  ControlNetLoader: ['CONTROL_NET'],
  UpscaleModelLoader: ['UPSCALE_MODEL'],
  LoraLoader: ['MODEL', 'CLIP'],
  LoraLoaderModelOnly: ['MODEL'],
  CLIPTextEncode: ['CONDITIONING'],
  CLIPSetLastLayer: ['CLIP'],
  ConditioningCombine: ['CONDITIONING'],
  ConditioningConcat: ['CONDITIONING'],
  ConditioningAverage: ['CONDITIONING'],
  ConditioningZeroOut: ['CONDITIONING'],
  ConditioningSetArea: ['CONDITIONING'],
  ConditioningSetMask: ['CONDITIONING'],
  ControlNetApply: ['CONDITIONING'],
  ControlNetApplyAdvanced: ['CONDITIONING', 'CONDITIONING'],
  EmptyLatentImage: ['LATENT'],
  EmptySD3LatentImage: ['LATENT'],
  EmptyHunyuanLatentVideo: ['LATENT'],
  LatentUpscale: ['LATENT'],
  LatentUpscaleBy: ['LATENT'],
  LatentComposite: ['LATENT'],
  SetLatentNoiseMask: ['LATENT'],
  KSampler: ['LATENT'],
  KSamplerAdvanced: ['LATENT'],
  SamplerCustom: ['LATENT', 'LATENT'],
  SamplerCustomAdvanced: ['LATENT', 'LATENT'],
  VAEDecode: ['IMAGE'],
  VAEDecodeTiled: ['IMAGE'],
  VAEEncode: ['LATENT'],
  VAEEncodeTiled: ['LATENT'],
  VAEEncodeForInpaint: ['LATENT'],
  LoadImage: ['IMAGE', 'MASK'],
  LoadImageMask: ['MASK'],
  ImageScale: ['IMAGE'],
  ImageScaleBy: ['IMAGE'],
  ImageUpscaleWithModel: ['IMAGE'],
  ImageInvert: ['IMAGE'],
  ImageBatch: ['IMAGE'],
  ImagePadForOutpaint: ['IMAGE'],
  CreateVideo: ['VIDEO'],
  LoadVideo: ['VIDEO'],
  GetVideoComponents: ['IMAGE', 'AUDIO', 'FLOAT'],
  PreviewImage: [],
  SaveImage: [],
  SaveAnimatedWEBP: [],
  SaveAnimatedPNG: [],
  SaveVideo: [],
  SaveWEBM: [],
  VHS_VideoCombine: [],
  SaveLatent: [],
  SaveAudio: [],
};

const KNOWN_COMFY_INPUT_TYPES: Record<string, Readonly<Record<string, ComfyDataType>>> = {
  CLIPTextEncode: { clip: 'CLIP' },
  CLIPSetLastLayer: { clip: 'CLIP' },
  LoraLoader: { model: 'MODEL', clip: 'CLIP' },
  LoraLoaderModelOnly: { model: 'MODEL' },
  ConditioningCombine: { conditioning_1: 'CONDITIONING', conditioning_2: 'CONDITIONING' },
  ConditioningConcat: { conditioning_to: 'CONDITIONING', conditioning_from: 'CONDITIONING' },
  ConditioningAverage: { conditioning_to: 'CONDITIONING', conditioning_from: 'CONDITIONING' },
  ConditioningZeroOut: { conditioning: 'CONDITIONING' },
  ConditioningSetArea: { conditioning: 'CONDITIONING' },
  ConditioningSetMask: { conditioning: 'CONDITIONING', mask: 'MASK' },
  ControlNetApply: { conditioning: 'CONDITIONING', control_net: 'CONTROL_NET', image: 'IMAGE' },
  ControlNetApplyAdvanced: {
    positive: 'CONDITIONING',
    negative: 'CONDITIONING',
    control_net: 'CONTROL_NET',
    image: 'IMAGE',
    vae: 'VAE',
  },
  KSampler: {
    model: 'MODEL',
    positive: 'CONDITIONING',
    negative: 'CONDITIONING',
    latent_image: 'LATENT',
  },
  KSamplerAdvanced: {
    model: 'MODEL',
    positive: 'CONDITIONING',
    negative: 'CONDITIONING',
    latent_image: 'LATENT',
  },
  VAEDecode: { samples: 'LATENT', vae: 'VAE' },
  VAEDecodeTiled: { samples: 'LATENT', vae: 'VAE' },
  VAEEncode: { pixels: 'IMAGE', vae: 'VAE' },
  VAEEncodeTiled: { pixels: 'IMAGE', vae: 'VAE' },
  VAEEncodeForInpaint: { pixels: 'IMAGE', vae: 'VAE', mask: 'MASK' },
  LatentUpscale: { samples: 'LATENT' },
  LatentUpscaleBy: { samples: 'LATENT' },
  LatentComposite: { samples_to: 'LATENT', samples_from: 'LATENT' },
  SetLatentNoiseMask: { samples: 'LATENT', mask: 'MASK' },
  ImageScale: { image: 'IMAGE' },
  ImageScaleBy: { image: 'IMAGE' },
  ImageUpscaleWithModel: { upscale_model: 'UPSCALE_MODEL', image: 'IMAGE' },
  ImageInvert: { image: 'IMAGE' },
  ImageBatch: { image1: 'IMAGE', image2: 'IMAGE' },
  ImagePadForOutpaint: { image: 'IMAGE' },
  CreateVideo: { images: 'IMAGE', audio: 'AUDIO' },
  GetVideoComponents: { video: 'VIDEO' },
  SaveImage: { images: 'IMAGE' },
  PreviewImage: { images: 'IMAGE' },
  SaveAnimatedWEBP: { images: 'IMAGE' },
  SaveAnimatedPNG: { images: 'IMAGE' },
  SaveVideo: { video: 'VIDEO' },
  SaveWEBM: { images: 'IMAGE' },
  VHS_VideoCombine: { images: 'IMAGE', audio: 'AUDIO' },
  SaveLatent: { samples: 'LATENT' },
  SaveAudio: { audio: 'AUDIO' },
};

// P1-14, NEW-13 & NEW-14: Mandatory link inputs matching pinned ComfyUI nodes.py & comfy_extras/nodes_video.py
const KNOWN_COMFY_REQUIRED_LINK_INPUTS: Readonly<Record<string, readonly string[]>> = {
  CLIPTextEncode: ['clip'],
  CLIPSetLastLayer: ['clip'],
  LoraLoader: ['model', 'clip'],
  LoraLoaderModelOnly: ['model'],
  ConditioningCombine: ['conditioning_1', 'conditioning_2'],
  ConditioningConcat: ['conditioning_to', 'conditioning_from'],
  ConditioningAverage: ['conditioning_to', 'conditioning_from'],
  ConditioningZeroOut: ['conditioning'],
  ConditioningSetArea: ['conditioning'],
  ConditioningSetMask: ['conditioning', 'mask'],
  ControlNetApply: ['conditioning', 'control_net', 'image'],
  ControlNetApplyAdvanced: ['positive', 'negative', 'control_net', 'image'],
  KSampler: ['model', 'positive', 'negative', 'latent_image'],
  KSamplerAdvanced: ['model', 'positive', 'negative', 'latent_image'],
  VAEDecode: ['samples', 'vae'],
  VAEDecodeTiled: ['samples', 'vae'],
  VAEEncode: ['pixels', 'vae'],
  VAEEncodeTiled: ['pixels', 'vae'],
  VAEEncodeForInpaint: ['pixels', 'vae', 'mask'],
  LatentUpscale: ['samples'],
  LatentUpscaleBy: ['samples'],
  LatentComposite: ['samples_to', 'samples_from'],
  SetLatentNoiseMask: ['samples', 'mask'],
  ImageScale: ['image'],
  ImageScaleBy: ['image'],
  ImageUpscaleWithModel: ['upscale_model', 'image'],
  ImageInvert: ['image'],
  ImageBatch: ['image1', 'image2'],
  ImagePadForOutpaint: ['image'],
  CreateVideo: ['images'],
  GetVideoComponents: ['video'],
  PreviewImage: ['images'],
  SaveImage: ['images'],
  SaveAnimatedWEBP: ['images'],
  SaveAnimatedPNG: ['images'],
  SaveVideo: ['video'],
  SaveWEBM: ['images'],
  VHS_VideoCombine: ['images'],
  SaveLatent: ['samples'],
  SaveAudio: ['audio'],
};

// P1-14: Exact durable output classes matching `backend/colab_easy2use/services/scheduler.py:113-134`
// (PreviewImage and intermediate nodes like ConditioningCombine are NEVER treated as durable batch outputs!)
const DURABLE_COMFY_SAVE_CLASSES: ReadonlySet<string> = new Set([
  'SaveImage',
  'SaveLatent',
  'SaveAnimatedWEBP',
  'SaveAnimatedPNG',
  'SaveVideo',
  'SaveWEBM',
  'VHS_VideoCombine',
  'SaveAudio',
]);

function inferUnknownNodeMediaType(classType: string): ComfyDataType | null {
  if (/(EmptyLatent|LatentUpscale|KSampler|VAEEncode)/i.test(classType)) return 'LATENT';
  if (/CLIPTextEncode|Conditioning/i.test(classType)) return 'CONDITIONING';
  if (/VAELoader/i.test(classType)) return 'VAE';
  if (/CLIPLoader/i.test(classType)) return 'CLIP';
  if (/UNETLoader/i.test(classType)) return 'MODEL';
  if (/(CreateVideo|LoadVideo)/i.test(classType)) return 'VIDEO';
  if (/(LoadAudio|EmptyAudio)/i.test(classType)) return 'AUDIO';
  if (/VAEDecode|LoadImage|ImageScale/i.test(classType)) return 'IMAGE';
  return null;
}

function isValidComfyNodeLink(
  val: unknown,
  selfId: string,
  nodeIds: ReadonlySet<string>
): val is [string, number] {
  return (
    Array.isArray(val) &&
    val.length === 2 &&
    typeof val[0] === 'string' &&
    val[0] !== selfId &&
    nodeIds.has(val[0]) &&
    typeof val[1] === 'number' &&
    Number.isInteger(val[1]) &&
    val[1] >= 0
  );
}

function isCompatibleComfyEdge(
  sourceClassType: string,
  slotIdx: number,
  consumerClassType: string,
  inputKey: string
): boolean {
  const knownOutputs = KNOWN_COMFY_NODE_OUTPUTS[sourceClassType];
  let producedType: ComfyDataType | null = null;
  if (knownOutputs !== undefined) {
    if (slotIdx >= knownOutputs.length) {
      return false;
    }
    producedType = knownOutputs[slotIdx] ?? null;
  } else {
    if (slotIdx >= 16) return false;
    producedType = inferUnknownNodeMediaType(sourceClassType);
  }

  const expectedType =
    KNOWN_COMFY_INPUT_TYPES[consumerClassType]?.[inputKey] ??
    (inputKey === 'video'
      ? 'VIDEO'
      : inputKey === 'images' || inputKey === 'image' || inputKey === 'pixels'
        ? 'IMAGE'
        : inputKey === 'samples' || inputKey === 'latent_image'
          ? 'LATENT'
          : inputKey === 'audio'
            ? 'AUDIO'
            : inputKey === 'vae'
              ? 'VAE'
              : inputKey === 'clip'
                ? 'CLIP'
                : inputKey === 'model'
                  ? 'MODEL'
                  : inputKey === 'mask'
                    ? 'MASK'
                    : inputKey === 'control_net'
                      ? 'CONTROL_NET'
                      : inputKey === 'upscale_model'
                        ? 'UPSCALE_MODEL'
                        : inputKey === 'conditioning' ||
                            inputKey.startsWith('conditioning_') ||
                            inputKey === 'positive' ||
                            inputKey === 'negative'
                          ? 'CONDITIONING'
                          : null);

  if (producedType !== null && expectedType !== null && producedType !== expectedType) {
    return false;
  }
  return true;
}

function isExecutableComfyApiWorkflow(raw: unknown): raw is Record<string, unknown> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return false;
  }
  const entries = Object.entries(raw as Record<string, unknown>);
  if (entries.length === 0) return false;

  const nodeIds = new Set<string>(entries.map(([id]) => id));
  const classTypeById = new Map<string, string>();

  for (const [nodeId, nodeVal] of entries) {
    if (!nodeVal || typeof nodeVal !== 'object' || Array.isArray(nodeVal)) {
      return false;
    }
    const node = nodeVal as Record<string, unknown>;
    const classType = node.class_type;
    const inputs = node.inputs;
    if (typeof classType !== 'string' || !classType.trim()) {
      return false;
    }
    if (!inputs || typeof inputs !== 'object' || Array.isArray(inputs)) {
      return false;
    }
    classTypeById.set(nodeId, classType.trim());
  }

  const adjacency = new Map<string, string[]>();
  let hasDurableSaveOutputNode = false;

  for (const [nodeId, nodeVal] of entries) {
    const node = nodeVal as Record<string, unknown>;
    const ct = classTypeById.get(nodeId)!;
    const inputMap = node.inputs as Record<string, unknown>;
    const deps: string[] = [];

    const knownTypedInputs = KNOWN_COMFY_INPUT_TYPES[ct];
    const requiredLinks = KNOWN_COMFY_REQUIRED_LINK_INPUTS[ct];
    if (requiredLinks) {
      for (const reqKey of requiredLinks) {
        if (!isValidComfyNodeLink(inputMap[reqKey], nodeId, nodeIds)) {
          return false;
        }
      }
    }

    for (const [inputKey, inputVal] of Object.entries(inputMap)) {
      // Any known typed media input slot MUST be a valid [sourceId, slotIdx] node link, never a literal primitive!
      if (knownTypedInputs && knownTypedInputs[inputKey] !== undefined && !Array.isArray(inputVal)) {
        return false;
      }
      if (Array.isArray(inputVal)) {
        if (!isValidComfyNodeLink(inputVal, nodeId, nodeIds)) {
          return false;
        }
        const [srcId, slotIdx] = inputVal;
        const srcClass = classTypeById.get(srcId)!;
        if (!isCompatibleComfyEdge(srcClass, slotIdx, ct, inputKey)) {
          return false;
        }
        deps.push(srcId);
      }
    }
    adjacency.set(nodeId, deps);

    // P1-14 & NEW-14: Require at least one genuine durable Save node matching backend scheduler & ComfyUI SaveVideo VIDEO schema
    if (ct !== 'PreviewImage' && (DURABLE_COMFY_SAVE_CLASSES.has(ct) || ct.startsWith('Save'))) {
      if (deps.length === 0) {
        return false;
      }
      hasDurableSaveOutputNode = true;
    }
  }

  if (!hasDurableSaveOutputNode) return false;

  // Verify DAG cycle freedom
  const visitState = new Map<string, 0 | 1 | 2>();
  const hasCycle = (id: string): boolean => {
    const st = visitState.get(id) ?? 0;
    if (st === 1) return true;
    if (st === 2) return false;
    visitState.set(id, 1);
    for (const dep of adjacency.get(id) ?? []) {
      if (hasCycle(dep)) return true;
    }
    visitState.set(id, 2);
    return false;
  };
  for (const id of nodeIds) {
    if (hasCycle(id)) return false;
  }

  return true;
}

const DEFAULT_TARGET_BY_TYPE: Record<JobType, string> = {
  lora_finetune: 'Qwen/Qwen2.5-7B-Instruct',
  hf_download: 'Qwen/Qwen2.5-7B-Instruct',
  custom_python: 'import torch; print("CUDA available:", torch.cuda.is_available())',
  comfy_batch: DEFAULT_COMFY_API_PROMPT,
};

export const QueueView: React.FC<QueueViewProps> = ({
  state,
  canAllocateGpu = false,
  t,
  onRequestStartWorkerGpu,
  onQueueChanged,
  onToastSuccess,
  onToastError,
}) => {
  const [jobs, setJobs] = useState<BatchJob[]>([]);
  const [jobsLoading, setJobsLoading] = useState<boolean>(true);
  const [jobsLoadError, setJobsLoadError] = useState<string | null>(null);
  const [paused, setPaused] = useState<boolean>(state.queue.paused);
  const [autoStopOnDrain, setAutoStopOnDrain] = useState<boolean>(state.queue.auto_stop_on_drain);
  const [estimatedTotalCu, setEstimatedTotalCu] = useState<number>(0);
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [datasetsLoading, setDatasetsLoading] = useState<boolean>(true);
  const [datasetsError, setDatasetsError] = useState<string | null>(null);

  // Create Job Modal state
  const [createOpen, setCreateOpen] = useState(false);
  const [jobName, setJobName] = useState('');
  const [jobType, setJobType] = useState<JobType>('lora_finetune');
  const [accelPref, setAccelPref] = useState<AcceleratorId>('L4');
  const [datasetId, setDatasetId] = useState<string>('');
  const [maxRetries, setMaxRetries] = useState<number>(2);
  const [estCu, setEstCu] = useState<number>(1.6);
  const [paramText, setParamText] = useState<string>(DEFAULT_TARGET_BY_TYPE.lora_finetune);
  const [formError, setFormError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  // Cancel-first delete job confirmation modal
  const [pendingDeleteJob, setPendingDeleteJob] = useState<BatchJob | null>(null);
  const [deletingBusy, setDeletingBusy] = useState(false);

  // Live-updating job logs modal
  const [selectedLogJobId, setSelectedLogJobId] = useState<string | null>(null);
  const selectedLogJob = useMemo(
    () => (selectedLogJobId ? jobs.find((j) => j.id === selectedLogJobId) ?? null : null),
    [jobs, selectedLogJobId]
  );

  const loadJobs = useCallback(async () => {
    try {
      const res = await api.getJobs();
      setJobs(res.items);
      setPaused(res.paused);
      setAutoStopOnDrain(res.auto_stop_on_drain);
      setEstimatedTotalCu(res.estimated_total_cu);
      setJobsLoadError(null);
    } catch (err) {
      setJobsLoadError(err instanceof Error ? err.message : t.queueLoadError);
    } finally {
      setJobsLoading(false);
    }
  }, [t.queueLoadError]);

  const loadDatasets = useCallback(async () => {
    setDatasetsLoading(true);
    try {
      const items = await api.getDatasets();
      setDatasets(items);
      setDatasetsError(null);
    } catch (err) {
      setDatasetsError(err instanceof Error ? err.message : t.queueDatasetLoadErr);
    } finally {
      setDatasetsLoading(false);
    }
  }, [t.queueDatasetLoadErr]);

  useEffect(() => {
    void loadJobs();
    void loadDatasets();
    const timer = window.setInterval(() => {
      void loadJobs();
    }, 2500);
    return () => window.clearInterval(timer);
  }, [loadJobs, loadDatasets]);

  const orderedJobs = useMemo(() => {
    const rankGroup = (status: string): number => {
      if (status === 'RUNNING') return 0;
      if (status === 'QUEUED' || status === 'WAITING_GPU') return 1;
      if (status === 'PAUSED') return 2;
      return 3;
    };
    return [...jobs].sort((a, b) => {
      const ga = rankGroup(a.status);
      const gb = rankGroup(b.status);
      if (ga !== gb) return ga - gb;
      if (ga === 1 || ga === 2) {
        if (b.priority !== a.priority) return b.priority - a.priority;
        return String(a.created_at).localeCompare(String(b.created_at));
      }
      return String(b.created_at).localeCompare(String(a.created_at));
    });
  }, [jobs]);

  const handleToggleAutoStop = async () => {
    const next = !autoStopOnDrain;
    setAutoStopOnDrain(next);
    try {
      await api.controlQueue('toggle_auto_stop', next);
      onQueueChanged();
    } catch (err) {
      setAutoStopOnDrain(!next);
      onToastError(t.autoStopDrainTitle, err instanceof Error ? err.message : undefined);
    }
  };

  const handleTogglePause = async () => {
    const action = paused ? 'resume' : 'pause';
    setPaused(!paused);
    try {
      await api.controlQueue(action);
      await loadJobs();
      onQueueChanged();
    } catch (err) {
      setPaused(paused);
      onToastError(t.queueTitle, err instanceof Error ? err.message : undefined);
    }
  };

  const buildDiscriminatedPayload = (
    jt: JobType,
    target: string
  ): { payload: Record<string, unknown> | null; errorMsg?: string } => {
    const clean = target.trim();
    if (!clean) {
      return { payload: null, errorMsg: t.createJobPayloadRequiredErr };
    }
    if (jt === 'hf_download') {
      return { payload: { repo_id: clean } };
    }
    if (jt === 'custom_python') {
      return { payload: { script: clean } };
    }
    if (jt === 'lora_finetune') {
      return { payload: { model: clean, lora_rank: 16 } };
    }
    // comfy_batch: must be an executable ComfyUI API JSON node graph {...} (with Save/Preview/Output node) OR an explicit remote .json file path
    if (clean.startsWith('{')) {
      try {
        const parsed = JSON.parse(clean) as unknown;
        if (isExecutableComfyApiWorkflow(parsed)) {
          return { payload: { workflow: parsed } };
        }
      } catch {
        return { payload: null, errorMsg: t.createJobComfyInvalidErr };
      }
      return { payload: null, errorMsg: t.createJobComfyInvalidErr };
    }
    if (clean.startsWith('/') && clean.toLowerCase().endsWith('.json')) {
      return { payload: { workflow_path: clean } };
    }
    return { payload: null, errorMsg: t.createJobComfyInvalidErr };
  };

  const handleCreateJob = async (e: React.FormEvent) => {
    e.preventDefault();
    const { payload, errorMsg } = buildDiscriminatedPayload(jobType, paramText);
    if (!payload) {
      setFormError(errorMsg ?? t.createJobPayloadRequiredErr);
      return;
    }
    const cleanName = jobName.trim() || `${jobType}-${Date.now().toString().slice(-4)}`;
    setFormError(null);
    setSubmitting(true);
    try {
      await api.createJob({
        name: cleanName,
        job_type: jobType,
        accelerator_pref: accelPref,
        dataset_id: datasetId || null,
        priority: 50,
        max_retries: Math.min(5, Math.max(0, maxRetries)),
        estimated_cu: Math.max(0.1, estCu),
        payload,
      });
      setCreateOpen(false);
      setJobName('');
      onToastSuccess(t.toastJobCreated);
      await loadJobs();
      onQueueChanged();
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to create job';
      setFormError(msg);
      onToastError(t.createJobModalTitle, msg);
    } finally {
      setSubmitting(false);
    }
  };

  const handlePriorityShift = async (job: BatchJob, delta: number) => {
    const nextPriority = Math.min(1000, Math.max(0, job.priority + delta));
    try {
      await api.updateJob(job.id, { priority: nextPriority });
      await loadJobs();
    } catch (err) {
      onToastError(t.jobPriorityLabel, err instanceof Error ? err.message : undefined);
    }
  };

  const handleCancelJob = async (jobId: string) => {
    try {
      await api.cancelJob(jobId);
      await loadJobs();
      onQueueChanged();
    } catch (err) {
      onToastError(t.jobCancelBtn, err instanceof Error ? err.message : undefined);
    }
  };

  const handleRetryJob = async (jobId: string) => {
    try {
      await api.retryJob(jobId);
      await loadJobs();
      onQueueChanged();
    } catch (err) {
      onToastError(t.jobRetryBtn, err instanceof Error ? err.message : undefined);
    }
  };

  const handleConfirmDeleteJob = async () => {
    if (!pendingDeleteJob || deletingBusy) return;
    const targetId = pendingDeleteJob.id;
    setDeletingBusy(true);
    try {
      await api.deleteJob(targetId);
      if (selectedLogJobId === targetId) {
        setSelectedLogJobId(null);
      }
      setPendingDeleteJob(null);
      onToastSuccess(t.toastJobDeleted);
      await loadJobs();
      onQueueChanged();
    } catch (err) {
      onToastError(t.jobDeleteBtn, err instanceof Error ? err.message : undefined);
    } finally {
      setDeletingBusy(false);
    }
  };

  const pendingCount = jobs.filter(
    (j) => j.status === 'QUEUED' || j.status === 'WAITING_GPU' || j.status === 'PAUSED'
  ).length;
  const runningCount = jobs.filter((j) => j.status === 'RUNNING').length;

  const activeSession =
    state.active_session && state.active_session.status.toUpperCase() !== 'STOPPED'
      ? state.active_session
      : null;

  const preferredWorkerGpu = useMemo<AcceleratorId>(() => {
    const firstPending = orderedJobs.find(
      (j) => j.status === 'QUEUED' || j.status === 'WAITING_GPU'
    );
    const pref = firstPending?.accelerator_pref?.toUpperCase();
    const matched = CANONICAL_GPUS.find((g) => g.id === pref);
    return matched ? matched.id : 'L4';
  }, [orderedJobs]);

  const jobTypeLabel = (jt: JobType) => {
    switch (jt) {
      case 'lora_finetune':
        return t.jobTypeLora;
      case 'comfy_batch':
        return t.jobTypeComfy;
      case 'hf_download':
        return t.jobTypeHf;
      default:
        return t.jobTypePython;
    }
  };

  const payloadFieldLabel = (jt: JobType) => {
    switch (jt) {
      case 'lora_finetune':
        return t.createJobLoraModelLabel;
      case 'hf_download':
        return t.createJobHfRepoLabel;
      case 'custom_python':
        return t.createJobPythonScriptLabel;
      default:
        return t.createJobComfyWorkflowLabel;
    }
  };

  const statusBadgeClass = (st: string) => {
    switch (st) {
      case 'SUCCEEDED':
        return 'badge-emerald';
      case 'RUNNING':
      case 'WAITING_GPU':
        return 'badge-cyan';
      case 'FAILED':
        return 'badge-rose';
      case 'PAUSED':
      case 'QUEUED':
        return 'badge-amber';
      default:
        return 'lab-elevated text-lab-secondary';
    }
  };

  return (
    <div className="space-y-6" data-testid="queue-view">
      {/* Header + Create Button */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-xl sm:text-2xl font-bold text-lab-primary">{t.queueTitle}</h1>
          <p className="text-xs sm:text-sm text-lab-secondary mt-1">{t.queueDesc}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={handleTogglePause}
            data-testid="queue-pause-toggle"
            className="btn-surface min-h-11 px-3.5 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5"
          >
            {paused ? (
              <Play className="w-4 h-4 text-accent-emerald" />
            ) : (
              <Pause className="w-4 h-4 text-accent-amber" />
            )}
            <span>{paused ? t.queueResumeBtn : t.queuePauseBtn}</span>
          </button>

          <button
            type="button"
            data-testid="new-job-btn"
            onClick={() => {
              setFormError(null);
              setCreateOpen(true);
            }}
            className="btn-primary-cyan min-h-11 px-4 rounded-lg text-xs sm:text-sm inline-flex items-center gap-1.5"
          >
            <Plus className="w-4 h-4" />
            <span>{t.queueCreateJobBtn}</span>
          </button>
        </div>
      </div>

      {/* Summary KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="lab-surface rounded-xl p-4">
          <div className="text-xs text-lab-secondary">{t.queueKpiPending}</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-lab-primary mt-1">
            {jobsLoadError && jobs.length === 0 ? '—' : pendingCount}
          </div>
        </div>
        <div className="lab-surface rounded-xl p-4">
          <div className="text-xs text-lab-secondary">{t.queueKpiRunning}</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-accent-cyan mt-1">
            {jobsLoadError && jobs.length === 0 ? '—' : runningCount}
          </div>
        </div>
        <div className="lab-surface rounded-xl p-4">
          <div className="text-xs text-lab-secondary">{t.queueKpiEstCu}</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-lab-primary mt-1">
            {jobsLoadError && jobs.length === 0 ? '—' : formatCu(estimatedTotalCu)}{' '}
            <span className="text-xs font-normal">CU</span>
          </div>
        </div>
        <div className="lab-surface rounded-xl p-4">
          <div className="text-xs text-lab-secondary">{t.queueKpiStatus}</div>
          <div className="mt-1.5">
            <span
              className={`text-xs font-semibold px-2.5 py-1 rounded-full ${
                paused ? 'badge-amber' : 'badge-emerald'
              }`}
            >
              {paused ? t.queueStatusPaused : t.queueStatusActive}
            </span>
          </div>
        </div>
      </div>

      {/* P1-22: Explicit Batch Worker GPU Status & Cost-Preview Worker Launch Action */}
      {activeSession && !activeSession.allow_scheduler && (
        <div
          data-testid="queue-worker-protected-banner"
          className="badge-amber rounded-xl p-4 flex items-start gap-3 text-xs leading-relaxed"
        >
          <AlertTriangle className="w-5 h-5 shrink-0 mt-0.5" />
          <span>{t.queueWorkerProtectedNotice}</span>
        </div>
      )}

      {!activeSession && onRequestStartWorkerGpu && (
        <div
          data-testid="queue-no-worker-banner"
          className="lab-surface rounded-xl p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs"
        >
          <span className="text-lab-secondary leading-relaxed">{t.queueNoWorkerNotice}</span>
          <button
            type="button"
            disabled={!canAllocateGpu}
            onClick={() => onRequestStartWorkerGpu(preferredWorkerGpu)}
            data-testid="queue-launch-worker-gpu-btn"
            className="btn-surface min-h-11 px-3.5 rounded-lg text-xs font-semibold inline-flex items-center justify-center gap-1.5 shrink-0"
          >
            <Play className="w-3.5 h-3.5 text-accent-cyan" />
            <span>
              {t.queueLaunchWorkerBtn} ({preferredWorkerGpu})
            </span>
          </button>
        </div>
      )}

      {/* Prominent Auto-Stop GPU When Queue Drains Banner */}
      <section
        className="lab-surface rounded-xl p-4 sm:p-5 border-l-4 border-l-[#059669] flex flex-col sm:flex-row sm:items-center justify-between gap-4"
        data-testid="auto-stop-drain-banner"
      >
        <div className="flex items-start gap-3 min-w-0">
          <ShieldCheck className="w-6 h-6 text-accent-emerald shrink-0 mt-0.5" />
          <div className="min-w-0">
            <h2 className="text-sm sm:text-base font-bold text-lab-primary">
              {t.autoStopDrainTitle}
            </h2>
            <p className="text-xs text-lab-secondary mt-0.5">{t.autoStopDrainDesc}</p>
          </div>
        </div>

        <button
          type="button"
          role="switch"
          aria-checked={autoStopOnDrain}
          aria-label={t.autoStopDrainTitle}
          data-testid="auto-stop-drain-toggle"
          onClick={handleToggleAutoStop}
          className={`min-h-11 min-w-14 px-2 rounded-full inline-flex items-center transition-colors self-start sm:self-center shrink-0 ${
            autoStopOnDrain ? 'bg-[#34D399]/25 border border-[#059669]' : 'lab-elevated'
          }`}
        >
          <span
            className={`w-5 h-5 rounded-full transition-transform ${
              autoStopOnDrain ? 'translate-x-5 bg-[#10B981]' : 'translate-x-0 bg-[#94A3B8]'
            }`}
          />
        </button>
      </section>

      {/* Distinct Error / Loading / Empty / List states */}
      {jobsLoadError && (
        <div
          role="alert"
          className="badge-rose rounded-xl p-4 flex flex-wrap items-center justify-between gap-3 text-xs"
        >
          <div className="flex items-center gap-2 min-w-0">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span className="break-anywhere">{t.queueLoadError}</span>
          </div>
          <button
            type="button"
            onClick={() => void loadJobs()}
            className="btn-surface min-h-11 px-3 rounded-lg inline-flex items-center gap-1.5"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>{t.refreshBtn}</span>
          </button>
        </div>
      )}

      {jobsLoading && orderedJobs.length === 0 ? (
        <div className="lab-surface rounded-xl p-10 text-center text-xs text-lab-secondary">
          {t.queueLoadingText}
        </div>
      ) : !jobsLoadError && orderedJobs.length === 0 ? (
        <div className="lab-surface rounded-xl p-10 text-center space-y-3">
          <div className="text-base font-bold text-lab-primary">{t.queueEmptyTitle}</div>
          <p className="text-xs text-lab-secondary max-w-md mx-auto">{t.queueEmptyDesc}</p>
          <button
            type="button"
            onClick={() => setCreateOpen(true)}
            className="btn-primary-cyan min-h-11 px-4 rounded-lg text-xs inline-flex items-center gap-1.5"
          >
            <Plus className="w-4 h-4" />
            <span>{t.queueCreateJobBtn}</span>
          </button>
        </div>
      ) : (
        <div className="space-y-3" data-testid="jobs-list">
          {orderedJobs.map((job) => {
            const isPendingEditable =
              job.status === 'QUEUED' || job.status === 'WAITING_GPU' || job.status === 'PAUSED';
            const canCancel = isPendingEditable || job.status === 'RUNNING';
            const canRetry = job.status === 'FAILED' || job.status === 'CANCELLED';

            return (
              <article
                key={job.id}
                data-testid={`job-card-${job.id}`}
                className="lab-surface rounded-xl p-4 space-y-3 min-w-0"
              >
                <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
                  <div className="min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="text-sm sm:text-base font-bold text-lab-primary break-anywhere">
                        {job.name}
                      </h3>
                      <span
                        className={`text-[11px] font-mono font-semibold px-2.5 py-0.5 rounded-full ${statusBadgeClass(
                          job.status
                        )}`}
                      >
                        {job.status}
                      </span>
                      <span className="text-xs px-2 py-0.5 rounded lab-elevated text-lab-secondary">
                        {jobTypeLabel(job.job_type)}
                      </span>
                      <span className="font-mono text-xs px-2 py-0.5 rounded lab-elevated text-accent-cyan">
                        {job.accelerator_pref}
                      </span>
                    </div>

                    <div className="flex flex-wrap items-center gap-3 text-xs font-mono tabular-nums text-lab-secondary">
                      <span>
                        {t.jobPriorityLabel}: <strong>{job.priority}</strong>
                      </span>
                      <span>
                        CU: <strong>{formatCu(job.cu_used)}</strong> / {formatCu(job.estimated_cu)}
                      </span>
                      <span>
                        {t.jobRetriesLabel}: {job.retries}/{job.max_retries}
                      </span>
                      {job.artifact_checksum && (
                        <span
                          title={job.artifact_checksum}
                          className="inline-flex items-center gap-1 text-accent-emerald break-anywhere"
                        >
                          <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                          <span>
                            {t.jobChecksumLabel}: {job.artifact_checksum.slice(0, 16)}...
                          </span>
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Controls */}
                  <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                    {isPendingEditable && (
                      <>
                        <button
                          type="button"
                          onClick={() => handlePriorityShift(job, 10)}
                          aria-label={`${t.jobPriorityUp} (${job.name})`}
                          className="btn-surface min-h-11 min-w-11 px-2.5 rounded-lg text-xs inline-flex items-center justify-center"
                        >
                          <ArrowUp className="w-4 h-4" />
                        </button>
                        <button
                          type="button"
                          onClick={() => handlePriorityShift(job, -10)}
                          aria-label={`${t.jobPriorityDown} (${job.name})`}
                          className="btn-surface min-h-11 min-w-11 px-2.5 rounded-lg text-xs inline-flex items-center justify-center"
                        >
                          <ArrowDown className="w-4 h-4" />
                        </button>
                      </>
                    )}

                    <button
                      type="button"
                      onClick={() => setSelectedLogJobId(job.id)}
                      className="btn-surface min-h-11 px-3 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5"
                    >
                      <FileText className="w-3.5 h-3.5 text-accent-cyan" />
                      <span>{t.jobViewLogsBtn}</span>
                    </button>

                    {canRetry && (
                      <button
                        type="button"
                        onClick={() => handleRetryJob(job.id)}
                        className="btn-surface min-h-11 px-3 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 text-accent-emerald"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                        <span>{t.jobRetryBtn}</span>
                      </button>
                    )}

                    {canCancel && (
                      <button
                        type="button"
                        onClick={() => handleCancelJob(job.id)}
                        className="btn-surface min-h-11 px-3 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 text-accent-amber"
                      >
                        <XCircle className="w-3.5 h-3.5" />
                        <span>{t.jobCancelBtn}</span>
                      </button>
                    )}

                    <button
                      type="button"
                      onClick={() => setPendingDeleteJob(job)}
                      aria-label={`${t.jobDeleteBtn} ${job.name}`}
                      className="btn-surface min-h-11 min-w-11 px-2.5 rounded-lg text-xs inline-flex items-center justify-center text-accent-rose"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                </div>

                {/* Progress Bar */}
                <div className="space-y-1">
                  <div className="h-2 w-full rounded-full lab-elevated overflow-hidden">
                    <div
                      className="h-full transition-all"
                      style={{
                        width: `${job.progress_pct}%`,
                        backgroundColor:
                          job.status === 'FAILED'
                            ? 'var(--chart-rose)'
                            : job.status === 'SUCCEEDED'
                              ? 'var(--chart-emerald)'
                              : 'var(--chart-cyan)',
                      }}
                    />
                  </div>
                  {job.error && (
                    <div className="text-xs text-accent-rose font-mono break-anywhere">
                      {job.error}
                    </div>
                  )}
                </div>
              </article>
            );
          })}
        </div>
      )}

      {/* Create Batch Job Modal */}
      <Modal
        open={createOpen}
        onClose={() => {
          if (!submitting) setCreateOpen(false);
        }}
        title={t.createJobModalTitle}
        closeLabel={t.closeDialogLabel}
        testId="create-job-modal"
      >
        <form onSubmit={handleCreateJob} className="space-y-4 text-xs" noValidate>
          <div className="space-y-1">
            <label htmlFor="new-job-name" className="block font-semibold text-lab-secondary">
              {t.createJobNameLabel}
            </label>
            <input
              id="new-job-name"
              type="text"
              data-autofocus="true"
              required
              value={jobName}
              onChange={(e) => setJobName(e.target.value)}
              placeholder={t.createJobNamePlaceholder}
              className="w-full min-h-11 px-3.5 rounded-lg lab-elevated text-sm text-lab-primary placeholder:text-lab-muted"
            />
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div className="space-y-1">
              <label htmlFor="new-job-type" className="block font-semibold text-lab-secondary">
                {t.createJobTypeLabel}
              </label>
              <select
                id="new-job-type"
                value={jobType}
                onChange={(e) => {
                  const jt = e.target.value as JobType;
                  setJobType(jt);
                  setParamText(DEFAULT_TARGET_BY_TYPE[jt]);
                  setFormError(null);
                  if (jt === 'lora_finetune') setEstCu(1.6);
                  else if (jt === 'comfy_batch') setEstCu(2.2);
                  else if (jt === 'hf_download') setEstCu(0.4);
                  else setEstCu(1.0);
                }}
                className="w-full min-h-11 px-3 rounded-lg lab-elevated text-xs text-lab-primary"
              >
                <option value="lora_finetune">{t.jobTypeLora}</option>
                <option value="comfy_batch">{t.jobTypeComfy}</option>
                <option value="hf_download">{t.jobTypeHf}</option>
                <option value="custom_python">{t.jobTypePython}</option>
              </select>
            </div>

            <div className="space-y-1">
              <label htmlFor="new-job-gpu" className="block font-semibold text-lab-secondary">
                {t.createJobGpuLabel}
              </label>
              <select
                id="new-job-gpu"
                value={accelPref}
                onChange={(e) => setAccelPref(e.target.value as AcceleratorId)}
                className="w-full min-h-11 px-3 rounded-lg lab-elevated font-mono text-xs text-lab-primary"
              >
                {CANONICAL_GPUS.map((g) => (
                  <option key={g.id} value={g.id}>
                    {g.id} ({g.vram_gb} GB · {formatCu(g.rate_per_hour)} CU/hr)
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <label htmlFor="new-job-dataset" className="block font-semibold text-lab-secondary">
                {t.createJobDatasetLabel}
              </label>
              {datasetsLoading && (
                <span className="text-[11px] font-mono text-lab-muted">
                  {t.queueDatasetLoading}
                </span>
              )}
            </div>
            <select
              id="new-job-dataset"
              value={datasetId}
              disabled={datasetsLoading && datasets.length === 0}
              onChange={(e) => setDatasetId(e.target.value)}
              className="w-full min-h-11 px-3 rounded-lg lab-elevated text-xs text-lab-primary"
            >
              <option value="">{t.createJobNoDataset}</option>
              {datasets.map((ds) => (
                <option key={ds.id} value={ds.id}>
                  {ds.name} ({ds.format} · {ds.valid_rows})
                </option>
              ))}
            </select>
            {datasetsError && (
              <div
                role="alert"
                data-testid="queue-datasets-error"
                className="badge-rose rounded-lg px-3 py-2 text-xs flex items-center justify-between gap-2"
              >
                <span className="break-anywhere">
                  {t.queueDatasetLoadErr}: {datasetsError}
                </span>
                <button
                  type="button"
                  onClick={() => void loadDatasets()}
                  data-testid="retry-queue-datasets-btn"
                  className="btn-surface min-h-11 px-3 rounded-lg text-xs font-semibold shrink-0"
                >
                  {t.queueDatasetRetryBtn}
                </button>
              </div>
            )}
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1">
              <label htmlFor="new-job-retries" className="block font-semibold text-lab-secondary">
                {t.createJobMaxRetries}
              </label>
              <input
                id="new-job-retries"
                type="number"
                min={0}
                max={5}
                value={maxRetries}
                onChange={(e) => setMaxRetries(Number(e.target.value))}
                className="w-full min-h-11 px-3 rounded-lg lab-elevated font-mono text-xs text-lab-primary"
              />
            </div>

            <div className="space-y-1">
              <label htmlFor="new-job-est-cu" className="block font-semibold text-lab-secondary">
                {t.createJobEstCu}
              </label>
              <input
                id="new-job-est-cu"
                type="number"
                min={0.1}
                step={0.1}
                value={estCu}
                onChange={(e) => setEstCu(Number(e.target.value))}
                className="w-full min-h-11 px-3 rounded-lg lab-elevated font-mono text-xs text-lab-primary"
              />
            </div>
          </div>

          <div className="space-y-1">
            <label htmlFor="new-job-param" className="block font-semibold text-lab-secondary">
              {payloadFieldLabel(jobType)}
            </label>
            {jobType === 'comfy_batch' || jobType === 'custom_python' ? (
              <textarea
                id="new-job-param"
                rows={3}
                required
                value={paramText}
                onChange={(e) => {
                  setParamText(e.target.value);
                  if (formError) setFormError(null);
                }}
                className="w-full p-3 rounded-lg lab-elevated font-mono text-xs text-lab-primary resize-y"
              />
            ) : (
              <input
                id="new-job-param"
                type="text"
                required
                value={paramText}
                onChange={(e) => {
                  setParamText(e.target.value);
                  if (formError) setFormError(null);
                }}
                className="w-full min-h-11 px-3.5 rounded-lg lab-elevated font-mono text-xs text-lab-primary"
              />
            )}
          </div>

          {formError && (
            <div role="alert" className="badge-rose rounded-lg px-3.5 py-2.5 text-xs font-medium">
              {formError}
            </div>
          )}

          <div className="pt-2 flex items-center justify-end gap-2.5">
            <button
              type="button"
              disabled={submitting}
              onClick={() => setCreateOpen(false)}
              className="btn-surface min-h-11 px-4 rounded-lg text-xs font-semibold"
            >
              {t.modalGenericCancelBtn}
            </button>
            <button
              type="submit"
              disabled={submitting}
              data-testid="submit-create-job"
              className="btn-primary-cyan min-h-11 px-4 rounded-lg text-xs"
            >
              {t.createJobSubmitBtn}
            </button>
          </div>
        </form>
      </Modal>

      {/* Cancel-First Delete Job Confirmation Modal */}
      <Modal
        open={pendingDeleteJob !== null}
        onClose={() => {
          if (!deletingBusy) setPendingDeleteJob(null);
        }}
        title={t.deleteJobConfirmTitle}
        subtitle={pendingDeleteJob?.name}
        closeLabel={t.closeDialogLabel}
        testId="delete-job-confirm-modal"
        footer={
          <>
            <button
              type="button"
              data-autofocus="true"
              disabled={deletingBusy}
              onClick={() => setPendingDeleteJob(null)}
              className="btn-surface min-h-11 px-4 rounded-lg text-xs font-semibold"
            >
              {t.modalGenericCancelBtn}
            </button>
            <button
              type="button"
              disabled={deletingBusy}
              onClick={handleConfirmDeleteJob}
              data-testid="confirm-delete-job-btn"
              className="btn-danger-rose min-h-11 px-4 rounded-lg text-xs"
            >
              {t.deleteConfirmActionBtn}
            </button>
          </>
        }
      >
        <p className="text-xs sm:text-sm text-lab-secondary leading-relaxed">
          {t.deleteJobConfirmDesc}
        </p>
      </Modal>

      {/* Live-Updating Job Logs Viewer Modal */}
      <Modal
        open={selectedLogJob !== null}
        onClose={() => setSelectedLogJobId(null)}
        title={selectedLogJob ? `${selectedLogJob.name} · ${t.jobViewLogsBtn}` : t.jobViewLogsBtn}
        subtitle={
          selectedLogJob?.artifact_checksum
            ? `SHA-256: ${selectedLogJob.artifact_checksum}`
            : undefined
        }
        closeLabel={t.closeDialogLabel}
        maxWidthClass="max-w-2xl"
        testId="job-logs-modal"
      >
        <pre className="lab-canvas rounded-xl p-4 font-mono text-xs text-lab-primary overflow-x-auto whitespace-pre-wrap break-anywhere max-h-96">
          {selectedLogJob?.log_text ||
            selectedLogJob?.error ||
            `[${selectedLogJob?.status ?? 'QUEUED'}] ...`}
        </pre>
      </Modal>
    </div>
  );
};
