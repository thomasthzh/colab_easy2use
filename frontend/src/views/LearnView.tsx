import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  CopyPlus,
  Cpu,
  Database,
  Download,
  FilePlus2,
  Film,
  Layers,
  Plus,
  RefreshCw,
  Save,
  Sparkles,
  Trash2,
} from 'lucide-react';
import {
  api,
  ApiClientError,
  normalizeDatasetItem,
  triggerBlobDownload,
  triggerDownloadFromEndpoint,
} from '../api';
import { Modal } from '../components/Modal';
import type { TranslationDict } from '../i18n';
import {
  appendShareGptTurn,
  findPropSpan,
  hasDuplicateKeys,
  isValidJsonNumberLiteral,
  parseJsonObjectLine,
  patchObjectPropertyByIndex,
  patchObjectPropertyRawToken,
  patchShareGptTurnField,
  type JsonValueSpan,
} from '../jsonl';
import {
  buildStarterJsonl,
  CANONICAL_GPUS,
  computeDiffusionEstimate,
  computeLocalLoraMath,
  computeLocalVramEstimate,
  formatCu,
  localizeRemoteValidationMessage,
  localizeValidationResult,
  validateDatasetLocally,
} from '../math';
import type {
  DatasetFormat,
  DatasetItem,
  DatasetValidationResult,
  Lang,
  LoraMathResponse,
  VramEstimateRequest,
  VramEstimateResponse,
} from '../types';

interface LearnViewProps {
  lang: Lang;
  t: TranslationDict;
  onToastSuccess: (msg: string) => void;
  onToastError: (title: string, detail?: string) => void;
  onDirtyStateChange?: (dirty: boolean) => void;
}

type LearnTab = 'lora' | 'vram' | 'diffusion' | 'dataset';
const TAB_ORDER: LearnTab[] = ['lora', 'vram', 'diffusion', 'dataset'];

const LORA_PRESETS = [
  { label: 'Qwen2.5-7B', hidden: 3584, layers: 28 },
  { label: 'Llama3.1-8B', hidden: 4096, layers: 32 },
  { label: 'Qwen2.5-14B', hidden: 5120, layers: 48 },
  { label: 'Llama3.3-70B', hidden: 8192, layers: 80 },
] as const;

const RESOLUTIONS = [
  { label: '512×512', w: 512, h: 512 },
  { label: '768×768', w: 768, h: 768 },
  { label: '1024×1024', w: 1024, h: 1024 },
  { label: '1280×720 HD', w: 1280, h: 720 },
] as const;

interface TokenLosslessCard {
  lineIndex: number;
  lineNo: number;
  rawLine: string;
  span: JsonValueSpan;
}

interface RawLineSpan {
  lineIndex: number;
  start: number;
  end: number;
  nextLineStart: number;
  rawLine: string;
  breakText: string;
}

/**
 * Character-offset JSONL line scanner that preserves every original `\r\n` and `\n` delimiter byte-for-byte!
 */
function scanRawLines(doc: string): RawLineSpan[] {
  const spans: RawLineSpan[] = [];
  let i = 0;
  let lineIndex = 0;
  while (i <= doc.length) {
    const start = i;
    while (i < doc.length && doc.charCodeAt(i) !== 10 && doc.charCodeAt(i) !== 13) {
      i += 1;
    }
    const end = i;
    let breakText = '';
    if (i < doc.length) {
      if (doc.charCodeAt(i) === 13 && i + 1 < doc.length && doc.charCodeAt(i + 1) === 10) {
        breakText = '\r\n';
        i += 2;
      } else {
        breakText = doc[i]!;
        i += 1;
      }
    }
    spans.push({
      lineIndex,
      start,
      end,
      nextLineStart: i,
      rawLine: doc.slice(start, end),
      breakText,
    });
    lineIndex += 1;
    if (breakText === '') {
      break;
    }
  }
  return spans;
}

function parseTokenLosslessCards(raw: string): TokenLosslessCard[] {
  const lineSpans = scanRawLines(raw);
  const cards: TokenLosslessCard[] = [];
  for (const entry of lineSpans) {
    if (!entry.rawLine.trim()) continue;
    const span = parseJsonObjectLine(entry.rawLine);
    if (span) {
      cards.push({
        lineIndex: entry.lineIndex,
        lineNo: entry.lineIndex + 1,
        rawLine: entry.rawLine,
        span,
      });
    }
  }
  return cards;
}

function spliceLineAt(
  fullDoc: string,
  lineIndex: number,
  transformLine: (origLine: string) => string
): string {
  const entries = scanRawLines(fullDoc);
  const target = entries[lineIndex];
  if (!target) return fullDoc;
  const patched = transformLine(target.rawLine);
  return fullDoc.slice(0, target.start) + patched + fullDoc.slice(target.end);
}

function deleteSingleJsonlLine(raw: string, lineIndex: number): string {
  const entries = scanRawLines(raw);
  const target = entries[lineIndex];
  if (!target) return raw;
  if (target.breakText.length > 0) {
    return raw.slice(0, target.start) + raw.slice(target.nextLineStart);
  }
  if (lineIndex > 0) {
    const prev = entries[lineIndex - 1]!;
    return raw.slice(0, prev.end) + raw.slice(target.end);
  }
  return '';
}

function appendJsonlRecord(raw: string, newObj: Record<string, unknown>): string {
  const serialized = JSON.stringify(newObj);
  if (!raw.trim()) return serialized;
  const eol = raw.includes('\r\n') ? '\r\n' : '\n';
  return raw.endsWith('\n') || raw.endsWith('\r')
    ? `${raw}${serialized}`
    : `${raw}${eol}${serialized}`;
}

function reindexRowFieldMap<T>(
  prev: Record<string, T>,
  deletedLineIndex: number
): Record<string, T> {
  const next: Record<string, T> = {};
  for (const [k, v] of Object.entries(prev)) {
    const sep = k.indexOf(':');
    if (sep === -1) continue;
    const idx = Number(k.slice(0, sep));
    const propKey = k.slice(sep + 1);
    if (!Number.isInteger(idx) || idx === deletedLineIndex) continue;
    const newIdx = idx > deletedLineIndex ? idx - 1 : idx;
    next[`${newIdx}:${propKey}`] = v;
  }
  return next;
}

const CARDS_PER_PAGE = 40;

interface CleanDatasetSnapshot {
  id: string | null;
  name: string;
  format: DatasetFormat;
  text: string;
  updatedAt?: number | null;
  sha256?: string | null;
}

// NEW-19: Module-level pending in-place PUT registry surviving `/learn` route unmount & remount!
interface ModulePendingInPlacePut {
  seq: number;
  originInstanceId: number;
  saveSwitchEpoch: number;
  saveContentGen: number;
  datasetId: string;
  rawNameAtSubmit: string;
  submittedName: string;
  submittedFormat: DatasetFormat;
  submittedText: string;
  preUpdateCleanSnapshot: CleanDatasetSnapshot;
  discarded: boolean;
}

type ModuleInPlacePutEvent =
  | { kind: 'resolved'; entry: ModulePendingInPlacePut; saved: DatasetItem }
  | { kind: 'rejected'; entry: ModulePendingInPlacePut; error: unknown };

let moduleLearnInstanceSeq = 0;
let moduleInPlacePutSeq = 0;
let modulePutSettleClock = 0;
let moduleLastUnmountedReconcile: {
  saved: DatasetItem;
  format: DatasetFormat;
  text: string;
  settledAtClock: number;
} | null = null;
const MODULE_ACTIVE_INPLACE_PUTS = new Map<string, ModulePendingInPlacePut>();
const MODULE_COMMITTED_DATASET_OVERRIDES = new Map<
  string,
  { item: DatasetItem; settledAtClock: number }
>();
// P0-04 (v5): Maps `datasetId -> settledAtClock` for any PUT whose origin LearnView unmounted before settlement.
// Cleared ONLY when an authoritative GET initiated AFTER settlement (`clockBeforeGet >= settledAtClock`) returns that ID!
const MODULE_UNVERIFIED_DATASET_IDS = new Map<string, number>();
const MOUNTED_LEARN_INSTANCE_IDS = new Set<number>();
const MODULE_PUT_EVENT_LISTENERS = new Set<(ev: ModuleInPlacePutEvent) => void>();
const MODULE_PUT_STATE_LISTENERS = new Set<() => void>();

function buildRemoteValidationResult(
  item: Pick<DatasetItem, 'invalid_rows' | 'row_count' | 'valid_rows' | 'validation_errors'>,
  activeLang: Lang
): DatasetValidationResult | null {
  const hasInvalid =
    item.invalid_rows > 0 || Boolean(item.validation_errors && item.validation_errors.length > 0);
  if (!hasInvalid) return null;
  return {
    valid: false,
    total_rows: item.row_count,
    valid_rows: item.valid_rows,
    invalid_rows: item.invalid_rows,
    errors: (item.validation_errors ?? []).map((e) => ({
      line: e.line,
      message: localizeRemoteValidationMessage(e.message, e.line, activeLang),
    })),
  };
}

function extractDatasetUpdatedAt(
  item: Partial<Pick<DatasetItem, 'updated_at' | 'server_updated_at'>> | null | undefined
): number | null {
  if (!item) return null;
  if (item.server_updated_at !== undefined) {
    return typeof item.server_updated_at === 'number' &&
      Number.isFinite(item.server_updated_at) &&
      item.server_updated_at >= 0
      ? Math.trunc(item.server_updated_at)
      : null;
  }
  return typeof item.updated_at === 'number' &&
    Number.isFinite(item.updated_at) &&
    item.updated_at >= 0
    ? Math.trunc(item.updated_at)
    : null;
}

function extractDatasetSha256(
  item: Partial<Pick<DatasetItem, 'sha256'>> | null | undefined
): string | null {
  if (!item || typeof item.sha256 !== 'string') return null;
  const trimmed = item.sha256.trim();
  return trimmed.length > 0 ? trimmed : null;
}

function getFirstActiveModulePut(): ModulePendingInPlacePut | null {
  const first = MODULE_ACTIVE_INPLACE_PUTS.values().next();
  return first.done ? null : first.value;
}

function notifyModulePutStateListeners(): void {
  for (const fn of Array.from(MODULE_PUT_STATE_LISTENERS)) {
    fn();
  }
}

export const LearnView: React.FC<LearnViewProps> = ({
  lang,
  t,
  onToastSuccess,
  onToastError,
  onDirtyStateChange,
}) => {
  const [tab, setTab] = useState<LearnTab>('lora');
  const tabBtnRefs = useRef<Record<LearnTab, HTMLButtonElement | null>>({
    lora: null,
    vram: null,
    diffusion: null,
    dataset: null,
  });

  // --- Tab 1: LoRA Lab State ---
  const [rank, setRank] = useState<number>(16);
  const [alpha, setAlpha] = useState<number>(32);
  const [targetModules, setTargetModules] = useState<number>(4);
  const [hiddenSize, setHiddenSize] = useState<number>(3584);
  const [numLayers, setNumLayers] = useState<number>(28);
  const [remoteLora, setRemoteLora] = useState<LoraMathResponse | null>(null);

  const localLora = useMemo(
    () =>
      computeLocalLoraMath({
        hidden_size: hiddenSize,
        num_layers: numLayers,
        rank,
        alpha,
        target_modules: targetModules,
      }),
    [hiddenSize, numLayers, rank, alpha, targetModules]
  );

  useEffect(() => {
    setRemoteLora(null);
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => {
      api
        .calcLoraMath(
          {
            hidden_size: hiddenSize,
            num_layers: numLayers,
            rank,
            alpha,
            target_modules: targetModules,
          },
          ctrl.signal
        )
        .then((res) => {
          if (!ctrl.signal.aborted && res && typeof res.trainable_params === 'number') {
            setRemoteLora(res);
          }
        })
        .catch(() => {});
    }, 180);
    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [hiddenSize, numLayers, rank, alpha, targetModules]);

  const loraResult = remoteLora ?? localLora;

  // --- Tab 2: Quantization & VRAM State ---
  const [paramsB, setParamsB] = useState<number>(7);
  const [quant, setQuant] = useState<VramEstimateRequest['quant']>('nf4');
  const [workloadMode, setWorkloadMode] = useState<VramEstimateRequest['mode']>('lora');
  const [seqLen, setSeqLen] = useState<number>(2048);
  const [batchSize, setBatchSize] = useState<number>(2);
  const [remoteVram, setRemoteVram] = useState<VramEstimateResponse | null>(null);

  const localVram = useMemo(
    () =>
      computeLocalVramEstimate({
        params_b: paramsB,
        quant,
        lora_rank: rank,
        seq_len: seqLen,
        batch_size: batchSize,
        mode: workloadMode,
      }),
    [paramsB, quant, rank, seqLen, batchSize, workloadMode]
  );

  useEffect(() => {
    setRemoteVram(null);
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => {
      api
        .estimateVram(
          {
            params_b: paramsB,
            quant,
            lora_rank: rank,
            seq_len: seqLen,
            batch_size: batchSize,
            mode: workloadMode,
          },
          ctrl.signal
        )
        .then((res) => {
          if (
            !ctrl.signal.aborted &&
            res &&
            typeof res.total_gb === 'number' &&
            Array.isArray(res.gpu_compat)
          ) {
            const mergedCompat = CANONICAL_GPUS.map((g) => {
              const found = res.gpu_compat.find((c) => String(c.id).toUpperCase() === g.id);
              const bf16T4 = quant === 'bf16' && g.id === 'T4';
              const rawStatus = found?.status ?? 'insufficient';
              return {
                id: g.id,
                name: g.name,
                vram_gb: g.vram_gb,
                status: bf16T4 ? ('insufficient' as const) : rawStatus,
                headroom_gb:
                  typeof found?.headroom_gb === 'number'
                    ? found.headroom_gb
                    : Number((g.vram_gb - res.total_gb).toFixed(2)),
              };
            });
            const rec =
              quant === 'bf16' && res.recommended_gpu === 'T4'
                ? localVram.recommended_gpu
                : (res.recommended_gpu ?? null);
            setRemoteVram({ ...res, gpu_compat: mergedCompat, recommended_gpu: rec });
          }
        })
        .catch(() => {});
    }, 180);
    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [paramsB, quant, rank, seqLen, batchSize, workloadMode, localVram.recommended_gpu]);

  const vramResult = remoteVram ?? localVram;

  // --- Tab 3: Diffusion & Video Lab State ---
  const [diffSteps, setDiffSteps] = useState<number>(24);
  const [diffCfg, setDiffCfg] = useState<number>(6.5);
  const [resIdx, setResIdx] = useState<number>(2);
  const [diffFrames, setDiffFrames] = useState<number>(1);

  const selectedRes = RESOLUTIONS[resIdx] ?? RESOLUTIONS[2];
  const diffResult = useMemo(
    () =>
      computeDiffusionEstimate({
        steps: diffSteps,
        cfg: diffCfg,
        width: selectedRes.w,
        height: selectedRes.h,
        frames: diffFrames,
      }),
    [diffSteps, diffCfg, selectedRes.w, selectedRes.h, diffFrames]
  );

  // --- Tab 4: Token-Lossless Dataset JSONL Visual Studio State ---
  const instanceIdRef = useRef<number>(0);
  if (instanceIdRef.current === 0) {
    moduleLearnInstanceSeq += 1;
    instanceIdRef.current = moduleLearnInstanceSeq;
  }
  const hadAppShellOnMountRef = useRef<boolean>(
    typeof document !== 'undefined' && document.querySelector('[data-testid="nav-learn"]') !== null
  );

  // Consume any unmounted in-place completion (including persisted remote validation errors, P2-06)
  // or bind to an active in-flight in-place PUT across route remounts (NEW-19).
  // Use a ref initializer (StrictMode-pure: identical across React StrictMode double-render!)
  const mountBundleRef = useRef<{
    seed: CleanDatasetSnapshot;
    remoteOverride: DatasetValidationResult | null;
    fromUnmountedReconcile: boolean;
  } | null>(null);
  if (mountBundleRef.current === null) {
    const activePut = getFirstActiveModulePut();
    if (activePut) {
      mountBundleRef.current = {
        seed: activePut.preUpdateCleanSnapshot,
        remoteOverride: null,
        fromUnmountedReconcile: false,
      };
    } else if (moduleLastUnmountedReconcile) {
      const committed = moduleLastUnmountedReconcile;
      mountBundleRef.current = {
        seed: {
          id: committed.saved.id,
          name: committed.saved.name,
          format: committed.format,
          text: committed.text,
          updatedAt: extractDatasetUpdatedAt(committed.saved),
          sha256: extractDatasetSha256(committed.saved),
        },
        remoteOverride: buildRemoteValidationResult(committed.saved, lang),
        fromUnmountedReconcile: true,
      };
    } else {
      mountBundleRef.current = {
        seed: {
          id: null,
          name: 'alpaca-qlora-starter',
          format: 'alpaca',
          text: buildStarterJsonl('alpaca', lang),
        },
        remoteOverride: null,
        fromUnmountedReconcile: false,
      };
    }
  }

  const initialMountBundle = mountBundleRef.current;
  const initialMountSeed = initialMountBundle.seed;
  const hasInitialActivePut = MODULE_ACTIVE_INPLACE_PUTS.size > 0;
  const initialRequiresServerVerify =
    hasInitialActivePut ||
    initialMountBundle.fromUnmountedReconcile ||
    (initialMountSeed.id !== null && MODULE_UNVERIFIED_DATASET_IDS.has(initialMountSeed.id));
  const [hasModuleActivePut, setHasModuleActivePut] = useState<boolean>(hasInitialActivePut);
  const [unmountedSeedVerifying, setUnmountedSeedVerifying] = useState<boolean>(
    initialRequiresServerVerify
  );
  const unmountedSeedVerifyingRef = useRef<boolean>(initialRequiresServerVerify);
  const setSeedVerifying = useCallback((val: boolean) => {
    unmountedSeedVerifyingRef.current = val;
    setUnmountedSeedVerifying(val);
  }, []);
  const syncSeedVerifyingForId = useCallback(
    (targetId: string | null) => {
      const mustVerify =
        targetId !== null &&
        (MODULE_UNVERIFIED_DATASET_IDS.has(targetId) || MODULE_ACTIVE_INPLACE_PUTS.has(targetId));
      unmountedSeedVerifyingRef.current = mustVerify;
      setUnmountedSeedVerifying(mustVerify);
    },
    []
  );
  const [dsFormat, setDsFormat] = useState<DatasetFormat>(initialMountSeed.format);
  const [dsName, setDsName] = useState<string>(initialMountSeed.name);
  const [editingId, setEditingId] = useState<string | null>(initialMountSeed.id);
  const [jsonlText, setJsonlText] = useState<string>(initialMountSeed.text);
  const [cleanSnapshot, setCleanSnapshot] = useState<CleanDatasetSnapshot>(initialMountSeed);
  const cleanSnapshotRef = useRef<CleanDatasetSnapshot>(initialMountSeed);

  const commitCleanSnapshot = useCallback(
    (
      nextOrUpdater:
        | CleanDatasetSnapshot
        | ((prev: CleanDatasetSnapshot) => CleanDatasetSnapshot)
    ) => {
      const resolved =
        typeof nextOrUpdater === 'function'
          ? nextOrUpdater(cleanSnapshotRef.current)
          : nextOrUpdater;
      cleanSnapshotRef.current = resolved;
      setCleanSnapshot(resolved);
    },
    []
  );

  const [validation, setValidation] = useState<DatasetValidationResult>(() =>
    initialMountBundle.remoteOverride ??
    validateDatasetLocally(initialMountSeed.format, initialMountSeed.text, lang)
  );
  const [savedDatasets, setSavedDatasets] = useState<DatasetItem[]>([]);
  const savedDatasetsRef = useRef<DatasetItem[]>([]);
  const commitSavedDatasets = useCallback(
    (nextOrUpdater: DatasetItem[] | ((prev: DatasetItem[]) => DatasetItem[])) => {
      const resolved =
        typeof nextOrUpdater === 'function'
          ? nextOrUpdater(savedDatasetsRef.current)
          : nextOrUpdater;
      savedDatasetsRef.current = resolved;
      setSavedDatasets(resolved);
    },
    []
  );
  const [datasetsLoading, setDatasetsLoading] = useState<boolean>(true);
  const [datasetsLoadError, setDatasetsLoadError] = useState<string | null>(null);
  const [savingDs, setSavingDs] = useState<boolean>(hasInitialActivePut);
  const [inPlaceDiscardSettling, setInPlaceDiscardSettling] = useState<boolean>(hasInitialActivePut);
  const inPlaceDiscardSettlingRef = useRef<boolean>(hasInitialActivePut);
  const setInPlaceSettling = useCallback((val: boolean) => {
    inPlaceDiscardSettlingRef.current = val;
    setInPlaceDiscardSettling(val);
  }, []);
  const remoteValidationOverrideRef = useRef<{
    format: DatasetFormat;
    text: string;
    result: DatasetValidationResult;
  } | null>(
    initialMountBundle.remoteOverride
      ? {
          format: initialMountSeed.format,
          text: initialMountSeed.text,
          result: initialMountBundle.remoteOverride,
        }
      : null
  );
  const [loadingStarter, setLoadingStarter] = useState(false);
  const [cardPage, setCardPage] = useState<number>(0);

  // Pending Number-field drafts on Generic JSONL cards (re-indexed cleanly on structural row deletes!)
  const [numDrafts, setNumDrafts] = useState<Record<string, string>>({});
  const [numErrors, setNumErrors] = useState<Record<string, boolean>>({});

  // Dirty-discard confirmation & Cancel-first delete dataset confirmation
  const [pendingDocTransition, setPendingDocTransition] = useState<(() => void) | null>(null);
  const [pendingDeleteDs, setPendingDeleteDs] = useState<DatasetItem | null>(null);
  const [deletingDsBusy, setDeletingDsBusy] = useState(false);

  // Separate document-switch epoch (New / Load / Starter / Delete) from create-discard epoch (NEW-15)
  // and in-flight in-place update tracking (NEW-16) so editor, cleanSnapshotRef, and backend stay 100% atomic!
  const docSwitchEpochRef = useRef<number>(1);
  const createDiscardEpochRef = useRef<number>(1);
  const editorGenerationRef = useRef<number>(1);
  const saveReqSeqRef = useRef<number>(0);
  const datasetsReqSeqRef = useRef<number>(0);
  const currentLangRef = useRef<Lang>(lang);
  currentLangRef.current = lang;
  const currentT = useRef<TranslationDict>(t);
  currentT.current = t;
  const toastSuccessRef = useRef(onToastSuccess);
  toastSuccessRef.current = onToastSuccess;
  const toastErrorRef = useRef(onToastError);
  toastErrorRef.current = onToastError;
  const currentEditingIdRef = useRef<string | null>(editingId);
  currentEditingIdRef.current = editingId;
  const savingDsRef = useRef<boolean>(savingDs);
  savingDsRef.current = savingDs;
  const staleServerConflictIdRef = useRef<string | null>(null);
  const currentDsNameRef = useRef<string>(dsName);
  currentDsNameRef.current = dsName;
  const editorRef = useRef<HTMLTextAreaElement | null>(null);
  const starterAbortRef = useRef<AbortController | null>(null);
  const validateAbortRef = useRef<AbortController | null>(null);

  // Invalidates any pending starter fetch or stale remote validation AND clears loading lock immediately!
  const bumpEditorMutation = useCallback(() => {
    editorGenerationRef.current += 1;
    remoteValidationOverrideRef.current = null;
    starterAbortRef.current?.abort();
    starterAbortRef.current = null;
    validateAbortRef.current?.abort();
    validateAbortRef.current = null;
    setLoadingStarter(false);
  }, []);

  const hasPendingNumDrafts =
    Object.keys(numDrafts).length > 0 || Object.values(numErrors).some(Boolean);

  const isEditorDirty =
    jsonlText !== cleanSnapshot.text ||
    dsName !== cleanSnapshot.name ||
    dsFormat !== cleanSnapshot.format ||
    hasPendingNumDrafts;
  const isEditorDirtyRef = useRef<boolean>(isEditorDirty);
  isEditorDirtyRef.current = isEditorDirty;

  useEffect(() => {
    onDirtyStateChange?.(isEditorDirty);
  }, [isEditorDirty, onDirtyStateChange]);

  useEffect(() => {
    return () => {
      onDirtyStateChange?.(false);
    };
  }, [onDirtyStateChange]);

  // P0-03 & P0-04: Stable `[]`-dependency `refreshSavedDatasets` that ONLY applies committed overrides to
  // in-flight GET requests initiated BEFORE a PUT settled (`override.settledAtClock > clockBeforeGet`),
  // evicting overrides & `moduleLastUnmountedReconcile` once a fresh post-settlement GET returns authoritative server state,
  // and reconciling an untouched editor directly to authoritative server content C (while preserving newer local edits)!
  const refreshSavedDatasets = useCallback(async () => {
    const reqSeq = ++datasetsReqSeqRef.current;
    const clockBeforeGet = modulePutSettleClock;
    try {
      const items = await api.getDatasets();
      // Repro B: Abort immediately if this LearnView instance unmounted or a newer GET superseded this one!
      if (
        !MOUNTED_LEARN_INSTANCE_IDS.has(instanceIdRef.current) ||
        reqSeq !== datasetsReqSeqRef.current
      ) {
        return;
      }

      if (
        moduleLastUnmountedReconcile &&
        moduleLastUnmountedReconcile.settledAtClock <= clockBeforeGet &&
        MODULE_ACTIVE_INPLACE_PUTS.size === 0 &&
        items.some(
          (it) => it.id === moduleLastUnmountedReconcile?.saved.id && it.content_text !== undefined
        )
      ) {
        moduleLastUnmountedReconcile = null;
      }

      const activeId = currentEditingIdRef.current;
      const activeCanReconcileNow =
        MODULE_ACTIVE_INPLACE_PUTS.size === 0 &&
        !savingDsRef.current &&
        !inPlaceDiscardSettlingRef.current;

      // P0-04: Clear unverified status ONLY for dataset IDs explicitly returned by a post-settlement GET
      // (`clockBeforeGet >= settledClock`) on a live mounted instance (and if active in editor, when reconcilable)!
      for (const [unverifiedId, settledClock] of Array.from(
        MODULE_UNVERIFIED_DATASET_IDS.entries()
      )) {
        const canReleaseThisId = unverifiedId !== activeId || activeCanReconcileNow;
        if (
          canReleaseThisId &&
          clockBeforeGet >= settledClock &&
          !MODULE_ACTIVE_INPLACE_PUTS.has(unverifiedId) &&
          items.some((it) => it.id === unverifiedId && it.content_text !== undefined)
        ) {
          MODULE_UNVERIFIED_DATASET_IDS.delete(unverifiedId);
        }
      }

      const merged =
        MODULE_COMMITTED_DATASET_OVERRIDES.size > 0
          ? items.map((item) => {
              const override = MODULE_COMMITTED_DATASET_OVERRIDES.get(item.id);
              if (!override) return item;
              if (override.settledAtClock > clockBeforeGet) {
                return override.item;
              }
              if (!MODULE_ACTIVE_INPLACE_PUTS.has(item.id)) {
                MODULE_COMMITTED_DATASET_OVERRIDES.delete(item.id);
              }
              return item;
            })
          : items;
      commitSavedDatasets(merged);
      setDatasetsLoadError(null);

      // P0-04: Reconcile active editor against authoritative post-settlement server item C,
      // and keep `unmountedSeedVerifying` locked if `activeId` is still in `MODULE_UNVERIFIED_DATASET_IDS`!
      if (activeId === null && MODULE_ACTIVE_INPLACE_PUTS.size === 0) {
        setSeedVerifying(false);
      } else if (activeId !== null && activeCanReconcileNow) {
        const serverItem = merged.find((it) => it.id === activeId);
        if (
          serverItem &&
          serverItem.content_text !== undefined &&
          !MODULE_UNVERIFIED_DATASET_IDS.has(activeId)
        ) {
          const serverText = serverItem.content_text;
          const serverUpdatedAt = extractDatasetUpdatedAt(serverItem);
          const serverSha256 = extractDatasetSha256(serverItem);
          const cleanSnap = cleanSnapshotRef.current;
          const serverDiffersFromClean =
            cleanSnap.id === activeId &&
            (serverText !== cleanSnap.text ||
              serverItem.name !== cleanSnap.name ||
              serverItem.format !== cleanSnap.format);

          if (serverDiffersFromClean) {
            if (!isEditorDirtyRef.current) {
              // Untouched editor holding stale B (e.g. from unmounted PUT completion): sync atomically to server C!
              validateAbortRef.current?.abort();
              validateAbortRef.current = null;
              editorGenerationRef.current += 1;
              staleServerConflictIdRef.current = null;
              setDsName(serverItem.name);
              setDsFormat(serverItem.format);
              setJsonlText(serverText);
              commitCleanSnapshot({
                id: serverItem.id,
                name: serverItem.name,
                format: serverItem.format,
                text: serverText,
                updatedAt: serverUpdatedAt,
                sha256: serverSha256,
              });
              setNumDrafts({});
              setNumErrors({});
              const activeLang = currentLangRef.current;
              const remoteVal = buildRemoteValidationResult(serverItem, activeLang);
              if (remoteVal) {
                remoteValidationOverrideRef.current = {
                  format: serverItem.format,
                  text: serverText,
                  result: remoteVal,
                };
                setValidation(remoteVal);
              } else {
                remoteValidationOverrideRef.current = null;
                setValidation(validateDatasetLocally(serverItem.format, serverText, activeLang));
              }
            } else {
              // Preserve genuinely newer local edits D, advance clean baseline to C, and guard against silent stale PUT overwrite!
              staleServerConflictIdRef.current = activeId;
              commitCleanSnapshot({
                id: serverItem.id,
                name: serverItem.name,
                format: serverItem.format,
                text: serverText,
                updatedAt: serverUpdatedAt,
                sha256: serverSha256,
              });
            }
          } else if (
            cleanSnap.id === activeId &&
            (serverUpdatedAt !== (cleanSnap.updatedAt ?? null) ||
              serverSha256 !== (cleanSnap.sha256 ?? null))
          ) {
            commitCleanSnapshot({
              ...cleanSnap,
              updatedAt: serverUpdatedAt,
              sha256: serverSha256,
            });
          }
          setSeedVerifying(false);
        } else {
          syncSeedVerifyingForId(activeId);
        }
      }
    } catch (err) {
      if (
        !MOUNTED_LEARN_INSTANCE_IDS.has(instanceIdRef.current) ||
        reqSeq !== datasetsReqSeqRef.current
      ) {
        return;
      }
      setDatasetsLoadError(
        err instanceof Error ? err.message : currentT.current.dsLoadErrorText
      );
    } finally {
      if (
        MOUNTED_LEARN_INSTANCE_IDS.has(instanceIdRef.current) &&
        reqSeq === datasetsReqSeqRef.current
      ) {
        setDatasetsLoading(false);
      }
    }
  }, [commitCleanSnapshot, commitSavedDatasets, setSeedVerifying, syncSeedVerifyingForId]);

  const refreshSavedDatasetsRef = useRef(refreshSavedDatasets);
  refreshSavedDatasetsRef.current = refreshSavedDatasets;

  // NEW-19, NEW-20, NEW-21, P0-03 & Repro B: Register mounted instance ID BEFORE firing initial `refreshSavedDatasets()`,
  // and subscribe ONCE per component mount (`[]` deps!) so language switches (`EN <-> ZH`) NEVER run unmount cleanup!
  useEffect(() => {
    const myInstanceId = instanceIdRef.current;
    MOUNTED_LEARN_INSTANCE_IDS.add(myInstanceId);
    const syncPutFlag = () => {
      const active = MODULE_ACTIVE_INPLACE_PUTS.size > 0;
      setHasModuleActivePut(active);
      if (active) {
        setSavingDs(true);
      }
    };
    syncPutFlag();

    const handlePutEvent = (ev: ModuleInPlacePutEvent) => {
      const { entry } = ev;
      const isSameInstance = entry.originInstanceId === instanceIdRef.current;
      const sameDoc = !isSameInstance || entry.saveSwitchEpoch === docSwitchEpochRef.current;
      const shouldReconcileFullEditor = !isSameInstance || entry.discarded;

      if (ev.kind === 'resolved') {
        const { saved } = ev;
        const activeLang = currentLangRef.current;
        const remoteValidationObj = buildRemoteValidationResult(saved, activeLang);

        // Immediately patch `savedDatasets` & `savedDatasetsRef` in memory!
        commitSavedDatasets((prev) =>
          prev.map((item) =>
            item.id === saved.id
              ? {
                  ...item,
                  ...saved,
                  name: saved.name,
                  format: entry.submittedFormat,
                  content_text: entry.submittedText,
                }
              : item
          )
        );

        let committedValidationGen: number | null = null;

        if (sameDoc) {
          currentEditingIdRef.current = saved.id;
          setEditingId(saved.id);
          commitCleanSnapshot({
            id: saved.id,
            name: saved.name,
            format: entry.submittedFormat,
            text: entry.submittedText,
            updatedAt: extractDatasetUpdatedAt(saved),
            sha256: extractDatasetSha256(saved),
          });

          if (shouldReconcileFullEditor) {
            // NEW-20: Abort & invalidate any outstanding validation requests before applying reconciled state!
            validateAbortRef.current?.abort();
            validateAbortRef.current = null;
            committedValidationGen = ++editorGenerationRef.current;
            isEditorDirtyRef.current = false;

            setDsName(saved.name);
            setDsFormat(entry.submittedFormat);
            setJsonlText(entry.submittedText);
            setNumDrafts({});
            setNumErrors({});
            if (remoteValidationObj) {
              remoteValidationOverrideRef.current = {
                format: entry.submittedFormat,
                text: entry.submittedText,
                result: remoteValidationObj,
              };
              setValidation(remoteValidationObj);
            } else {
              remoteValidationOverrideRef.current = null;
              setValidation(
                validateDatasetLocally(entry.submittedFormat, entry.submittedText, activeLang)
              );
            }
          } else {
            if (currentDsNameRef.current === entry.rawNameAtSubmit) {
              setDsName(saved.name);
            }
            if (entry.saveContentGen === editorGenerationRef.current) {
              validateAbortRef.current?.abort();
              validateAbortRef.current = null;
              committedValidationGen = ++editorGenerationRef.current;
              if (remoteValidationObj) {
                remoteValidationOverrideRef.current = {
                  format: entry.submittedFormat,
                  text: entry.submittedText,
                  result: remoteValidationObj,
                };
                setValidation(remoteValidationObj);
              }
            }
          }
        }

        // P0-04: On remounted instances (`!isSameInstance`), arm `unmountedSeedVerifying` BEFORE releasing
        // the active PUT lock so in-place Save remains gated until the post-settlement GET verifies `editingId`!
        if (!isSameInstance && sameDoc) {
          setSeedVerifying(true);
        }

        if (MODULE_ACTIVE_INPLACE_PUTS.size === 0) {
          setInPlaceSettling(false);
          savingDsRef.current = false;
          setSavingDs(false);
        }

        // Refresh saved datasets list asynchronously; NEW-21: NEVER overwrite validation if editorGenerationRef moved on!
        void refreshSavedDatasetsRef.current().then(() => {
          if (!MOUNTED_LEARN_INSTANCE_IDS.has(instanceIdRef.current) || !sameDoc) return;
          if (remoteValidationObj) {
            if (
              committedValidationGen !== null &&
              editorGenerationRef.current === committedValidationGen
            ) {
              setValidation(remoteValidationObj);
              toastErrorRef.current(
                currentT.current.dsInvalidBadge,
                remoteValidationObj.errors[0]?.message
              );
            }
          } else {
            toastSuccessRef.current(currentT.current.toastDatasetSaved);
          }
        });
      } else {
        if (MODULE_ACTIVE_INPLACE_PUTS.size === 0) {
          setInPlaceSettling(false);
          savingDsRef.current = false;
          setSavingDs(false);
        }
        const isConflict409 =
          (ev.error instanceof ApiClientError && ev.error.status === 409) ||
          (typeof ev.error === 'object' &&
            ev.error !== null &&
            ((ev.error as { status?: unknown }).status === 409 ||
              (ev.error as { code?: unknown }).code === 'dataset_conflict'));
        if (isConflict409) {
          if (sameDoc) {
            staleServerConflictIdRef.current = entry.datasetId;
            if (
              ev.error instanceof ApiClientError &&
              ev.error.details &&
              typeof ev.error.details.current === 'object' &&
              ev.error.details.current !== null
            ) {
              const currentSrv = normalizeDatasetItem(ev.error.details.current);
              commitSavedDatasets((prev) =>
                prev.map((it) => (it.id === currentSrv.id ? currentSrv : it))
              );
              if (currentSrv.content_text !== undefined) {
                commitCleanSnapshot({
                  id: currentSrv.id,
                  name: currentSrv.name,
                  format: currentSrv.format,
                  text: currentSrv.content_text,
                  updatedAt: extractDatasetUpdatedAt(currentSrv),
                  sha256: extractDatasetSha256(currentSrv),
                });
              }
            }
            toastErrorRef.current(
              currentT.current.tabDatasetStudio,
              currentT.current.dsServerConflictErr
            );
          }
          void refreshSavedDatasetsRef.current();
        } else if (sameDoc) {
          toastErrorRef.current(
            currentT.current.tabDatasetStudio,
            ev.error instanceof Error ? ev.error.message : undefined
          );
        }
      }
    };

    MODULE_PUT_STATE_LISTENERS.add(syncPutFlag);
    MODULE_PUT_EVENT_LISTENERS.add(handlePutEvent);

    return () => {
      MOUNTED_LEARN_INSTANCE_IDS.delete(myInstanceId);
      datasetsReqSeqRef.current += 1;
      MODULE_PUT_STATE_LISTENERS.delete(syncPutFlag);
      MODULE_PUT_EVENT_LISTENERS.delete(handlePutEvent);
      const appShellStillMounted =
        typeof document !== 'undefined' &&
        document.querySelector('[data-testid="nav-learn"]') !== null;
      if (hadAppShellOnMountRef.current && !appShellStillMounted) {
        // Entire <App /> unmounted (test cleanup or full auth sign-out): reset module state for clean isolation!
        MODULE_ACTIVE_INPLACE_PUTS.clear();
        MODULE_COMMITTED_DATASET_OVERRIDES.clear();
        MODULE_UNVERIFIED_DATASET_IDS.clear();
        moduleLastUnmountedReconcile = null;
      } else {
        // True route unmount away from `/learn` (or standalone LearnView unmount): keep pending PUTs alive & mark discarded!
        for (const activeEntry of MODULE_ACTIVE_INPLACE_PUTS.values()) {
          activeEntry.discarded = true;
        }
      }
    };
  }, []);

  useEffect(() => {
    void refreshSavedDatasets();
  }, [refreshSavedDatasets]);

  useEffect(() => {
    const override = remoteValidationOverrideRef.current;
    if (override && override.format === dsFormat && override.text === jsonlText) {
      setValidation(localizeValidationResult(override.result, lang));
      return;
    }
    setValidation(validateDatasetLocally(dsFormat, jsonlText, lang));
  }, [dsFormat, jsonlText, lang]);

  const allCards = useMemo(() => parseTokenLosslessCards(jsonlText), [jsonlText]);
  const totalCardPages = Math.max(1, Math.ceil(allCards.length / CARDS_PER_PAGE));
  const safeCardPage = Math.min(cardPage, totalCardPages - 1);
  const visibleCards = useMemo(
    () => allCards.slice(safeCardPage * CARDS_PER_PAGE, (safeCardPage + 1) * CARDS_PER_PAGE),
    [allCards, safeCardPage]
  );

  const commitNewEditorDocument = useCallback(
    (next: {
      id: string | null;
      name: string;
      format: DatasetFormat;
      text: string;
      updatedAt?: number | null;
      sha256?: string | null;
      remoteOverride?: DatasetValidationResult | null;
    }) => {
      if (MODULE_ACTIVE_INPLACE_PUTS.size > 0) return;
      docSwitchEpochRef.current += 1;
      createDiscardEpochRef.current += 1;
      saveReqSeqRef.current += 1;
      if (next.id === null || !MODULE_UNVERIFIED_DATASET_IDS.has(next.id)) {
        moduleLastUnmountedReconcile = null;
      }
      staleServerConflictIdRef.current = null;
      currentEditingIdRef.current = next.id;
      syncSeedVerifyingForId(next.id);
      setInPlaceSettling(false);
      savingDsRef.current = false;
      setSavingDs(false);
      bumpEditorMutation();
      setEditingId(next.id);
      setDsName(next.name);
      setDsFormat(next.format);
      setJsonlText(next.text);
      commitCleanSnapshot({
        id: next.id,
        name: next.name,
        format: next.format,
        text: next.text,
        updatedAt: next.updatedAt ?? null,
        sha256: next.sha256 ?? null,
      });
      isEditorDirtyRef.current = false;
      setNumDrafts({});
      setNumErrors({});
      setCardPage(0);
      if (next.remoteOverride) {
        remoteValidationOverrideRef.current = {
          format: next.format,
          text: next.text,
          result: next.remoteOverride,
        };
        setValidation(next.remoteOverride);
      } else {
        remoteValidationOverrideRef.current = null;
        setValidation(validateDatasetLocally(next.format, next.text, lang));
      }
    },
    [lang, bumpEditorMutation, commitCleanSnapshot, setInPlaceSettling, syncSeedVerifyingForId]
  );

  const runWithDirtyCheck = (action: () => void) => {
    if (
      savingDs ||
      loadingStarter ||
      inPlaceDiscardSettlingRef.current ||
      MODULE_ACTIVE_INPLACE_PUTS.size > 0
    ) {
      return;
    }
    if (isEditorDirty) {
      setPendingDocTransition(() => action);
      return;
    }
    action();
  };

  const executeNewDraft = () => {
    const draftName = `draft-${dsFormat}-${Date.now().toString().slice(-4)}`;
    const blank =
      dsFormat === 'sharegpt'
        ? JSON.stringify({
            conversations: [
              { from: 'human', value: t.dsDraftPromptSample },
              { from: 'gpt', value: t.dsDraftAnswerSample },
            ],
          })
        : dsFormat === 'jsonl'
          ? JSON.stringify({
              id: 1,
              verified: true,
              prompt: t.dsDraftPromptSample,
              completion: t.dsDraftAnswerSample,
            })
          : JSON.stringify({
              instruction: t.dsDraftPromptSample,
              input: '',
              output: t.dsDraftAnswerSample,
            });
    commitNewEditorDocument({
      id: null,
      name: draftName,
      format: dsFormat,
      text: blank,
    });
  };

  const executeLoadStarter = async () => {
    starterAbortRef.current?.abort();
    validateAbortRef.current?.abort();
    const ctrl = new AbortController();
    starterAbortRef.current = ctrl;
    const startGen = ++editorGenerationRef.current;
    const requestedFormat = dsFormat;
    const requestedLang = lang;
    setLoadingStarter(true);

    try {
      const seeded = await api.seedStarterDataset(ctrl.signal);
      if (ctrl.signal.aborted || startGen !== editorGenerationRef.current) return;

      const useLocalizedLocalStarter =
        requestedFormat !== (seeded.format || 'alpaca') ||
        (requestedLang === 'zh' &&
          Boolean(seeded.content_text) &&
          !/[\u4e00-\u9fff]/.test(seeded.content_text ?? ''));

      // Advance document-switch, create-discard, and content epochs on starter commitment!
      docSwitchEpochRef.current += 1;
      createDiscardEpochRef.current += 1;
      saveReqSeqRef.current += 1;
      moduleLastUnmountedReconcile = null;
      staleServerConflictIdRef.current = null;
      setSeedVerifying(false);
      setInPlaceSettling(false);
      setSavingDs(false);
      remoteValidationOverrideRef.current = null;
      editorGenerationRef.current += 1;

      if (
        !useLocalizedLocalStarter &&
        seeded.content_text &&
        seeded.content_text.trim().length > 0 &&
        seeded.valid_rows > 0
      ) {
        const fmt = seeded.format || 'alpaca';
        const nm = seeded.name || 'alpaca-starter';
        const sid = seeded.id || null;
        currentEditingIdRef.current = sid;
        syncSeedVerifyingForId(sid);
        setEditingId(sid);
        setDsName(nm);
        setDsFormat(fmt);
        setJsonlText(seeded.content_text);
        commitCleanSnapshot({
          id: sid,
          name: nm,
          format: fmt,
          text: seeded.content_text,
          updatedAt: extractDatasetUpdatedAt(seeded),
          sha256: extractDatasetSha256(seeded),
        });
        setNumDrafts({});
        setNumErrors({});
        setCardPage(0);
        setValidation(validateDatasetLocally(fmt, seeded.content_text, requestedLang));
      } else {
        const localizedStarter = buildStarterJsonl(requestedFormat, requestedLang);
        const nm = `${requestedFormat}-starter`;
        currentEditingIdRef.current = null;
        syncSeedVerifyingForId(null);
        setEditingId(null);
        setDsName(nm);
        setDsFormat(requestedFormat);
        setJsonlText(localizedStarter);
        commitCleanSnapshot({
          id: null,
          name: nm,
          format: requestedFormat,
          text: localizedStarter,
        });
        setNumDrafts({});
        setNumErrors({});
        setCardPage(0);
        setValidation(validateDatasetLocally(requestedFormat, localizedStarter, requestedLang));
      }
      await refreshSavedDatasets();
    } catch {
      if (ctrl.signal.aborted || startGen !== editorGenerationRef.current) return;
      docSwitchEpochRef.current += 1;
      createDiscardEpochRef.current += 1;
      saveReqSeqRef.current += 1;
      moduleLastUnmountedReconcile = null;
      staleServerConflictIdRef.current = null;
      setSeedVerifying(false);
      setInPlaceSettling(false);
      setSavingDs(false);
      remoteValidationOverrideRef.current = null;
      editorGenerationRef.current += 1;
      const fallback = buildStarterJsonl(requestedFormat, requestedLang);
      const nm = `${requestedFormat}-starter`;
      setEditingId(null);
      setDsName(nm);
      setDsFormat(requestedFormat);
      setJsonlText(fallback);
      commitCleanSnapshot({ id: null, name: nm, format: requestedFormat, text: fallback });
      setNumDrafts({});
      setNumErrors({});
      setCardPage(0);
      setValidation(validateDatasetLocally(requestedFormat, fallback, requestedLang));
    } finally {
      if (starterAbortRef.current === ctrl) {
        starterAbortRef.current = null;
        setLoadingStarter(false);
      }
    }
  };

  const handleValidateNow = async () => {
    // NEW-20: Never initiate validation while save or post-discard settlement is in progress!
    if (
      savingDs ||
      loadingStarter ||
      inPlaceDiscardSettlingRef.current ||
      MODULE_ACTIVE_INPLACE_PUTS.size > 0
    ) {
      return;
    }
    validateAbortRef.current?.abort();
    const ctrl = new AbortController();
    validateAbortRef.current = ctrl;
    const valGen = editorGenerationRef.current;

    const local = validateDatasetLocally(dsFormat, jsonlText, lang);
    setValidation(local);
    try {
      const remote = await api.validateDataset(dsFormat, jsonlText, ctrl.signal);
      if (
        !ctrl.signal.aborted &&
        !inPlaceDiscardSettlingRef.current &&
        MODULE_ACTIVE_INPLACE_PUTS.size === 0 &&
        valGen === editorGenerationRef.current &&
        remote &&
        Array.isArray(remote.errors)
      ) {
        setValidation(localizeValidationResult(remote, lang));
      }
    } catch {
      // Retain local validation
    }
  };

  const handleJumpToLine = (lineNum: number) => {
    const ta = editorRef.current;
    if (!ta) return;
    // HTML <textarea> normalizes CRLF to LF in `ta.value` — compute selection offsets against `ta.value`!
    const spans = scanRawLines(ta.value);
    const target = spans[Math.max(0, Math.min(lineNum - 1, spans.length - 1))];
    if (!target) return;
    ta.focus();
    ta.setSelectionRange(target.start, target.end);
  };

  const persistDataset = async (forceCreateCopy: boolean) => {
    const isInPlaceAttempt = Boolean(editingId && !forceCreateCopy);
    if (
      savingDs ||
      (isInPlaceAttempt &&
        (unmountedSeedVerifyingRef.current ||
          (editingId !== null && MODULE_UNVERIFIED_DATASET_IDS.has(editingId)))) ||
      MODULE_ACTIVE_INPLACE_PUTS.size > 0
    ) {
      return;
    }
    if (!forceCreateCopy && editingId && staleServerConflictIdRef.current === editingId) {
      onToastError(t.tabDatasetStudio, t.dsServerConflictErr);
      return;
    }
    starterAbortRef.current?.abort();
    starterAbortRef.current = null;
    validateAbortRef.current?.abort();
    validateAbortRef.current = null;
    setLoadingStarter(false);

    const hasPendingNumError = Object.values(numErrors).some(Boolean);
    if (hasPendingNumError) {
      onToastError(t.dsInvalidBadge, t.dsNumberFormatErr);
      return;
    }
    const check = validateDatasetLocally(dsFormat, jsonlText, lang);
    setValidation(check);
    if (!check.valid) {
      onToastError(t.dsInvalidBadge, check.errors[0]?.message);
      return;
    }

    const snapshotText = jsonlText;
    const snapshotFormat = dsFormat;
    const rawNameAtSubmit = dsName;
    const targetEditId = editingId;
    const isInPlaceUpdate = Boolean(targetEditId && !forceCreateCopy);
    const saveSwitchEpoch = docSwitchEpochRef.current;
    const saveCreateEpoch = createDiscardEpochRef.current;
    const saveContentGen = ++editorGenerationRef.current;
    const saveSeq = ++saveReqSeqRef.current;
    const baseName = dsName.trim() || `dataset-${snapshotFormat}`;
    const cleanName = forceCreateCopy ? `${baseName}-copy` : baseName;

    setSavingDs(true);

    // NEW-19 & OCC: Execute in-place PUTs via the module-level registry (with OCC expected_updated_at / expected_sha256)!
    if (isInPlaceUpdate && targetEditId) {
      const baseSnap = cleanSnapshotRef.current;
      const expectedUpdatedAt =
        baseSnap.id === targetEditId && typeof baseSnap.updatedAt === 'number'
          ? baseSnap.updatedAt
          : null;
      const expectedSha256 =
        baseSnap.id === targetEditId &&
        typeof baseSnap.sha256 === 'string' &&
        baseSnap.sha256.length > 0
          ? baseSnap.sha256
          : null;

      moduleInPlacePutSeq += 1;
      const putEntry: ModulePendingInPlacePut = {
        seq: moduleInPlacePutSeq,
        originInstanceId: instanceIdRef.current,
        saveSwitchEpoch,
        saveContentGen,
        datasetId: targetEditId,
        rawNameAtSubmit,
        submittedName: cleanName,
        submittedFormat: snapshotFormat,
        submittedText: snapshotText,
        preUpdateCleanSnapshot: baseSnap,
        discarded: false,
      };
      MODULE_ACTIVE_INPLACE_PUTS.set(targetEditId, putEntry);
      notifyModulePutStateListeners();

      api
        .updateDataset(targetEditId, {
          name: cleanName,
          format: snapshotFormat,
          content_text: snapshotText,
          ...(expectedUpdatedAt !== null ? { expected_updated_at: expectedUpdatedAt } : {}),
          ...(expectedSha256 !== null ? { expected_sha256: expectedSha256 } : {}),
        })
        .then((saved) => {
          if (MODULE_ACTIVE_INPLACE_PUTS.get(targetEditId)?.seq === putEntry.seq) {
            MODULE_ACTIVE_INPLACE_PUTS.delete(targetEditId);
          }
          modulePutSettleClock += 1;
          if (!MOUNTED_LEARN_INSTANCE_IDS.has(putEntry.originInstanceId)) {
            MODULE_UNVERIFIED_DATASET_IDS.set(saved.id, modulePutSettleClock);
            moduleLastUnmountedReconcile = {
              saved,
              format: snapshotFormat,
              text: snapshotText,
              settledAtClock: modulePutSettleClock,
            };
          }
          MODULE_COMMITTED_DATASET_OVERRIDES.set(saved.id, {
            item: {
              ...saved,
              name: saved.name,
              format: snapshotFormat,
              content_text: snapshotText,
            },
            settledAtClock: modulePutSettleClock,
          });
          notifyModulePutStateListeners();
          if (MODULE_PUT_EVENT_LISTENERS.size > 0) {
            for (const listener of Array.from(MODULE_PUT_EVENT_LISTENERS)) {
              listener({ kind: 'resolved', entry: putEntry, saved });
            }
          }
        })
        .catch((error: unknown) => {
          if (MODULE_ACTIVE_INPLACE_PUTS.get(targetEditId)?.seq === putEntry.seq) {
            MODULE_ACTIVE_INPLACE_PUTS.delete(targetEditId);
          }
          notifyModulePutStateListeners();
          for (const listener of Array.from(MODULE_PUT_EVENT_LISTENERS)) {
            listener({ kind: 'rejected', entry: putEntry, error });
          }
        });
      return;
    }

    try {
      const saved = await api.createDataset({
        name: cleanName,
        format: snapshotFormat,
        content_text: snapshotText,
      });

      const sameDocument = saveSwitchEpoch === docSwitchEpochRef.current;
      const canCommitCreated = sameDocument && saveCreateEpoch === createDiscardEpochRef.current;
      const hasRemoteInvalid =
        saved.invalid_rows > 0 ||
        Boolean(saved.validation_errors && saved.validation_errors.length > 0);
      const remoteValidationObj: DatasetValidationResult | null = hasRemoteInvalid
        ? {
            valid: false,
            total_rows: saved.row_count,
            valid_rows: saved.valid_rows,
            invalid_rows: saved.invalid_rows,
            errors: (saved.validation_errors ?? []).map((e) => ({
              line: e.line,
              message: localizeRemoteValidationMessage(e.message, e.line, lang),
            })),
          }
        : null;

      let committedValidationGen: number | null = null;

      if (canCommitCreated) {
        if (!MODULE_UNVERIFIED_DATASET_IDS.has(saved.id)) {
          moduleLastUnmountedReconcile = null;
        }
        staleServerConflictIdRef.current = null;
        currentEditingIdRef.current = saved.id;
        syncSeedVerifyingForId(saved.id);
        setEditingId(saved.id);
        if (currentDsNameRef.current === rawNameAtSubmit) {
          setDsName(saved.name);
        }
        commitCleanSnapshot({
          id: saved.id,
          name: saved.name,
          format: snapshotFormat,
          text: snapshotText,
          updatedAt: extractDatasetUpdatedAt(saved),
          sha256: extractDatasetSha256(saved),
        });
        if (saveContentGen === editorGenerationRef.current) {
          const pendingValCtrl = validateAbortRef.current as AbortController | null;
          pendingValCtrl?.abort();
          validateAbortRef.current = null;
          committedValidationGen = ++editorGenerationRef.current;
          if (remoteValidationObj) {
            remoteValidationOverrideRef.current = {
              format: snapshotFormat,
              text: snapshotText,
              result: remoteValidationObj,
            };
            setValidation(remoteValidationObj);
          }
        }
      }

      await refreshSavedDatasets();

      if (!canCommitCreated) {
        return;
      }

      if (remoteValidationObj) {
        // NEW-21: Never re-apply obsolete remote validation errors if the user edited content during refresh!
        if (
          committedValidationGen !== null &&
          editorGenerationRef.current === committedValidationGen
        ) {
          setValidation(remoteValidationObj);
          onToastError(t.dsInvalidBadge, remoteValidationObj.errors[0]?.message);
        }
      } else {
        onToastSuccess(t.toastDatasetSaved);
      }
    } catch (err) {
      const shouldReportErr =
        saveSwitchEpoch === docSwitchEpochRef.current &&
        saveCreateEpoch === createDiscardEpochRef.current;
      if (shouldReportErr) {
        onToastError(t.tabDatasetStudio, err instanceof Error ? err.message : undefined);
      }
    } finally {
      if (saveSeq === saveReqSeqRef.current && MODULE_ACTIVE_INPLACE_PUTS.size === 0) {
        setInPlaceSettling(false);
        setSavingDs(false);
      }
    }
  };

  const handleConfirmDeleteSavedDataset = async () => {
    if (!pendingDeleteDs || deletingDsBusy || MODULE_ACTIVE_INPLACE_PUTS.size > 0) return;
    const target = pendingDeleteDs;
    setDeletingDsBusy(true);
    try {
      await api.deleteDataset(target.id);
      MODULE_COMMITTED_DATASET_OVERRIDES.delete(target.id);
      MODULE_UNVERIFIED_DATASET_IDS.delete(target.id);
      // Clear editingId & cleanSnapshot.id ONLY AFTER backend confirms deletion!
      if (editingId === target.id) {
        docSwitchEpochRef.current += 1;
        createDiscardEpochRef.current += 1;
        setInPlaceSettling(false);
        setEditingId(null);
      }
      commitCleanSnapshot((prev) => (prev.id === target.id ? { ...prev, id: null } : prev));
      setPendingDeleteDs(null);
      onToastSuccess(t.toastDatasetDeleted);
      await refreshSavedDatasets();
    } catch (err) {
      onToastError(t.dsDeleteFailedErr, err instanceof Error ? err.message : undefined);
    } finally {
      setDeletingDsBusy(false);
    }
  };

  const handleExportCurrentJsonl = () => {
    const blob = new Blob([jsonlText], { type: 'application/jsonl;charset=utf-8' });
    triggerBlobDownload(blob, `${(dsName.trim() || 'dataset').replace(/\s+/g, '_')}.jsonl`);
  };

  const handleDeleteCardRow = useCallback(
    (deletedLineIndex: number) => {
      if (inPlaceDiscardSettlingRef.current) return;
      bumpEditorMutation();
      setJsonlText((prev) => deleteSingleJsonlLine(prev, deletedLineIndex));
      setNumDrafts((prev) => reindexRowFieldMap(prev, deletedLineIndex));
      setNumErrors((prev) => reindexRowFieldMap(prev, deletedLineIndex));
    },
    [bumpEditorMutation]
  );

  const handleAppendRecordCard = () => {
    if (inPlaceDiscardSettlingRef.current) return;
    bumpEditorMutation();
    const newRecord: Record<string, unknown> =
      dsFormat === 'sharegpt'
        ? {
            conversations: [
              { from: 'human', value: t.dsDraftPromptSample },
              { from: 'gpt', value: t.dsDraftAnswerSample },
            ],
          }
        : dsFormat === 'jsonl'
          ? {
              id: allCards.length + 1,
              verified: true,
              prompt: t.dsDraftPromptSample,
              completion: t.dsDraftAnswerSample,
            }
          : {
              instruction: t.dsDraftPromptSample,
              input: '',
              output: t.dsDraftAnswerSample,
            };
    setJsonlText((prev) => appendJsonlRecord(prev, newRecord));
  };

  // NEW-6, NEW-15, NEW-16, NEW-17 & NEW-18: Route both pointer and keyboard Learn sub-tab transitions through the Cancel-first
  // dirty-editor guard, reading authoritative `cleanSnapshotRef.current` AT CONFIRMATION TIME (NEW-17), detaching
  // in-flight new/copy creates (NEW-15), and locking all editor mutations until any discarded in-place update settles (NEW-16/NEW-18)!
  const requestTabSwitch = (nextTab: LearnTab, focusAfter = false) => {
    if (nextTab === tab) {
      if (focusAfter) {
        tabBtnRefs.current[nextTab]?.focus();
      }
      return;
    }
    if (tab === 'dataset' && isEditorDirty) {
      setPendingDocTransition(() => () => {
        createDiscardEpochRef.current += 1;
        bumpEditorMutation();
        if (MODULE_ACTIVE_INPLACE_PUTS.size > 0) {
          for (const activeEntry of MODULE_ACTIVE_INPLACE_PUTS.values()) {
            activeEntry.discarded = true;
          }
          setInPlaceSettling(true);
        } else {
          saveReqSeqRef.current += 1;
          setInPlaceSettling(false);
          setSavingDs(false);
        }
        const latestClean = cleanSnapshotRef.current;
        currentEditingIdRef.current = latestClean.id;
        syncSeedVerifyingForId(latestClean.id);
        if (!unmountedSeedVerifyingRef.current) {
          staleServerConflictIdRef.current = null;
        }
        setEditingId(latestClean.id);
        setDsName(latestClean.name);
        setDsFormat(latestClean.format);
        setJsonlText(latestClean.text);
        commitCleanSnapshot(latestClean);
        setNumDrafts({});
        setNumErrors({});
        const srvMatch =
          latestClean.id !== null
            ? savedDatasetsRef.current.find((item) => item.id === latestClean.id)
            : undefined;
        const remoteVal =
          srvMatch && srvMatch.content_text === latestClean.text
            ? buildRemoteValidationResult(srvMatch, currentLangRef.current)
            : null;
        if (remoteVal) {
          remoteValidationOverrideRef.current = {
            format: latestClean.format,
            text: latestClean.text,
            result: remoteVal,
          };
          setValidation(remoteVal);
        } else {
          remoteValidationOverrideRef.current = null;
          setValidation(
            validateDatasetLocally(latestClean.format, latestClean.text, currentLangRef.current)
          );
        }
        setTab(nextTab);
        if (focusAfter) {
          window.requestAnimationFrame(() => {
            tabBtnRefs.current[nextTab]?.focus();
          });
        }
      });
      return;
    }
    setTab(nextTab);
    if (focusAfter) {
      tabBtnRefs.current[nextTab]?.focus();
    }
  };

  const handleTabKeyDown = (e: React.KeyboardEvent, currentTab: LearnTab) => {
    const idx = TAB_ORDER.indexOf(currentTab);
    let nextTab: LearnTab | null = null;
    if (e.key === 'ArrowRight') {
      nextTab = TAB_ORDER[(idx + 1) % TAB_ORDER.length]!;
    } else if (e.key === 'ArrowLeft') {
      nextTab = TAB_ORDER[(idx - 1 + TAB_ORDER.length) % TAB_ORDER.length]!;
    } else if (e.key === 'Home') {
      nextTab = TAB_ORDER[0]!;
    } else if (e.key === 'End') {
      nextTab = TAB_ORDER[TAB_ORDER.length - 1]!;
    }
    if (nextTab) {
      e.preventDefault();
      requestTabSwitch(nextTab, true);
    }
  };

  const formatParamsCount = (n: number) => {
    if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
    if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
    return n.toLocaleString();
  };

  return (
    <div className="space-y-6" data-testid="learn-view">
      {/* Header + Simulation · 0 CU Badge */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-xl sm:text-2xl font-bold text-lab-primary">{t.learnTitle}</h1>
            <span
              data-testid="sim-zero-cu-badge"
              className="badge-emerald text-xs font-mono font-bold px-3 py-1 rounded-full inline-flex items-center gap-1.5"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>{t.simZeroCuBadge}</span>
            </span>
          </div>
          <p className="text-xs sm:text-sm text-lab-secondary mt-1">{t.learnDesc}</p>
        </div>
      </div>

      {/* WAI-ARIA Compliant 4-Item Tablist (roving tabIndex + ArrowLeft/Right/Home/End + aria-controls) */}
      <div
        role="tablist"
        aria-label={t.learnTitle}
        className="grid grid-cols-2 lg:grid-cols-4 gap-2"
      >
        {(
          [
            { id: 'lora', label: t.tabLoraLab, icon: Layers, testId: 'tab-lora' },
            { id: 'vram', label: t.tabVramCalc, icon: Cpu, testId: 'tab-vram' },
            { id: 'diffusion', label: t.tabDiffusionLab, icon: Film, testId: 'tab-diffusion' },
            { id: 'dataset', label: t.tabDatasetStudio, icon: Database, testId: 'tab-dataset' },
          ] as const
        ).map((item) => {
          const Icon = item.icon;
          const active = tab === item.id;
          return (
            <button
              key={item.id}
              ref={(el) => {
                tabBtnRefs.current[item.id] = el;
              }}
              id={`learn-tab-${item.id}`}
              type="button"
              role="tab"
              tabIndex={active ? 0 : -1}
              aria-selected={active}
              aria-controls={`learn-panel-${item.id}`}
              data-testid={item.testId}
              onClick={() => requestTabSwitch(item.id, false)}
              onKeyDown={(e) => handleTabKeyDown(e, item.id)}
              className={`min-h-11 px-3.5 py-2.5 rounded-xl text-xs sm:text-sm font-semibold inline-flex items-center justify-center gap-2 transition-colors ${
                active ? 'btn-primary-cyan' : 'lab-surface text-lab-secondary hover:text-lab-primary'
              }`}
            >
              <Icon className="w-4 h-4 shrink-0" />
              <span className="truncate">{item.label}</span>
            </button>
          );
        })}
      </div>

      {/* TAB 1: LoRA Lab (panel container always mounted so aria-controls resolves 4/4!) */}
      <div
        id="learn-panel-lora"
        role="tabpanel"
        aria-labelledby="learn-tab-lora"
        hidden={tab !== 'lora'}
        className={tab === 'lora' ? 'grid grid-cols-1 lg:grid-cols-12 gap-5' : 'hidden'}
        data-testid="panel-lora"
      >
        {tab === 'lora' && (
          <>
          <div className="lg:col-span-6 lab-surface rounded-xl p-5 space-y-3">
            <div className="space-y-2">
              <div className="text-xs font-semibold text-lab-secondary">{t.loraPresetsLabel}</div>
              <div className="flex flex-wrap gap-2">
                {LORA_PRESETS.map((p) => (
                  <button
                    key={p.label}
                    type="button"
                    onClick={() => {
                      setHiddenSize(p.hidden);
                      setNumLayers(p.layers);
                    }}
                    className={`min-h-11 px-3 rounded-lg text-xs font-mono font-semibold ${
                      hiddenSize === p.hidden && numLayers === p.layers
                        ? 'btn-primary-cyan'
                        : 'btn-surface'
                    }`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            {/* First range slider on LoRA tab: Rank r (1..128) */}
            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="lora-rank-slider" className="font-semibold text-lab-primary">
                  {t.loraRank}
                </label>
                <span className="font-mono tabular-nums font-bold text-accent-cyan">r = {rank}</span>
              </div>
              <input
                id="lora-rank-slider"
                data-testid="lora-rank-slider"
                type="range"
                min={1}
                max={128}
                step={1}
                value={rank}
                onChange={(e) => setRank(Number(e.target.value))}
                className="lab-range"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="lora-alpha-slider" className="font-semibold text-lab-primary">
                  {t.loraAlpha}
                </label>
                <span className="font-mono tabular-nums font-bold text-accent-emerald">
                  α = {alpha}
                </span>
              </div>
              <input
                id="lora-alpha-slider"
                type="range"
                min={4}
                max={256}
                step={4}
                value={alpha}
                onChange={(e) => setAlpha(Number(e.target.value))}
                className="lab-range"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="lora-modules-slider" className="font-semibold text-lab-primary">
                  {t.loraTargetModules}
                </label>
                <span className="font-mono tabular-nums font-bold text-lab-primary">
                  {targetModules} {t.loraModulesUnit}
                </span>
              </div>
              <input
                id="lora-modules-slider"
                type="range"
                min={1}
                max={7}
                step={1}
                value={targetModules}
                onChange={(e) => setTargetModules(Number(e.target.value))}
                className="lab-range"
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="lora-hidden-slider" className="text-lab-secondary">
                    {t.loraHiddenSize}
                  </label>
                  <span className="font-mono tabular-nums">{hiddenSize}</span>
                </div>
                <input
                  id="lora-hidden-slider"
                  type="range"
                  min={1024}
                  max={8192}
                  step={256}
                  value={hiddenSize}
                  onChange={(e) => setHiddenSize(Number(e.target.value))}
                  className="lab-range"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="lora-layers-slider" className="text-lab-secondary">
                    {t.loraNumLayers}
                  </label>
                  <span className="font-mono tabular-nums">{numLayers}</span>
                </div>
                <input
                  id="lora-layers-slider"
                  type="range"
                  min={12}
                  max={80}
                  step={2}
                  value={numLayers}
                  onChange={(e) => setNumLayers(Number(e.target.value))}
                  className="lab-range"
                />
              </div>
            </div>
          </div>

          <div className="lg:col-span-6 lab-surface rounded-xl p-5 space-y-5">
            <div className="flex flex-col sm:flex-row items-center gap-5">
              <div className="relative w-36 h-36 shrink-0">
                <svg viewBox="0 0 120 120" className="w-full h-full -rotate-90">
                  <circle
                    cx="60"
                    cy="60"
                    r="48"
                    fill="none"
                    stroke="currentColor"
                    strokeOpacity="0.14"
                    strokeWidth="12"
                  />
                  <circle
                    cx="60"
                    cy="60"
                    r="48"
                    fill="none"
                    stroke="var(--chart-emerald)"
                    strokeWidth="12"
                    strokeLinecap="round"
                    strokeDasharray={`${(loraResult.reduction_pct / 100) * 301.6} 301.6`}
                  />
                </svg>
                <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
                  <span className="font-mono tabular-nums text-lg font-bold text-accent-emerald">
                    {loraResult.reduction_pct.toFixed(2)}%
                  </span>
                  <span className="text-[10px] text-lab-secondary px-2">{t.loraReductionPct}</span>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 w-full">
                <div className="lab-elevated rounded-xl p-3">
                  <div className="text-[11px] text-lab-secondary">{t.loraBaseParams}</div>
                  <div className="text-lg font-bold font-mono tabular-nums text-lab-primary mt-0.5">
                    {formatParamsCount(loraResult.base_params)}
                  </div>
                </div>
                <div className="lab-elevated rounded-xl p-3">
                  <div className="text-[11px] text-lab-secondary">{t.loraTrainableParams}</div>
                  <div
                    data-testid="lora-trainable-readout"
                    className="text-lg font-bold font-mono tabular-nums text-accent-cyan mt-0.5"
                  >
                    {formatParamsCount(loraResult.trainable_params)}
                  </div>
                </div>
                <div className="lab-elevated rounded-xl p-3">
                  <div className="text-[11px] text-lab-secondary">{t.loraAdapterMb}</div>
                  <div className="text-lg font-bold font-mono tabular-nums text-accent-emerald mt-0.5">
                    {loraResult.adapter_mb.toFixed(2)} MiB
                  </div>
                </div>
                <div className="lab-elevated rounded-xl p-3">
                  <div className="text-[11px] text-lab-secondary">{t.loraScalingFactor}</div>
                  <div className="text-lg font-bold font-mono tabular-nums text-accent-amber mt-0.5">
                    {loraResult.scaling_factor.toFixed(2)}×
                  </div>
                </div>
              </div>
            </div>

            <div className="space-y-2 text-xs font-mono">
              <div>
                <div className="flex justify-between mb-1">
                  <span className="text-lab-secondary">
                    {t.loraFrozenBarLabel} ({hiddenSize}×{hiddenSize})
                  </span>
                  <span>100%</span>
                </div>
                <div className="h-3 rounded-full lab-elevated overflow-hidden">
                  <div className="h-full bg-[#64748B] w-full" />
                </div>
              </div>
              <div>
                <div className="flex justify-between mb-1">
                  <span className="text-accent-cyan">
                    {t.loraAdapterBarLabel} ({hiddenSize}×{rank} × {rank}×{hiddenSize})
                  </span>
                  <span className="text-accent-cyan">
                    {Math.max(0.01, 100 - loraResult.reduction_pct).toFixed(2)}%
                  </span>
                </div>
                <div className="h-3 rounded-full lab-elevated overflow-hidden">
                  <div
                    className="h-full transition-all"
                    style={{
                      width: `${Math.min(100, Math.max(2, (100 - loraResult.reduction_pct) * 8))}%`,
                      backgroundColor: 'var(--chart-cyan)',
                    }}
                  />
                </div>
              </div>
            </div>

            <div className="lab-elevated rounded-xl p-3.5 space-y-1">
              <div className="text-xs font-bold text-accent-emerald">{t.loraExplainTitle}</div>
              <p className="text-xs text-lab-secondary leading-relaxed">{t.loraExplainBody}</p>
            </div>
          </div>
          </>
        )}
      </div>

      {/* TAB 2: Quantization & VRAM Calculator */}
      <div
        id="learn-panel-vram"
        role="tabpanel"
        aria-labelledby="learn-tab-vram"
        hidden={tab !== 'vram'}
        className={tab === 'vram' ? 'grid grid-cols-1 lg:grid-cols-12 gap-5' : 'hidden'}
        data-testid="panel-vram"
      >
        {tab === 'vram' && (
          <>
          <div className="lg:col-span-5 lab-surface rounded-xl p-5 space-y-3.5">
            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="vram-params-slider" className="font-semibold text-lab-primary">
                  {t.vramParamsB}
                </label>
                <span className="font-mono tabular-nums font-bold text-accent-cyan">{paramsB}B</span>
              </div>
              <input
                id="vram-params-slider"
                type="range"
                min={1}
                max={72}
                step={0.5}
                value={paramsB}
                onChange={(e) => setParamsB(Number(e.target.value))}
                className="lab-range"
              />
              <div className="flex flex-wrap gap-1.5 pt-0.5">
                {[3, 7, 8, 14, 32, 70].map((b) => (
                  <button
                    key={b}
                    type="button"
                    onClick={() => setParamsB(b)}
                    className={`min-h-11 min-w-11 px-2.5 rounded-lg font-mono text-xs ${
                      paramsB === b ? 'btn-primary-cyan' : 'btn-surface'
                    }`}
                  >
                    {b}B
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="text-xs font-semibold text-lab-primary">{t.vramPrecision}</div>
              <div className="grid grid-cols-4 gap-1.5">
                {(['nf4', 'int8', 'bf16', 'fp16'] as const).map((q) => (
                  <button
                    key={q}
                    type="button"
                    data-testid={`quant-${q}`}
                    onClick={() => setQuant(q)}
                    className={`min-h-11 rounded-lg font-mono text-xs font-bold uppercase ${
                      quant === q ? 'btn-primary-cyan' : 'btn-surface'
                    }`}
                  >
                    {q.toUpperCase()}
                  </button>
                ))}
              </div>
              {quant === 'bf16' && (
                <p className="text-[11px] text-accent-amber">{t.vramT4Bf16Note}</p>
              )}
            </div>

            <div className="space-y-1.5">
              <div className="text-xs font-semibold text-lab-primary">{t.vramWorkloadMode}</div>
              <div className="grid grid-cols-3 gap-1.5">
                {(
                  [
                    { id: 'lora', label: t.vramModeLora },
                    { id: 'inference', label: t.vramModeInference },
                    { id: 'full', label: t.vramModeFull },
                  ] as const
                ).map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setWorkloadMode(m.id)}
                    className={`min-h-11 px-2 rounded-lg text-xs font-semibold ${
                      workloadMode === m.id ? 'btn-primary-cyan' : 'btn-surface'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="vram-seq-slider" className="font-semibold text-lab-primary">
                  {t.vramSeqLen}
                </label>
                <span className="font-mono tabular-nums">
                  {seqLen} {t.vramTokensUnit}
                </span>
              </div>
              <input
                id="vram-seq-slider"
                type="range"
                min={512}
                max={32768}
                step={512}
                value={seqLen}
                onChange={(e) => setSeqLen(Number(e.target.value))}
                className="lab-range"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="vram-batch-slider" className="font-semibold text-lab-primary">
                  {t.vramBatchSize}
                </label>
                <span className="font-mono tabular-nums">
                  {t.vramBatchUnit} = {batchSize}
                </span>
              </div>
              <input
                id="vram-batch-slider"
                type="range"
                min={1}
                max={16}
                step={1}
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="lab-range"
              />
            </div>
          </div>

          <div className="lg:col-span-7 lab-surface rounded-xl p-5 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="text-xs text-lab-secondary">{t.vramTotalRequired}</div>
                <div
                  data-testid="vram-total-readout"
                  className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-lab-primary"
                >
                  {vramResult.total_gb.toFixed(2)} GB
                </div>
              </div>
              <div
                className={`px-3 py-1.5 rounded-xl font-mono text-xs font-bold ${
                  vramResult.recommended_gpu ? 'badge-cyan' : 'badge-rose'
                }`}
              >
                {t.vramBestPick}: {vramResult.recommended_gpu ?? t.vramNoGpuFits}
              </div>
            </div>

            <div className="space-y-2">
              <div className="text-xs font-semibold text-lab-secondary">{t.vramBreakdownTitle}</div>
              <svg viewBox="0 0 500 32" className="w-full h-8 rounded-lg overflow-hidden">
                {(() => {
                  const total = Math.max(0.01, vramResult.total_gb);
                  const parts = [
                    { val: vramResult.weights_gb, color: 'var(--chart-cyan)' },
                    { val: vramResult.kv_cache_gb, color: 'var(--chart-emerald)' },
                    { val: vramResult.gradients_gb, color: 'var(--chart-amber)' },
                    { val: vramResult.optimizer_gb, color: 'var(--chart-rose)' },
                    { val: vramResult.activations_gb, color: '#7C3AED' },
                  ];
                  let cursor = 0;
                  return parts.map((p, idx) => {
                    const w = (p.val / total) * 500;
                    const x = cursor;
                    cursor += w;
                    return (
                      <rect
                        key={idx}
                        x={x}
                        y={0}
                        width={Math.max(0, w)}
                        height={32}
                        fill={p.color}
                      />
                    );
                  });
                })()}
              </svg>

              <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-xs font-mono tabular-nums pt-1">
                {[
                  { label: t.vramWeights, val: vramResult.weights_gb, dot: 'bg-[#0284C7]' },
                  { label: t.vramKvCache, val: vramResult.kv_cache_gb, dot: 'bg-[#059669]' },
                  { label: t.vramGradients, val: vramResult.gradients_gb, dot: 'bg-[#D97706]' },
                  { label: t.vramOptimizer, val: vramResult.optimizer_gb, dot: 'bg-[#E11D48]' },
                  { label: t.vramActivations, val: vramResult.activations_gb, dot: 'bg-[#7C3AED]' },
                ].map((item) => (
                  <div key={item.label} className="lab-elevated rounded-lg p-2">
                    <div className="flex items-center gap-1.5 text-[11px] text-lab-secondary">
                      <span className={`w-2 h-2 rounded-full ${item.dot}`} />
                      <span className="truncate">{item.label}</span>
                    </div>
                    <div className="font-bold text-lab-primary mt-0.5">{item.val.toFixed(2)} GB</div>
                  </div>
                ))}
              </div>
            </div>

            <div className="space-y-2">
              <div className="text-xs font-semibold text-lab-secondary">{t.vramMatrixTitle}</div>
              <div className="grid grid-cols-1 sm:grid-cols-5 gap-2.5">
                {vramResult.gpu_compat.map((gpu) => {
                  const badge =
                    gpu.status === 'fits'
                      ? 'badge-emerald'
                      : gpu.status === 'tight'
                        ? 'badge-amber'
                        : 'badge-rose';
                  const statusLabel =
                    gpu.status === 'fits'
                      ? t.fitFits
                      : gpu.status === 'tight'
                        ? t.fitTight
                        : t.fitInsufficient;
                  return (
                    <div key={gpu.id} className="lab-elevated rounded-xl p-3 space-y-1.5">
                      <div className="flex items-center justify-between font-mono">
                        <span className="font-bold text-sm text-lab-primary">{gpu.id}</span>
                        <span className="text-xs text-lab-secondary">{gpu.vram_gb}GB</span>
                      </div>
                      <div>
                        <span
                          className={`text-[11px] font-semibold px-2 py-0.5 rounded-full ${badge}`}
                        >
                          {statusLabel}
                        </span>
                      </div>
                      <div className="text-[11px] font-mono tabular-nums text-lab-secondary">
                        {gpu.headroom_gb >= 0
                          ? `+${gpu.headroom_gb.toFixed(1)} GB`
                          : `${gpu.headroom_gb.toFixed(1)} GB`}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
          </>
        )}
      </div>

      {/* TAB 3: Diffusion & Video Lab */}
      <div
        id="learn-panel-diffusion"
        role="tabpanel"
        aria-labelledby="learn-tab-diffusion"
        hidden={tab !== 'diffusion'}
        className={tab === 'diffusion' ? 'grid grid-cols-1 lg:grid-cols-12 gap-5' : 'hidden'}
        data-testid="panel-diffusion"
      >
        {tab === 'diffusion' && (
          <>
          <div className="lg:col-span-5 lab-surface rounded-xl p-5 space-y-3.5">
            {/* First range slider on Diffusion tab: Steps (4..60) */}
            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="diff-steps-slider" className="font-semibold text-lab-primary">
                  {t.diffSteps}
                </label>
                <span className="font-mono tabular-nums font-bold text-accent-cyan">
                  {diffSteps}
                </span>
              </div>
              <input
                id="diff-steps-slider"
                type="range"
                min={4}
                max={60}
                step={1}
                value={diffSteps}
                onChange={(e) => setDiffSteps(Number(e.target.value))}
                className="lab-range"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="diff-cfg-slider" className="font-semibold text-lab-primary">
                  {t.diffCfg}
                </label>
                <span className="font-mono tabular-nums font-bold text-accent-emerald">
                  {diffCfg.toFixed(1)}
                </span>
              </div>
              <input
                id="diff-cfg-slider"
                type="range"
                min={1}
                max={15}
                step={0.5}
                value={diffCfg}
                onChange={(e) => setDiffCfg(Number(e.target.value))}
                className="lab-range"
              />
            </div>

            <div className="space-y-1.5">
              <div className="text-xs font-semibold text-lab-primary">{t.diffResolution}</div>
              <div className="grid grid-cols-2 gap-1.5">
                {RESOLUTIONS.map((r, i) => (
                  <button
                    key={r.label}
                    type="button"
                    onClick={() => setResIdx(i)}
                    className={`min-h-11 px-3 rounded-lg font-mono text-xs ${
                      resIdx === i ? 'btn-primary-cyan' : 'btn-surface'
                    }`}
                  >
                    {r.label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="diff-frames-slider" className="font-semibold text-lab-primary">
                  {t.diffFrames}
                </label>
                <span className="font-mono tabular-nums font-bold text-accent-amber">
                  {diffFrames === 1
                    ? `1 (${t.diffSingleImageUnit})`
                    : `${diffFrames} ${t.diffFramesUnit}`}
                </span>
              </div>
              <input
                id="diff-frames-slider"
                type="range"
                min={1}
                max={97}
                step={8}
                value={diffFrames}
                onChange={(e) => setDiffFrames(Number(e.target.value))}
                className="lab-range"
              />
            </div>
          </div>

          <div className="lg:col-span-7 lab-surface rounded-xl p-5 space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 font-mono tabular-nums">
              <div className="lab-elevated rounded-xl p-3">
                <div className="text-xs text-lab-secondary">{t.diffPeakVram}</div>
                <div className="text-xl font-bold text-accent-cyan mt-0.5">
                  {diffResult.vramGb.toFixed(1)} GB
                </div>
              </div>
              <div className="lab-elevated rounded-xl p-3">
                <div className="text-xs text-lab-secondary">{t.diffEstTimeL4}</div>
                <div className="text-xl font-bold text-accent-emerald mt-0.5">
                  ~{diffResult.estSecondsL4.toFixed(1)}
                  {t.secondsUnit}
                </div>
              </div>
              <div className="lab-elevated rounded-xl p-3">
                <div className="text-xs text-lab-secondary">{t.diffLatentShape}</div>
                <div className="text-sm font-bold text-lab-primary mt-1 break-anywhere">
                  {diffResult.latentShape}
                </div>
              </div>
            </div>

            <div className="lab-elevated rounded-xl p-4 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-lab-primary">{t.diffCurveTitle}</span>
                <div className="flex items-center gap-3 font-mono">
                  <span className="text-accent-rose">● {t.diffNoiseCurve}</span>
                  <span className="text-accent-emerald">● {t.diffDetailCurve}</span>
                </div>
              </div>

              <svg viewBox="0 0 460 150" className="w-full h-40">
                <line x1="20" y1="20" x2="440" y2="20" stroke="currentColor" strokeOpacity="0.1" />
                <line x1="20" y1="75" x2="440" y2="75" stroke="currentColor" strokeOpacity="0.1" />
                <line x1="20" y1="130" x2="440" y2="130" stroke="currentColor" strokeOpacity="0.15" />
                {(() => {
                  const pts = diffResult.curve;
                  if (pts.length < 2) return null;
                  const noisePath = pts
                    .map((p, idx) => {
                      const x = 20 + (idx / (pts.length - 1)) * 420;
                      const y = 130 - (p.noisePct / 100) * 110;
                      return `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
                    })
                    .join(' ');
                  const detailPath = pts
                    .map((p, idx) => {
                      const x = 20 + (idx / (pts.length - 1)) * 420;
                      const y = 130 - (p.detailPct / 100) * 110;
                      return `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
                    })
                    .join(' ');
                  return (
                    <>
                      <path d={noisePath} fill="none" stroke="var(--chart-rose)" strokeWidth="2.5" />
                      <path
                        d={detailPath}
                        fill="none"
                        stroke="var(--chart-emerald)"
                        strokeWidth="2.5"
                      />
                    </>
                  );
                })()}
              </svg>
            </div>

            <div
              className={`rounded-xl px-3.5 py-2.5 text-xs font-medium ${
                diffResult.cfgWarning === 'optimal' ? 'badge-emerald' : 'badge-amber'
              }`}
            >
              {diffResult.cfgWarning === 'low'
                ? t.diffCfgLowWarn
                : diffResult.cfgWarning === 'high'
                  ? t.diffCfgHighWarn
                  : t.diffCfgOptimal}
            </div>

            <div className="text-[11px] text-lab-secondary">{t.diffBenchmarkNote}</div>

            <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-xs font-mono tabular-nums">
              {CANONICAL_GPUS.map((g) => (
                <div key={g.id} className="lab-elevated rounded-lg p-2.5">
                  <div className="text-lab-secondary font-bold">{g.id}</div>
                  <div className="text-accent-cyan mt-0.5">
                    {formatCu(diffResult.cuCostByGpu[g.id])} CU
                  </div>
                </div>
              ))}
            </div>
          </div>
          </>
        )}
      </div>

      {/* TAB 4: Token-Lossless Dataset JSONL Visual Studio */}
      <div
        id="learn-panel-dataset"
        role="tabpanel"
        aria-labelledby="learn-tab-dataset"
        hidden={tab !== 'dataset'}
        className={tab === 'dataset' ? 'space-y-5' : 'hidden'}
        data-testid="panel-dataset"
      >
        {tab === 'dataset' && (
          <>
          {/* Toolbar */}
          <div className="lab-surface rounded-xl p-4 flex flex-col gap-3">
            <div className="flex flex-col sm:flex-row sm:flex-wrap items-stretch sm:items-center justify-between gap-2.5">
              <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2.5 flex-1 min-w-0">
                <select
                  value={dsFormat}
                  disabled={savingDs || loadingStarter || inPlaceDiscardSettling}
                  aria-label={t.dsFormatLabel}
                  data-testid="dataset-format-select"
                  onChange={(e) => {
                    if (inPlaceDiscardSettlingRef.current) return;
                    bumpEditorMutation();
                    setDsFormat(e.target.value as DatasetFormat);
                  }}
                  className="min-h-11 px-3 rounded-lg lab-elevated text-xs font-mono font-bold text-lab-primary shrink-0"
                >
                  <option value="alpaca">Alpaca JSONL</option>
                  <option value="sharegpt">ShareGPT JSONL</option>
                  <option value="jsonl">Generic JSONL</option>
                </select>

                <input
                  type="text"
                  value={dsName}
                  disabled={savingDs || loadingStarter || inPlaceDiscardSettling}
                  onChange={(e) => {
                    if (inPlaceDiscardSettlingRef.current) return;
                    bumpEditorMutation();
                    setDsName(e.target.value);
                  }}
                  placeholder={t.dsNamePlaceholder}
                  aria-label={t.dsNameLabel}
                  data-testid="dataset-name-input"
                  className="min-h-11 px-3.5 rounded-lg lab-elevated text-xs font-mono text-lab-primary flex-1 min-w-0 sm:min-w-[260px] lg:min-w-[300px]"
                />

                <span
                  className={`text-[11px] font-semibold px-2.5 py-1 rounded-full self-start sm:self-center shrink-0 ${
                    editingId ? 'badge-cyan' : 'lab-elevated text-lab-secondary'
                  }`}
                >
                  {editingId ? t.dsEditingSavedBadge : t.dsUnsavedDraftBadge}
                </span>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={savingDs || loadingStarter || inPlaceDiscardSettling || hasModuleActivePut}
                data-testid="new-draft-dataset-btn"
                onClick={() => runWithDirtyCheck(executeNewDraft)}
                className="btn-surface min-h-11 px-3 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5"
              >
                <FilePlus2 className="w-3.5 h-3.5 text-accent-cyan" />
                <span>{t.dsNewBlankBtn}</span>
              </button>

              <button
                type="button"
                disabled={savingDs || loadingStarter || inPlaceDiscardSettling || hasModuleActivePut}
                data-testid="load-starter-btn"
                onClick={() => runWithDirtyCheck(() => void executeLoadStarter())}
                className="btn-surface min-h-11 px-3 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5"
              >
                <Sparkles className="w-3.5 h-3.5 text-accent-cyan" />
                <span>{t.dsLoadStarterBtn}</span>
              </button>

              <button
                type="button"
                disabled={savingDs || loadingStarter || inPlaceDiscardSettling || hasModuleActivePut}
                data-testid="validate-dataset-btn"
                onClick={handleValidateNow}
                className="btn-surface min-h-11 px-3 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5"
              >
                <CheckCircle2 className="w-3.5 h-3.5 text-accent-emerald" />
                <span>{t.dsValidateBtn}</span>
              </button>

              <button
                type="button"
                disabled={
                  savingDs ||
                  loadingStarter ||
                  inPlaceDiscardSettling ||
                  hasModuleActivePut ||
                  unmountedSeedVerifying ||
                  (editingId !== null && MODULE_UNVERIFIED_DATASET_IDS.has(editingId))
                }
                data-testid="save-dataset-btn"
                onClick={() => void persistDataset(false)}
                className="btn-primary-cyan min-h-11 px-3.5 rounded-lg text-xs inline-flex items-center gap-1.5"
              >
                <Save className="w-3.5 h-3.5" />
                <span>{editingId ? t.dsUpdateBackendBtn : t.dsSaveBackendBtn}</span>
              </button>

              {editingId && (
                <button
                  type="button"
                  disabled={
                    savingDs || loadingStarter || inPlaceDiscardSettling || hasModuleActivePut
                  }
                  data-testid="save-as-dataset-btn"
                  onClick={() => void persistDataset(true)}
                  className="btn-surface min-h-11 px-3 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5"
                >
                  <CopyPlus className="w-3.5 h-3.5 text-accent-cyan" />
                  <span>{t.dsSaveAsNewBtn}</span>
                </button>
              )}

              <button
                type="button"
                onClick={handleExportCurrentJsonl}
                data-testid="export-jsonl-btn"
                className="btn-surface min-h-11 px-3 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5"
              >
                <Download className="w-3.5 h-3.5" />
                <span>{t.dsExportBtn}</span>
              </button>
            </div>
          </div>

          {/* Validation Status & Clickable Line Error Badges */}
          <div className="lab-surface rounded-xl p-4 space-y-3" data-testid="dataset-validation-box">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2">
                {validation.valid ? (
                  <span className="badge-emerald px-3 py-1 rounded-full font-semibold inline-flex items-center gap-1.5">
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    <span>{t.dsValidBadge}</span>
                  </span>
                ) : (
                  <span className="badge-rose px-3 py-1 rounded-full font-semibold inline-flex items-center gap-1.5">
                    <AlertCircle className="w-3.5 h-3.5" />
                    <span>
                      {t.dsInvalidBadge} ({validation.errors.length})
                    </span>
                  </span>
                )}
              </div>

              <span className="font-mono tabular-nums text-lab-secondary">
                {t.dsRowsSummary}: <strong>{validation.valid_rows}</strong> / {validation.total_rows}
              </span>
            </div>

            {validation.errors.length > 0 && (
              <div className="space-y-2">
                <div className="text-xs text-lab-secondary">{t.dsClickErrorHint}</div>
                <div className="flex flex-wrap gap-2">
                  {validation.errors.map((err, idx) => (
                    <button
                      key={`${err.line}-${idx}`}
                      type="button"
                      data-testid={`line-error-badge-${err.line}`}
                      onClick={() => handleJumpToLine(err.line)}
                      className="badge-rose min-h-11 px-3 py-1.5 rounded-lg text-xs font-mono text-left inline-flex items-center gap-1.5"
                    >
                      <strong>
                        {t.dsLinePrefix}
                        {err.line}
                        {t.dsLineSuffix}:
                      </strong>
                      <span className="break-anywhere">{err.message}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Dual Pane: Raw JSONL Monospace Editor (FIRST textarea in DOM!) + Token-Lossless Visual Cards */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="lab-surface rounded-xl p-4 flex flex-col gap-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-bold text-lab-primary">
                  {t.dsRawEditorTitle} ({dsFormat})
                </span>
                <span className="font-mono tabular-nums text-lab-muted">
                  {jsonlText.split('\n').length} {t.dsLinesUnit}
                </span>
              </div>
              <textarea
                ref={editorRef}
                value={jsonlText}
                disabled={inPlaceDiscardSettling}
                readOnly={inPlaceDiscardSettling}
                onChange={(e) => {
                  if (inPlaceDiscardSettlingRef.current) return;
                  bumpEditorMutation();
                  setJsonlText(e.target.value);
                  setNumDrafts({});
                  setNumErrors({});
                }}
                rows={15}
                spellCheck={false}
                aria-label={t.dsRawEditorTitle}
                data-testid="dataset-jsonl-editor"
                className="w-full flex-1 p-3.5 rounded-xl lab-canvas font-mono text-xs leading-relaxed text-lab-primary resize-y"
              />
            </div>

            <div className="lab-surface rounded-xl p-4 flex flex-col gap-3 max-h-[500px] overflow-y-auto">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-bold text-lab-primary">
                  {t.dsModeSplit} ({allCards.length})
                </span>
                <div className="flex items-center gap-1.5">
                  {totalCardPages > 1 && (
                    <div className="flex items-center gap-1 font-mono text-xs">
                      <button
                        type="button"
                        disabled={safeCardPage === 0}
                        onClick={() => setCardPage((p) => Math.max(0, p - 1))}
                        className="btn-surface min-h-11 min-w-11 rounded-lg"
                      >
                        ‹
                      </button>
                      <span className="px-1 tabular-nums">
                        {safeCardPage + 1}/{totalCardPages}
                      </span>
                      <button
                        type="button"
                        disabled={safeCardPage >= totalCardPages - 1}
                        onClick={() => setCardPage((p) => Math.min(totalCardPages - 1, p + 1))}
                        className="btn-surface min-h-11 min-w-11 rounded-lg"
                      >
                        ›
                      </button>
                    </div>
                  )}
                  <button
                    type="button"
                    disabled={inPlaceDiscardSettling}
                    onClick={handleAppendRecordCard}
                    className="btn-surface min-h-11 px-3 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5"
                  >
                    <Plus className="w-3.5 h-3.5 text-accent-cyan" />
                    <span>{t.dsAddRowBtn}</span>
                  </button>
                </div>
              </div>

              {visibleCards.map((card) => {
                const { lineIndex, lineNo, span } = card;
                const props = span.properties ?? [];
                const lineHasDupKeys = hasDuplicateKeys(span);
                const convProp = findPropSpan(span, 'conversations');
                const turnsHaveDupKeys = Boolean(
                  convProp?.value.elements?.some(
                    (el) => el.kind === 'object' && hasDuplicateKeys(el)
                  )
                );
                const isShareGptCard =
                  dsFormat === 'sharegpt' &&
                  !lineHasDupKeys &&
                  !turnsHaveDupKeys &&
                  convProp !== undefined &&
                  convProp.value.kind === 'array';

                if (isShareGptCard && convProp) {
                  const turnElems = convProp.value.elements ?? [];
                  const extraKeys = props
                    .map((p) => p.key)
                    .filter((k) => k !== 'conversations');

                  return (
                    <div
                      key={`line-${lineIndex}`}
                      className="lab-elevated rounded-xl p-3 space-y-2 text-xs"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono font-bold text-accent-cyan">
                          {t.dsLinePrefix}
                          {lineNo}
                          {t.dsLineSuffix}
                        </span>
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={inPlaceDiscardSettling}
                            onClick={() => {
                              if (inPlaceDiscardSettlingRef.current) return;
                              bumpEditorMutation();
                              const firstTurn = turnElems[0];
                              const usesRole =
                                firstTurn?.kind === 'object' &&
                                !findPropSpan(firstTurn, 'from') &&
                                Boolean(findPropSpan(firstTurn, 'role'));
                              const roleKey = usesRole ? 'role' : 'from';
                              const valKey =
                                firstTurn?.kind === 'object' &&
                                !findPropSpan(firstTurn, 'value') &&
                                Boolean(findPropSpan(firstTurn, 'content'))
                                  ? 'content'
                                  : 'value';
                              const nextRole =
                                turnElems.length % 2 === 0
                                  ? usesRole
                                    ? 'user'
                                    : 'human'
                                  : usesRole
                                    ? 'assistant'
                                    : 'gpt';
                              setJsonlText((prev) =>
                                spliceLineAt(prev, lineIndex, (orig) =>
                                  appendShareGptTurn(orig, roleKey, valKey, nextRole, '...')
                                )
                              );
                            }}
                            className="btn-surface min-h-11 px-2.5 rounded-lg text-[11px]"
                          >
                            + {t.dsAddTurnBtn}
                          </button>
                          <button
                            type="button"
                            disabled={inPlaceDiscardSettling}
                            onClick={() => handleDeleteCardRow(lineIndex)}
                            aria-label={`${t.dsDeleteRowLabel} ${lineNo}`}
                            className="btn-surface min-h-11 min-w-11 inline-flex items-center justify-center rounded-lg text-accent-rose"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </div>

                      {turnElems.map((turnSpan, tIdx) => {
                        if (turnSpan.kind !== 'object') return null;
                        const fromProp = findPropSpan(turnSpan, 'from');
                        const roleProp = findPropSpan(turnSpan, 'role');
                        const valProp = findPropSpan(turnSpan, 'value');
                        const contentProp = findPropSpan(turnSpan, 'content');

                        const activeRoleProp = fromProp ?? roleProp;
                        const activeValProp = valProp ?? contentProp;
                        if (
                          (activeRoleProp && activeRoleProp.value.kind !== 'string') ||
                          (activeValProp && activeValProp.value.kind !== 'string')
                        ) {
                          return null;
                        }

                        const roleKey = fromProp ? 'from' : roleProp ? 'role' : 'from';
                        const valKey = valProp ? 'value' : contentProp ? 'content' : 'value';
                        const roleStr = activeRoleProp?.value.stringValue ?? 'human';
                        const valStr = activeValProp?.value.stringValue ?? '';

                        return (
                          <div key={tIdx} className="flex items-start gap-1.5">
                            <input
                              type="text"
                              value={roleStr}
                              disabled={inPlaceDiscardSettling}
                              readOnly={inPlaceDiscardSettling}
                              aria-label={`${t.dsLinePrefix}${lineNo}${t.dsLineSuffix} #${tIdx + 1} ${t.dsTurnSpeakerLabel}`}
                              onChange={(e) => {
                                if (inPlaceDiscardSettlingRef.current) return;
                                bumpEditorMutation();
                                const nextRoleVal = e.target.value;
                                setJsonlText((prev) =>
                                  spliceLineAt(prev, lineIndex, (orig) =>
                                    patchShareGptTurnField(orig, tIdx, roleKey, nextRoleVal)
                                  )
                                );
                              }}
                              className="w-20 min-h-11 px-2 rounded-lg lab-surface font-mono text-xs text-accent-cyan shrink-0"
                            />
                            <textarea
                              rows={2}
                              value={valStr}
                              disabled={inPlaceDiscardSettling}
                              readOnly={inPlaceDiscardSettling}
                              aria-label={`${t.dsLinePrefix}${lineNo}${t.dsLineSuffix} #${tIdx + 1} ${t.dsTurnContentLabel}`}
                              onChange={(e) => {
                                if (inPlaceDiscardSettlingRef.current) return;
                                bumpEditorMutation();
                                const nextVal = e.target.value;
                                setJsonlText((prev) =>
                                  spliceLineAt(prev, lineIndex, (orig) =>
                                    patchShareGptTurnField(orig, tIdx, valKey, nextVal)
                                  )
                                );
                              }}
                              className="flex-1 min-w-0 p-2.5 rounded-lg lab-surface text-xs text-lab-primary resize-y"
                            />
                          </div>
                        );
                      })}

                      {extraKeys.length > 0 && (
                        <div className="text-[11px] font-mono text-lab-muted">
                          {t.dsExtraFieldsPreserved}: {extraKeys.join(', ')}
                        </div>
                      )}
                    </div>
                  );
                }

                // P0-3: Select Alpaca 3-field string editor ONLY when dsFormat === 'alpaca', no duplicate keys exist, AND instruction/input/output are strings!
                const instrProp = findPropSpan(span, 'instruction');
                const inputProp = findPropSpan(span, 'input');
                const outputProp = findPropSpan(span, 'output');
                const canUseAlpacaStringCard =
                  dsFormat === 'alpaca' &&
                  !lineHasDupKeys &&
                  (!instrProp || instrProp.value.kind === 'string') &&
                  (!inputProp ||
                    inputProp.value.kind === 'string' ||
                    inputProp.value.kind === 'null') &&
                  (!outputProp || outputProp.value.kind === 'string');

                // Generic type-preserving JSONL property editor (patches by exact property occurrence `propIndex` so duplicate keys NEVER corrupt sibling spans!)
                if (!canUseAlpacaStringCard) {
                  const keyTotals = new Map<string, number>();
                  for (const p of props) {
                    keyTotals.set(p.key, (keyTotals.get(p.key) ?? 0) + 1);
                  }
                  const keySeenCounts = new Map<string, number>();
                  const indexedEditableProps = props
                    .map((p, propIndex) => {
                      const occ = (keySeenCounts.get(p.key) ?? 0) + 1;
                      keySeenCounts.set(p.key, occ);
                      const isDup = (keyTotals.get(p.key) ?? 0) > 1;
                      return { prop: p, propIndex, occurrence: occ, isDup };
                    })
                    .filter(
                      ({ prop }) =>
                        prop.value.kind === 'string' ||
                        prop.value.kind === 'number' ||
                        prop.value.kind === 'boolean'
                    );
                  const complexKeys = props
                    .filter(
                      (p) =>
                        p.value.kind === 'object' ||
                        p.value.kind === 'array' ||
                        p.value.kind === 'null'
                    )
                    .map((p) => p.key);

                  return (
                    <div
                      key={`line-${lineIndex}`}
                      className="lab-elevated rounded-xl p-3 space-y-2 text-xs"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-mono font-bold text-accent-cyan">
                          {t.dsLinePrefix}
                          {lineNo}
                          {t.dsLineSuffix}
                        </span>
                        <button
                          type="button"
                          disabled={inPlaceDiscardSettling}
                          onClick={() => handleDeleteCardRow(lineIndex)}
                          aria-label={`${t.dsDeleteRowLabel} ${lineNo}`}
                          className="btn-surface min-h-11 min-w-11 inline-flex items-center justify-center rounded-lg text-accent-rose"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>

                      {indexedEditableProps.map(({ prop, propIndex, occurrence, isDup }) => {
                        const fieldId = `${lineIndex}:${propIndex}:${prop.key}`;
                        const rowKey = `${propIndex}:${prop.key}`;
                        const displayPropKey = isDup ? `${prop.key} #${occurrence}` : prop.key;
                        const fieldAriaLabel = `${t.dsLinePrefix}${lineNo}${t.dsLineSuffix} ${displayPropKey}`;
                        if (prop.value.kind === 'boolean') {
                          return (
                            <div key={rowKey} className="flex items-center gap-2">
                              <span className="font-mono text-lab-secondary w-24 truncate shrink-0">
                                {displayPropKey}
                              </span>
                              <select
                                value={prop.value.boolValue ? 'true' : 'false'}
                                disabled={inPlaceDiscardSettling}
                                aria-label={fieldAriaLabel}
                                onChange={(e) => {
                                  if (inPlaceDiscardSettlingRef.current) return;
                                  bumpEditorMutation();
                                  const boolLiteral = e.target.value === 'true' ? 'true' : 'false';
                                  setJsonlText((prev) =>
                                    spliceLineAt(prev, lineIndex, (orig) =>
                                      patchObjectPropertyByIndex(
                                        orig,
                                        propIndex,
                                        prop.key,
                                        boolLiteral
                                      )
                                    )
                                  );
                                }}
                                className="flex-1 min-w-0 min-h-11 px-3 rounded-lg lab-surface font-mono text-xs text-accent-cyan"
                              >
                                <option value="true">true</option>
                                <option value="false">false</option>
                              </select>
                            </div>
                          );
                        }

                        if (prop.value.kind === 'number') {
                          const displayNum = numDrafts[fieldId] ?? prop.value.rawToken;
                          const hasErr = Boolean(numErrors[fieldId]);
                          return (
                            <div key={rowKey} className="space-y-1">
                              <div className="flex items-center gap-2">
                                <span className="font-mono text-lab-secondary w-24 truncate shrink-0">
                                  {displayPropKey}
                                </span>
                                <input
                                  type="text"
                                  inputMode="decimal"
                                  value={displayNum}
                                  disabled={inPlaceDiscardSettling}
                                  readOnly={inPlaceDiscardSettling}
                                  aria-label={fieldAriaLabel}
                                  onChange={(e) => {
                                    if (inPlaceDiscardSettlingRef.current) return;
                                    bumpEditorMutation();
                                    const rawInput = e.target.value;
                                    if (isValidJsonNumberLiteral(rawInput)) {
                                      const cleanLiteral = rawInput.trim();
                                      setNumErrors((er) => {
                                        if (!er[fieldId]) return er;
                                        const next = { ...er };
                                        delete next[fieldId];
                                        return next;
                                      });
                                      setNumDrafts((d) => {
                                        if (rawInput === cleanLiteral) {
                                          if (!(fieldId in d)) return d;
                                          const next = { ...d };
                                          delete next[fieldId];
                                          return next;
                                        }
                                        return { ...d, [fieldId]: rawInput };
                                      });
                                      setJsonlText((prev) =>
                                        spliceLineAt(prev, lineIndex, (orig) =>
                                          patchObjectPropertyByIndex(
                                            orig,
                                            propIndex,
                                            prop.key,
                                            cleanLiteral
                                          )
                                        )
                                      );
                                    } else {
                                      setNumDrafts((d) => ({ ...d, [fieldId]: rawInput }));
                                      setNumErrors((er) => ({ ...er, [fieldId]: true }));
                                    }
                                  }}
                                  className={`flex-1 min-w-0 min-h-11 px-3 rounded-lg lab-surface font-mono text-xs ${
                                    hasErr
                                      ? 'border border-[#E11D48] text-accent-rose'
                                      : 'text-lab-primary'
                                  }`}
                                />
                              </div>
                              {hasErr && (
                                <div className="text-[11px] text-accent-rose">
                                  {t.dsNumberFormatErr}
                                </div>
                              )}
                            </div>
                          );
                        }

                        // Multiline string field
                        return (
                          <div key={rowKey} className="flex items-start gap-2">
                            <span className="font-mono text-lab-secondary w-24 truncate shrink-0 pt-2">
                              {displayPropKey}
                            </span>
                            <textarea
                              rows={2}
                              value={prop.value.stringValue ?? ''}
                              disabled={inPlaceDiscardSettling}
                              readOnly={inPlaceDiscardSettling}
                              aria-label={fieldAriaLabel}
                              onChange={(e) => {
                                if (inPlaceDiscardSettlingRef.current) return;
                                bumpEditorMutation();
                                const val = e.target.value;
                                setJsonlText((prev) =>
                                  spliceLineAt(prev, lineIndex, (orig) =>
                                    patchObjectPropertyByIndex(
                                      orig,
                                      propIndex,
                                      prop.key,
                                      JSON.stringify(val)
                                    )
                                  )
                                );
                              }}
                              className="flex-1 min-w-0 p-2.5 rounded-lg lab-surface text-xs text-lab-primary resize-y"
                            />
                          </div>
                        );
                      })}

                      {complexKeys.length > 0 && (
                        <div className="text-[11px] font-mono text-lab-muted">
                          {t.dsExtraFieldsPreserved}: {complexKeys.join(', ')}
                        </div>
                      )}
                    </div>
                  );
                }

                // Alpaca string card: token-splices ONLY instruction / input / output via multiline <textarea>, leaving >53-bit IDs, CRLF & metadata byte-identical!
                const instrVal = instrProp?.value.stringValue ?? '';
                const inputVal =
                  inputProp?.value.kind === 'string' ? (inputProp.value.stringValue ?? '') : '';
                const outputVal = outputProp?.value.stringValue ?? '';
                const extraKeys = props
                  .map((p) => p.key)
                  .filter((k) => k !== 'instruction' && k !== 'input' && k !== 'output');

                return (
                  <div
                    key={`line-${lineIndex}`}
                    className="lab-elevated rounded-xl p-3 space-y-2 text-xs"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono font-bold text-accent-cyan">
                        {t.dsLinePrefix}
                        {lineNo}
                        {t.dsLineSuffix}
                      </span>
                      <button
                        type="button"
                        disabled={inPlaceDiscardSettling}
                        onClick={() => handleDeleteCardRow(lineIndex)}
                        aria-label={`${t.dsDeleteRowLabel} ${lineNo}`}
                        className="btn-surface min-h-11 min-w-11 inline-flex items-center justify-center rounded-lg text-accent-rose"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                    <textarea
                      rows={2}
                      value={instrVal}
                      disabled={inPlaceDiscardSettling}
                      readOnly={inPlaceDiscardSettling}
                      onChange={(e) => {
                        if (inPlaceDiscardSettlingRef.current) return;
                        bumpEditorMutation();
                        const val = e.target.value;
                        setJsonlText((prev) =>
                          spliceLineAt(prev, lineIndex, (orig) =>
                            patchObjectPropertyRawToken(
                              orig,
                              'instruction',
                              JSON.stringify(val)
                            )
                          )
                        );
                      }}
                      placeholder={t.dsFieldInstruction}
                      aria-label={`${t.dsLinePrefix}${lineNo}${t.dsLineSuffix} ${t.dsFieldInstruction}`}
                      className="w-full p-2.5 rounded-lg lab-surface text-xs text-lab-primary resize-y"
                    />
                    <textarea
                      rows={2}
                      value={inputVal}
                      disabled={inPlaceDiscardSettling}
                      readOnly={inPlaceDiscardSettling}
                      onChange={(e) => {
                        if (inPlaceDiscardSettlingRef.current) return;
                        bumpEditorMutation();
                        const val = e.target.value;
                        setJsonlText((prev) =>
                          spliceLineAt(prev, lineIndex, (orig) =>
                            patchObjectPropertyRawToken(orig, 'input', JSON.stringify(val))
                          )
                        );
                      }}
                      placeholder={t.dsFieldInput}
                      aria-label={`${t.dsLinePrefix}${lineNo}${t.dsLineSuffix} ${t.dsFieldInput}`}
                      className="w-full p-2.5 rounded-lg lab-surface text-xs text-lab-secondary resize-y"
                    />
                    <textarea
                      rows={2}
                      value={outputVal}
                      disabled={inPlaceDiscardSettling}
                      readOnly={inPlaceDiscardSettling}
                      onChange={(e) => {
                        if (inPlaceDiscardSettlingRef.current) return;
                        bumpEditorMutation();
                        const val = e.target.value;
                        setJsonlText((prev) =>
                          spliceLineAt(prev, lineIndex, (orig) =>
                            patchObjectPropertyRawToken(orig, 'output', JSON.stringify(val))
                          )
                        );
                      }}
                      placeholder={t.dsFieldOutput}
                      aria-label={`${t.dsLinePrefix}${lineNo}${t.dsLineSuffix} ${t.dsFieldOutput}`}
                      className="w-full p-2.5 rounded-lg lab-surface text-xs text-accent-emerald resize-y"
                    />
                    {extraKeys.length > 0 && (
                      <div className="text-[11px] font-mono text-lab-muted">
                        {t.dsExtraFieldsPreserved}: {extraKeys.join(', ')}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          {/* Saved Datasets Repository (distinct error / loading / empty / list states) */}
          <section className="lab-surface rounded-xl p-4 sm:p-5 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-bold text-lab-primary">{t.dsSavedListTitle}</h2>
              {(datasetsLoadError ||
                unmountedSeedVerifying ||
                (editingId !== null && MODULE_UNVERIFIED_DATASET_IDS.has(editingId))) && (
                <button
                  type="button"
                  onClick={() => void refreshSavedDatasets()}
                  className="btn-surface min-h-11 px-3 rounded-lg text-xs inline-flex items-center gap-1.5"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  <span>{t.refreshBtn}</span>
                </button>
              )}
            </div>

            {datasetsLoadError ? (
              <div role="alert" className="badge-rose rounded-xl p-3.5 text-xs flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                <span className="break-anywhere">{t.dsLoadErrorText}</span>
              </div>
            ) : datasetsLoading && savedDatasets.length === 0 ? (
              <p className="text-xs text-lab-secondary">...</p>
            ) : savedDatasets.length === 0 ? (
              <p className="text-xs text-lab-secondary">{t.dsSavedEmpty}</p>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {savedDatasets.map((ds) => (
                  <div
                    key={ds.id}
                    data-testid={`saved-dataset-${ds.id}`}
                    className="lab-elevated rounded-xl p-3.5 flex items-center justify-between gap-3 min-w-0"
                  >
                    <div className="min-w-0 space-y-0.5">
                      <div className="text-xs font-bold text-lab-primary break-anywhere">
                        {ds.name}
                      </div>
                      <div className="text-[11px] font-mono tabular-nums text-lab-secondary truncate">
                        {ds.format} · {ds.valid_rows}/{ds.row_count} · SHA256:{' '}
                        {ds.sha256 ? ds.sha256.slice(0, 10) : '—'}
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      {ds.content_text !== undefined && (
                        <button
                          type="button"
                          disabled={
                            savingDs ||
                            loadingStarter ||
                            inPlaceDiscardSettling ||
                            hasModuleActivePut ||
                            MODULE_ACTIVE_INPLACE_PUTS.has(ds.id)
                          }
                          onClick={() => {
                            if (MODULE_ACTIVE_INPLACE_PUTS.size > 0) return;
                            const targetId = ds.id;
                            const fallbackDs = ds;
                            runWithDirtyCheck(() => {
                              if (MODULE_ACTIVE_INPLACE_PUTS.size > 0) return;
                              // Repro A: Resolve the LATEST dataset row from `savedDatasetsRef.current` AT CONFIRMATION TIME!
                              const latestFromList = savedDatasetsRef.current.find(
                                (item) => item.id === targetId && item.content_text !== undefined
                              );
                              if (!latestFromList) {
                                MODULE_UNVERIFIED_DATASET_IDS.set(targetId, modulePutSettleClock);
                              }
                              const latest = latestFromList ?? fallbackDs;
                              commitNewEditorDocument({
                                id: latest.id,
                                name: latest.name,
                                format: latest.format,
                                text: latest.content_text ?? '',
                                updatedAt: extractDatasetUpdatedAt(latest),
                                sha256: extractDatasetSha256(latest),
                                remoteOverride: buildRemoteValidationResult(
                                  latest,
                                  currentLangRef.current
                                ),
                              });
                            });
                          }}
                          className="btn-surface min-h-11 px-2.5 rounded-lg text-xs"
                        >
                          {t.dsLoadIntoEditor}
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() =>
                          triggerDownloadFromEndpoint(
                            `/api/v1/datasets/${encodeURIComponent(ds.id)}/export`,
                            `${ds.name}.jsonl`
                          ).catch((err) => {
                            onToastError(
                              t.dsExportFailedErr,
                              err instanceof Error ? err.message : undefined
                            );
                          })
                        }
                        aria-label={`${t.dsExportBtn} ${ds.name}`}
                        className="btn-surface min-h-11 min-w-11 inline-flex items-center justify-center rounded-lg"
                      >
                        <Download className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        disabled={
                          savingDs ||
                          loadingStarter ||
                          inPlaceDiscardSettling ||
                          hasModuleActivePut
                        }
                        onClick={() => setPendingDeleteDs(ds)}
                        aria-label={`${t.dsDeleteRowLabel} ${ds.name}`}
                        className="btn-surface min-h-11 min-w-11 inline-flex items-center justify-center rounded-lg text-accent-rose"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
          </>
        )}
      </div>

      {/* Cancel-First Dirty Editor Discard Confirmation Modal */}
      <Modal
        open={pendingDocTransition !== null}
        onClose={() => setPendingDocTransition(null)}
        title={t.dsDiscardTitle}
        closeLabel={t.closeDialogLabel}
        testId="discard-dataset-confirm-modal"
        footer={
          <>
            <button
              type="button"
              data-autofocus="true"
              onClick={() => setPendingDocTransition(null)}
              className="btn-surface min-h-11 px-4 rounded-lg text-xs font-semibold"
            >
              {t.modalGenericCancelBtn}
            </button>
            <button
              type="button"
              onClick={() => {
                const fn = pendingDocTransition;
                setPendingDocTransition(null);
                fn?.();
              }}
              data-testid="confirm-discard-dataset-btn"
              className="btn-danger-rose min-h-11 px-4 rounded-lg text-xs"
            >
              {t.dsDiscardConfirmBtn}
            </button>
          </>
        }
      >
        <p className="text-xs sm:text-sm text-lab-secondary leading-relaxed">{t.dsDiscardDesc}</p>
      </Modal>

      {/* Cancel-First Delete Saved Dataset Confirmation Modal */}
      <Modal
        open={pendingDeleteDs !== null}
        onClose={() => {
          if (!deletingDsBusy) setPendingDeleteDs(null);
        }}
        title={t.dsDeleteConfirmTitle}
        subtitle={pendingDeleteDs?.name}
        closeLabel={t.closeDialogLabel}
        testId="delete-dataset-confirm-modal"
        footer={
          <>
            <button
              type="button"
              data-autofocus="true"
              disabled={deletingDsBusy}
              onClick={() => setPendingDeleteDs(null)}
              className="btn-surface min-h-11 px-4 rounded-lg text-xs font-semibold"
            >
              {t.modalGenericCancelBtn}
            </button>
            <button
              type="button"
              disabled={deletingDsBusy}
              onClick={handleConfirmDeleteSavedDataset}
              data-testid="confirm-delete-dataset-btn"
              className="btn-danger-rose min-h-11 px-4 rounded-lg text-xs"
            >
              {t.deleteConfirmActionBtn}
            </button>
          </>
        }
      >
        <p className="text-xs sm:text-sm text-lab-secondary leading-relaxed">
          {t.dsDeleteConfirmDesc}
        </p>
      </Modal>
    </div>
  );
};
