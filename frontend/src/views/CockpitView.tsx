import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Clock,
  Cpu,
  GraduationCap,
  OctagonAlert,
  Pause,
  Play,
  ShieldCheck,
  Wrench,
} from 'lucide-react';
import { api, ApiClientError, generateIdempotencyKey } from '../api';
import { formatCuDisplay, MetricNumber } from '../components/MetricNumber';
import { Modal } from '../components/Modal';
import { SessionTimer } from '../components/SessionTimer';
import { computeAdmissionReserveMicroCu } from '../math/admission';
import {
  experimentDraftStore,
  operationScope,
  overviewCoordinator,
  toastStore,
  useStore,
} from '../stores';
import type {
  AcceleratorId,
  AcceleratorSpec,
  FallbackMode,
  Lang,
  LaunchQuote,
  OverviewState,
  RoutePath,
  SessionRecord,
  TelemetrySample,
} from '../types';

interface CockpitViewProps {
  overview: OverviewState;
  lang: Lang;
  selectedGpu: AcceleratorId;
  paidStartLocked: boolean;
  onSelectGpu: (gpu: AcceleratorId) => void;
  onNavigate: (path: RoutePath) => void;
  onRequestStopSession: (session: SessionRecord) => void;
  onRefreshState: (force?: boolean) => Promise<void>;
  onOpenTerminal?: (s: SessionRecord) => void;
  onOpenSsh?: (s: SessionRecord) => void;
  onOpenFiles?: (s: SessionRecord) => void;
  onOpenTools?: (s: SessionRecord) => void;
  externalStartGpuRequest?: AcceleratorId | null;
  onConsumedStartGpuRequest?: () => void;
}

const ACTIVE_ST = new Set(['STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING']);
const ST_LBL: Record<string, [string, string]> = {
  STARTING: ['申请卡位中', 'Provisioning'],
  RUNNING: ['已就绪', 'Running'],
  STOPPING: ['停止中', 'Stopping'],
  CLEANUP_PENDING: ['释放待确认', 'Cleanup Pending'],
};

function defaultSessName(specId: string, active: SessionRecord[]): string {
  const used = new Set(active.map((s) => s.name));
  if (!used.has('main')) return 'main';
  const p = specId.toLowerCase();
  let n = 2;
  while (used.has(`${p}-${n}`)) n += 1;
  return `${p}-${n}`;
}

const DURATION_PRESETS = [
  { minutes: 15, labelZh: '15 分钟 (首飞默认)', labelEn: '15m (Default)' },
  { minutes: 30, labelZh: '30 分钟', labelEn: '30m' },
  { minutes: 60, labelZh: '1 小时', labelEn: '1h' },
  { minutes: 120, labelZh: '2 小时', labelEn: '2h' },
] as const;

const ComputeTopologyStage: React.FC<{
  selectedSpec: AcceleratorSpec;
  lang: Lang;
  onNavigate: (path: RoutePath) => void;
  onPreviewGpu: () => void;
}> = ({ selectedSpec, lang, onNavigate, onPreviewGpu }) => {
  const z = lang === 'zh';
  const [paused, setPaused] = useState(false);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const vram = selectedSpec.usable_vram_gib ?? selectedSpec.vram_gb;
  const buses: readonly [string, string, string, number][] = [
    ['tb1', 'M 75.5 80 C 110 80, 124 58, 159.5 58', 'var(--sig-sim)', -0.1],
    ['tb2', 'M 184.5 58 C 224 58, 234 98, 273.5 98', 'var(--sig-live)', -0.72],
    ['tb3', 'M 298.5 98 C 336 98, 346 72, 384.5 72', 'var(--accent-primary)', -1.34],
  ];
  const hex = (x: number, y: number) =>
    `M ${x - 6.5} ${y - 15.5} H ${x + 6.5} L ${x + 15.5} ${y - 6.5} V ${y + 6.5} L ${x + 6.5} ${y + 15.5} H ${x - 6.5} L ${x - 15.5} ${y + 6.5} V ${y - 6.5} Z`;
  const nodes: readonly [string, number, number, number, string, () => void, string, string, string, boolean][] = [
    ['s', 60, 80, 114, z ? '0-CU 仿真核' : 'Local Sim', () => onNavigate('/learn'), '0.00 CU', 'var(--sig-sim)', 'text-sig-sim', false],
    ['q', 172, 58, 88, z ? '配方编译' : 'Compile', () => onNavigate('/queue'), z ? '批处理队列' : 'Batch Queue', 'var(--text-muted)', 'text-lab-primary', false],
    ['g', 286, 98, 128, z ? '原子预留闸' : 'CU Guard', () => onNavigate('/analytics'), 'Q + 90s G', 'var(--sig-live)', 'text-sig-live', false],
    ['p', 400, 72, 106, selectedSpec.id, onPreviewGpu, `${vram} GiB`, 'var(--accent-primary)', 'text-accent-primary lab-mono', true],
  ];
  const togglePause = () => {
    const next = !paused;
    setPaused(next);
    if (next) svgRef.current?.pauseAnimations?.();
    else svgRef.current?.unpauseAnimations?.();
  };

  return (
    <div
      data-testid="compute-topology-stage"
      className={`rounded-[8px] overflow-hidden ${paused ? 'lab-topo-paused' : ''}`}
      style={{ backgroundColor: 'var(--bg-canvas)', border: '1px solid var(--border-default)' }}
    >
      <div className="flex items-center justify-between px-3 py-1.5 text-[11px] lab-mono" style={{ borderBottom: '1px solid var(--border-subtle)' }}>
        <span className="text-lab-muted">{z ? '0-CU 拓扑管线' : '0-CU PIPELINE'}</span>
        <div className="flex items-center gap-2">
          <span className="text-accent-primary font-semibold">
            {selectedSpec.id} · {formatCuDisplay(selectedSpec.rate_per_hour)} CU/h
          </span>
          <button
            type="button"
            onClick={togglePause}
            aria-pressed={paused}
            aria-label={paused ? 'Resume' : 'Pause'}
            className="lab-badge lab-badge-neutral cursor-pointer"
          >
            {paused ? <Play className="w-3 h-3" /> : <Pause className="w-3 h-3" />}
            <span>{paused ? 'RUN' : 'PAUSE'}</span>
          </button>
        </div>
      </div>

      <svg ref={svgRef} viewBox="0 0 460 156" className="w-full h-auto block" role="group" aria-label={z ? '0-CU 算力拓扑管线' : '0-CU Pipeline'}>
        <defs>
          <pattern id="ltg" width="16" height="16" patternUnits="userSpaceOnUse">
            <circle cx="2" cy="2" r=".9" fill="var(--border-control)" opacity=".28" />
          </pattern>
          {buses.map(([id, d]) => <path key={id} id={id} d={d} />)}
        </defs>
        <rect width="460" height="156" fill="url(#ltg)" />
        <rect x="5" y="5" width="450" height="146" rx="4" fill="none" stroke="var(--border-subtle)" />
        <g aria-hidden="true" stroke="var(--border-default)" strokeDasharray="3 3">
          {[[74, 158], [186, 272], [300, 386]].map(([a, b]) => <line key={a} x1={a} y1="22" x2={b} y2="22" />)}
        </g>
        <g aria-hidden="true" fontFamily="var(--font-mono)" fontSize="9" fontWeight="600" fill="var(--text-muted)" textAnchor="middle">
          {nodes.map((n, i) => <text key={n[0]} x={n[1]} y="25">0{i}</text>)}
        </g>
        {buses.map(([id, d, col, ph]) => (
          <g key={id}>
            <path d={d} fill="none" stroke="var(--border-default)" strokeWidth="2.4" />
            <path d={d} fill="none" stroke={col} strokeWidth="2.3" strokeLinecap="round" className="lab-bus-flow" opacity=".92" />
            {[0, -1.05].map((off) => (
              <g key={off} className="lab-topo-packet" aria-hidden="true">
                <animateMotion dur="2.1s" begin={`${(ph + off).toFixed(2)}s`} repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines=".4 0 .2 1">
                  <mpath href={`#${id}`} />
                </animateMotion>
                <circle r="8" fill={col} opacity=".22" />
                <circle r="4.2" fill={col} stroke="var(--bg-surface)" strokeWidth="1.4" />
              </g>
            ))}
          </g>
        ))}
        {nodes.map(([k, x, y, ty, lbl, fn, sub, col, , isHex]) => (
          <g
            key={k}
            role="button"
            tabIndex={0}
            aria-label={lbl}
            onClick={fn}
            onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fn(); } }}
            style={{ cursor: 'pointer' }}
          >
            {isHex || k === 's' ? (
              <path d={hex(x, y)} fill="var(--bg-surface)" stroke={col} strokeWidth="1.9" />
            ) : (
              <circle cx={x} cy={y} r="12.5" fill="var(--bg-surface)" stroke={k === 'g' ? col : 'var(--border-control)'} strokeWidth="1.7" />
            )}
            {k === 'g' ? (
              <path d={`M ${x} ${y - 5.4} L ${x + 5.4} ${y} L ${x} ${y + 5.4} L ${x - 5.4} ${y} Z`} fill={col} />
            ) : (
              <circle cx={x} cy={y} r={k === 'q' ? 4.5 : 5.2} fill={k === 'q' ? 'var(--text-primary)' : col} className={k === 's' ? 'lab-node-core-breath' : undefined} />
            )}
            <text x={x} y={ty} textAnchor="middle" fontFamily={isHex ? 'var(--font-mono)' : undefined} fontSize="11.5" fontWeight={isHex ? 700 : 600} fill="var(--text-primary)" className="hidden sm:block">{lbl}</text>
            <text x={x} y={ty + 14} textAnchor="middle" fontFamily="var(--font-mono)" fontSize="10" fill={col} className="hidden sm:block">{sub}</text>
          </g>
        ))}
      </svg>

      <div className="sm:hidden grid grid-cols-4 gap-1 p-2 text-xs text-center" style={{ borderTop: '1px solid var(--border-subtle)' }}>
        {nodes.map(([k, , , , lbl, fn, , , cls]) => (
          <button key={k} type="button" onClick={fn} className={`py-1.5 rounded font-medium ${cls}`}>{lbl}</button>
        ))}
      </div>
    </div>
  );
};

const SyncedTelemetryLanes: React.FC<{
  samples: TelemetrySample[];
  ratePerHour: number;
  vramCeilingGib: number;
  lang: Lang;
}> = ({ samples, ratePerHour, vramCeilingGib, lang }) => {
  const z = lang === 'zh';
  const W = 420;
  const H = 56;
  const build = (get: (s: TelemetrySample) => number | null, max: number) => {
    if (!samples.length || max <= 0) return { p: '', pt: null as [number, number] | null };
    const dx = samples.length > 1 ? W / (samples.length - 1) : 0;
    let p = '';
    let draw = false;
    let pt: [number, number] | null = null;
    samples.forEach((s, i) => {
      const v = get(s);
      if (v === null || !Number.isFinite(v)) { draw = false; return; }
      const x = +(samples.length > 1 ? i * dx : W).toFixed(1);
      const y = +(H - 4 - (Math.max(0, Math.min(max, v)) / max) * (H - 8)).toFixed(1);
      pt = [x, y];
      if (samples.length >= 2) { p += `${draw ? 'L' : 'M'}${x} ${y} `; draw = true; }
    });
    return { p, pt };
  };
  const maxV = vramCeilingGib > 0 ? vramCeilingGib : samples.reduce((m, s) => (s.vram_total_gb && s.vram_total_gb > m ? s.vram_total_gb : m), 1);
  const lanes: [string, string, { p: string; pt: [number, number] | null }][] = [
    [z ? 'GPU 利用率 (%)' : 'GPU Util (%)', 'var(--viz-1)', build((s) => s.gpu_util, 100)],
    [z ? `显存 (/${maxV} GiB)` : `VRAM (/${maxV} GiB)`, 'var(--viz-3)', build((s) => s.vram_used_gb, maxV)],
    [z ? '燃速 (CU/h)' : 'Rate (CU/h)', 'var(--sig-active)', build((s) => s.rate_per_hour ?? ratePerHour, Math.max(1, ratePerHour * 1.2))],
  ];
  return (
    <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
      {lanes.map(([lbl, col, { p, pt }]) => (
        <div key={lbl} className="lab-elevated p-3 space-y-1.5">
          <div className="text-xs text-lab-secondary">{lbl}</div>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-14 overflow-visible" role="img" aria-label={lbl}>
            {[16, 28, 40].map((y) => <line key={y} x1="0" y1={y} x2={W} y2={y} stroke="var(--border-subtle)" strokeDasharray="3 3" />)}
            <line x1="0" y1={H - 4} x2={W} y2={H - 4} stroke="var(--border-subtle)" />
            {p ? (
              <path d={p} fill="none" stroke={col} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            ) : !pt ? (
              <text x="4" y="32" fill="var(--text-muted)" fontSize="12">{z ? '等待采样...' : 'Awaiting...'}</text>
            ) : null}
            {pt && (
              <g transform={`translate(${pt[0]},${pt[1]})`}>
                <circle r="5" fill="none" stroke={col} strokeWidth="1.5" className="lab-node-ring-outer" />
                <circle r="3.2" fill={col} stroke="var(--bg-surface)" strokeWidth="1.3" />
              </g>
            )}
          </svg>
        </div>
      ))}
    </div>
  );
};

export const CockpitView: React.FC<CockpitViewProps> = ({
  overview,
  lang,
  selectedGpu,
  paidStartLocked,
  onSelectGpu,
  onNavigate,
  onRequestStopSession,
  onRefreshState,
  onOpenTerminal,
  onOpenSsh,
  onOpenFiles,
  onOpenTools,
  externalStartGpuRequest = null,
  onConsumedStartGpuRequest,
}) => {
  const isZh = lang === 'zh';
  const draft = useStore(experimentDraftStore);
  const ovStore = useStore(overviewCoordinator);

  const selectedSpec: AcceleratorSpec = useMemo(
    () =>
      overview.accelerators.find((g) => g.id === selectedGpu) ??
      overview.accelerators[1] ??
      overview.accelerators[0]!,
    [overview.accelerators, selectedGpu]
  );

  const [previewOpen, setPreviewOpen] = useState(false);
  const [durationMinutes, setDurationMinutes] = useState(15);
  const [durationDraft, setDurationDraft] = useState('15');
  const [fallbackMode, setFallbackMode] = useState<FallbackMode | 'no_fallback'>('strict_non_increasing');
  const [maxRateCap, setMaxRateCap] = useState<number>(() =>
    Math.max(selectedSpec.rate_per_hour, 10.0)
  );
  const [allowScheduler, setAllowScheduler] = useState(false);
  const [submittingStart, setSubmittingStart] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);
  const [uncertainStart, setUncertainStart] = useState(false);
  const [serverQuote, setServerQuote] = useState<LaunchQuote | null>(null);
  const [quoteLoading, setQuoteLoading] = useState(false);
  const [quoteError, setQuoteError] = useState<string | null>(null);
  const [quoteRetryTick, setQuoteRetryTick] = useState(0);
  const [openedMockMode, setOpenedMockMode] = useState<boolean | null>(null);
  const [openedInstanceId, setOpenedInstanceId] = useState<string | null>(null);
  const [idempotencyKey, setIdempotencyKey] = useState<string>('');
  const [sessName, setSessName] = useState('main');
  const [reconcilingId, setReconcilingId] = useState<string | null>(null);

  const activeList = useMemo(() => {
    const raw =
      overview.active_sessions ??
      overview.sessions.filter(
        (s) => !s.external_unmanaged && ACTIVE_ST.has(s.status.toUpperCase())
      );
    const seen = new Set<string>();
    const out: SessionRecord[] = [];
    for (const s of raw) {
      if (!s || s.external_unmanaged || !ACTIVE_ST.has(s.status.toUpperCase()) || seen.has(s.id)) continue;
      seen.add(s.id);
      out.push(s);
    }
    if (
      out.length === 0 &&
      overview.active_session &&
      !overview.active_session.external_unmanaged &&
      ACTIVE_ST.has(overview.active_session.status.toUpperCase())
    ) {
      out.push(overview.active_session);
    }
    return out;
  }, [overview.active_sessions, overview.sessions, overview.active_session]);

  const activeSession = activeList[0] ?? overview.active_session;
  const activeStatus = activeSession?.status.toUpperCase() ?? 'IDLE';
  const isActive = activeList.length > 0;
  const availSlots =
    typeof overview.slot_status === 'object' && overview.slot_status !== null
      ? overview.slot_status.available_slots
      : activeList.length === 0
        ? 1
        : 0;
  const totalRate = activeList.reduce((acc, s) => acc + s.rate_per_hour, 0);
  const stLabel = (st: string) => ST_LBL[st]?.[isZh ? 0 : 1] ?? st;

  const handleReconcile = async (sid: string) => {
    if (reconcilingId) return;
    setReconcilingId(sid);
    try {
      const { reconcileAbsent } = await import('../api/sessionOps');
      await reconcileAbsent(sid, true);
      await onRefreshState(true);
      toastStore.push({ level: 'success', title: isZh ? '已核验释放' : 'Verified absent' });
    } catch (e: unknown) {
      toastStore.push({
        level: 'error',
        title: e instanceof ApiClientError ? e.message : isZh ? '核验失败' : 'Verify failed',
      });
    } finally {
      setReconcilingId(null);
    }
  };

  const user = overview.user;
  const viewGlobal = user.capabilities?.view_global_usage === true;
  const canUseCompute = user.capabilities?.use_compute === true;
  const quota = overview.quota ?? user.quota ?? null;

  // Auto-select first allowed accelerator (e.g. trial_t4 users auto-select T4 instead of locked L4)
  useEffect(() => {
    if (!quota?.compute_enabled || quota.allowed_accelerators.length === 0) return;
    if (!quota.allowed_accelerators.includes(selectedGpu)) {
      const firstAllowed = quota.allowed_accelerators.find((id) =>
        overview.accelerators.some((g) => g.id === id)
      );
      if (firstAllowed) {
        onSelectGpu(firstAllowed as AcceleratorId);
      }
    }
  }, [quota?.compute_enabled, quota?.allowed_accelerators, selectedGpu, overview.accelerators, onSelectGpu]);

  // Open Cost Preview if triggered from CommandPalette or ToolsView pending_tool
  useEffect(() => {
    if (!externalStartGpuRequest) return;
    onSelectGpu(externalStartGpuRequest);
    setOpenedMockMode(overview.mock_mode);
    setOpenedInstanceId(overview.instance_id);
    setIdempotencyKey(generateIdempotencyKey('start'));
    setSessName(defaultSessName(externalStartGpuRequest, activeList));
    setStartError(null);
    setPreviewOpen(true);
    onConsumedStartGpuRequest?.();
  }, [
    externalStartGpuRequest,
    onSelectGpu,
    overview.mock_mode,
    overview.instance_id,
    onConsumedStartGpuRequest,
    activeList,
  ]);

  const openCostReceipt = () => {
    setOpenedMockMode(overview.mock_mode);
    setOpenedInstanceId(overview.instance_id);
    if (!uncertainStart) setIdempotencyKey(generateIdempotencyKey('start'));
    setSessName(defaultSessName(selectedSpec.id, activeList));
    setMaxRateCap((prev) => Math.max(prev, selectedSpec.rate_per_hour));
    setStartError(null);
    setPreviewOpen(true);
  };

  // Authoritative server quote via POST /api/v1/gpu/quote (invalidated on parameter change)
  useEffect(() => {
    if (!previewOpen) return;
    let cancelled = false;
    setServerQuote(null);
    setQuoteError(null);
    setQuoteLoading(true);
    void api
      .getLaunchQuote({
        accelerator: selectedSpec.id,
        duration_minutes: durationMinutes,
        auto_fallback: fallbackMode !== 'no_fallback',
        fallback_chain: fallbackMode === 'no_fallback' ? [] : null,
        allow_higher_cost_fallback: fallbackMode === 'explicit_higher_cap',
        max_rate_per_hour: fallbackMode === 'explicit_higher_cap' ? maxRateCap : selectedSpec.rate_per_hour,
      })
      .then((q) => {
        if (!cancelled) {
          setServerQuote(q);
          setQuoteError(null);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setServerQuote(null);
          setQuoteError(
            err instanceof ApiClientError
              ? err.message
              : isZh
                ? '无法获取服务端权威报价，请重试。'
                : 'Failed to load authoritative server quote; please retry.'
          );
        }
      })
      .finally(() => {
        if (!cancelled) setQuoteLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [
    previewOpen,
    selectedSpec.id,
    selectedSpec.rate_per_hour,
    durationMinutes,
    fallbackMode,
    maxRateCap,
    quoteRetryTick,
    isZh,
  ]);

  const commitDurationDraft = () => {
    const trimmed = durationDraft.trim();
    const parsed = Number(trimmed);
    const clamped =
      trimmed !== '' && Number.isFinite(parsed)
        ? Math.max(5, Math.min(240, Math.round(parsed)))
        : durationMinutes;
    setDurationMinutes(clamped);
    setDurationDraft(String(clamped));
  };

  // Exact integer uCU parity fallback matching backend allocation_policy.py (0 uCU drift)
  const stopBufferSeconds = serverQuote?.stop_buffer_seconds ?? overview.stop_buffer_seconds ?? 90;
  const localReserve = computeAdmissionReserveMicroCu(
    selectedSpec.rate_per_hour,
    durationMinutes,
    stopBufferSeconds
  );
  const runBudgetCu = serverQuote ? serverQuote.run_budget_cu : localReserve.run_budget_q_uc / 1_000_000;
  const stopBufferCu = serverQuote ? serverQuote.stop_buffer_cu : localReserve.stop_buffer_g_uc / 1_000_000;
  const totalReserveCu = serverQuote ? serverQuote.total_reservation_cu : localReserve.total_admission_reserve_cu;
  const availableHeadroomCu = serverQuote?.available_to_commit_cu ?? quota?.available_to_commit_cu ?? (viewGlobal ? overview.usage.balance : null);
  const remainingAfterReserveCu =
    availableHeadroomCu !== null && availableHeadroomCu !== undefined
      ? availableHeadroomCu - totalReserveCu
      : null;

  const localizedQuoteBlocking = useMemo(() => {
    if (!serverQuote || serverQuote.quota_ok !== false) return null;
    if (serverQuote.blocking_code === 'shared_capacity_unavailable') {
      return isZh
        ? '共享算力暂时不可用，请稍后重试'
        : 'Shared compute capacity temporarily unavailable';
    }
    return (
      serverQuote.blocking_reason ||
      (isZh ? '当前请求超出可用配额限制，无法启动。' : 'Request exceeds available quota headroom.')
    );
  }, [serverQuote, isZh]);

  const isGpuAllowed = (gpuId: string): boolean => {
    if (!quota) return canUseCompute;
    if (!quota.compute_enabled) return false;
    if (quota.allowed_accelerators.length === 0) return false;
    return quota.allowed_accelerators.includes(gpuId);
  };

  const identityChanged =
    previewOpen &&
    (openedMockMode !== overview.mock_mode || openedInstanceId !== overview.instance_id);

  const handleConfirmStart = async () => {
    if (submittingStart || quoteLoading || !serverQuote || quoteError || serverQuote.quota_ok === false) return;
    if (identityChanged) {
      setStartError(
        isZh
          ? '打开确认窗后网关模式或实例已变化，请关闭后重新预览。'
          : 'Gateway mode or instance changed while modal was open; reopen receipt to confirm.'
      );
      return;
    }
    if (paidStartLocked || !overview.bootstrapped || overview.accept_paid_starts === false) {
      setStartError(
        isZh
          ? '网关遥测陈旧或处于保护模式，当前禁止新付费启动。'
          : 'Telemetry is stale or paid starts are gated; launch blocked.'
      );
      return;
    }
    setSubmittingStart(true);
    setStartError(null);
    const key = idempotencyKey || generateIdempotencyKey('start');
    const tracked = operationScope.begin({
      opType: 'start',
      scope: {
        authEpoch: ovStore.authEpoch,
        instanceId: overview.instance_id,
        principalId: user.id,
      },
      idempotencyKey: key,
    });

    try {
      const res = await api.startGpu(
        {
          accelerator: selectedSpec.id,
          session_name: sessName.trim() || defaultSessName(selectedSpec.id, activeList),
          high_mem: false,
          auto_fallback: fallbackMode !== 'no_fallback',
          fallback_chain: fallbackMode === 'no_fallback' ? [] : null,
          allow_higher_cost_fallback: fallbackMode === 'explicit_higher_cap',
          max_rate_per_hour:
            fallbackMode === 'explicit_higher_cap' ? maxRateCap : selectedSpec.rate_per_hour,
          duration_minutes: durationMinutes,
          allow_scheduler: allowScheduler,
          expected_mock_mode: overview.mock_mode,
          expected_instance_id: overview.instance_id,
          expected_access_epoch: quota?.access_epoch ?? null,
          expected_quota_revision: quota?.revision ?? null,
          confirmed: true,
        },
        key
      );
      setUncertainStart(false);
      setPreviewOpen(false);
      if (res.operation_id) {
        void operationScope.pollUntilTerminal(tracked.localId, res.operation_id);
      }
      await onRefreshState(true);
      const isRunningNow = res.session?.status?.toUpperCase() === 'RUNNING';
      toastStore.push({
        level: isRunningNow ? 'success' : 'info',
        title: isRunningNow
          ? isZh
            ? `${overview.mock_mode ? '已启动模拟 ' : '已启动 '}${res.actual_accelerator} 实例`
            : `${overview.mock_mode ? 'Started simulated ' : 'Allocated '}${res.actual_accelerator} runtime`
          : isZh
            ? `${overview.mock_mode ? '正在分配模拟 ' : '正在分配 '}${res.actual_accelerator} 实例…`
            : `${overview.mock_mode ? 'Starting simulated ' : 'Starting '}${res.actual_accelerator} runtime…`,
        detail: res.fallback_used
          ? isZh
            ? `首选 ${res.requested_accelerator} 满载，已按策略降级至 ${res.actual_accelerator}`
            : `Primary ${res.requested_accelerator} at capacity; fell back to ${res.actual_accelerator}`
          : undefined,
      });

      // If ToolsView set a pending tool intent before launch, navigate smoothly back to /tools
      if (draft.pendingToolId) {
        onNavigate('/tools');
      }
    } catch (err) {
      if (err instanceof ApiClientError && (err.status === 502 || err.status === 504)) {
        // NEVER rotate Idempotency-Key on 502/504 ambiguity!
        setUncertainStart(true);
        operationScope.markUncertain(tracked.localId, err.code, err.message);
        setStartError(
          isZh
            ? '网络超时导致分配结果未明，已保留原幂等键，请点击“立即核验状态”而非盲目重发。'
            : 'Uncertain allocation after gateway timeout; Idempotency-Key preserved. Click Verify Now.'
        );
      } else {
        const isSharedCap =
          err instanceof ApiClientError &&
          (err.code === 'shared_capacity_unavailable' ||
            err.diagCode === 'shared_capacity_unavailable');
        const msg = isSharedCap
          ? isZh
            ? '共享算力暂时不可用，请稍后重试'
            : 'Shared compute capacity temporarily unavailable'
          : err instanceof ApiClientError
            ? [err.message, err.billingImpact, err.remediation].filter(Boolean).join(' · ')
            : isZh
              ? '启动请求失败，请检查配额与网络状态。'
              : 'Launch request failed. Verify quota and connection.';
        operationScope.fail(tracked.localId, isSharedCap ? 'shared_capacity_unavailable' : 'start_failed', msg);
        setStartError(msg);
      }
    } finally {
      setSubmittingStart(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* 48px Single-Row Calibrated Telemetry Strip (Replaces 4 giant KPI cards) */}
      <section
        aria-label={isZh ? '核心遥测状态条' : 'Telemetry Summary Strip'}
        className="lab-panel lab-enter px-4 py-2.5 min-h-[48px] flex flex-wrap items-center justify-between gap-x-6 gap-y-2"
        data-testid="telemetry-strip"
      >
        <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 text-xs">
          {viewGlobal && overview.usage.balance !== null ? (
            <div className="flex items-center gap-2">
              <span className="text-lab-muted">{isZh ? '账户余额' : 'Account Balance'}</span>
              <MetricNumber
                value={overview.usage.balance}
                unit="CU"
                className="text-sm font-semibold text-lab-primary"
              />
            </div>
          ) : (
            <div className="flex items-center gap-2" data-testid="member-quota-strip">
              <span className="text-lab-muted">
                {isZh ? '个人可用净额' : 'Available Headroom'}
              </span>
              <MetricNumber
                value={quota ? quota.available_to_commit_cu : 0}
                unit="CU"
                className="text-sm font-semibold text-lab-primary"
              />
              {quota && (
                <span className="lab-badge lab-badge-neutral">{quota.plan_name}</span>
              )}
            </div>
          )}

          <div className="flex items-center gap-2">
            <span className="text-lab-muted">{isZh ? '当前速率' : 'Burn Rate'}</span>
            {isActive && activeSession ? (
              <span
                className={`lab-badge ${
                  overview.mock_mode ? 'lab-badge-sim' : 'lab-badge-active'
                } tabular-nums`}
              >
                <span
                  className={`lab-dot ${
                    overview.mock_mode ? 'lab-dot-sim' : 'lab-dot-active'
                  } lab-dot-pulse`}
                />
                {formatCuDisplay(totalRate)} CU/h
              </span>
            ) : (
              <span className="lab-badge lab-badge-live tabular-nums">
                <span className="lab-dot lab-dot-live" />
                0.00 CU/h
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            <span className="text-lab-muted">{isZh ? '今日已耗' : 'Today Used'}</span>
            <MetricNumber
              value={quota ? quota.daily_used_cu : overview.usage.daily_used}
              unit="CU"
              className="text-sm font-medium text-lab-secondary"
            />
          </div>
        </div>

        <div className="flex items-center gap-2 text-xs">
          {overview.mock_mode === true ? (
            <span className="lab-badge lab-badge-sim" data-testid="mode-badge-mock">
              <span className={`lab-dot lab-dot-sim ${isActive ? 'lab-dot-pulse' : ''}`} />
              {isZh ? '本地模拟 · 0 真实 CU' : 'Mock Mode · 0 Real CU'}
            </span>
          ) : overview.mock_mode === false ? (
            <span className="lab-badge lab-badge-active" data-testid="mode-badge-live">
              <span className={`lab-dot lab-dot-active ${isActive ? 'lab-dot-pulse' : ''}`} />
              {isZh ? '云端实卡计费模式' : 'Live Cloud Compute'}
            </span>
          ) : (
            <span className="lab-badge lab-badge-warn">
              {isZh ? '正在校验模式...' : 'Verifying mode...'}
            </span>
          )}
        </div>
      </section>

      {/* CLEANUP_PENDING Persistent Honest Alert */}
      {activeStatus === 'CLEANUP_PENDING' && activeSession && (
        <div role="alert" data-testid="cleanup-pending-alert" className="lab-panel lab-rail-warn p-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-start gap-3 min-w-0 flex-1">
            <AlertTriangle className="w-5 h-5 text-sig-warn shrink-0 mt-0.5" />
            <div className="space-y-1 text-xs">
              <div className="text-sm font-semibold text-lab-primary">
                {activeSession.accelerator} {isZh ? '释放待确认 — 可能仍在计费' : 'Cleanup Pending — Billing May Continue'}
              </div>
              <p className="text-lab-secondary">
                {isZh ? '远端释放未确认，后台重试核验中。' : 'Termination unverified; background reconciliation retrying.'}
              </p>
            </div>
          </div>
          <button type="button" onClick={() => onRequestStopSession(activeSession)} className="lab-btn lab-btn-danger">
            {isZh ? '重试释放' : 'Retry Stop'}
          </button>
        </div>
      )}

      {/* Active Sessions (Multi-Session + Honest Statuses) */}
      {isActive &&
        activeList.map((sess, idx) => {
          const st = sess.status.toUpperCase();
          const isPrimary = idx === 0;
          const isClean = st === 'CLEANUP_PENDING';
          const isRun = st === 'RUNNING';
          return (
            <section
              key={sess.id}
              className="lab-panel lab-panel-drafted p-5 space-y-4"
              data-testid={isPrimary ? 'active-runtime-panel' : `active-session-card-${sess.id}`}
            >
              <div data-testid="active-session-card" className="space-y-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="space-y-1.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className={`lab-badge ${
                          isClean
                            ? 'lab-badge-warn'
                            : overview.mock_mode
                              ? 'lab-badge-sim'
                              : 'lab-badge-active'
                        }`}
                      >
                        <span
                          className={`lab-dot lab-dot-pulse ${
                            isClean
                              ? 'lab-dot-warn'
                              : overview.mock_mode
                                ? 'lab-dot-sim'
                                : 'lab-dot-active'
                          }`}
                        />
                        {stLabel(st)}
                      </span>
                      <h2 className="text-lg font-semibold text-lab-primary">
                        {sess.accelerator} · {sess.name}
                      </h2>
                    </div>
                    <div className="flex flex-wrap items-center gap-4 text-xs text-lab-secondary">
                      <SessionTimer startedAt={sess.started_at} lang={lang} />
                      <span className="tabular-nums">
                        {isZh ? (overview.mock_mode ? '模拟已耗 ' : '已耗 ') : 'Used '}
                        <strong className="text-lab-primary">
                          {formatCuDisplay(sess.cu_used, 'ledger')} CU
                        </strong>
                        {sess.cu_cap !== null && <> / {formatCuDisplay(sess.cu_cap)} CU</>}
                      </span>
                      {sess.stop_buffer_cu !== undefined && sess.stop_buffer_cu > 0 && (
                        <span className="tabular-nums text-lab-muted">
                          +{formatCuDisplay(sess.stop_buffer_cu)} CU
                        </span>
                      )}
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    {isRun && onOpenTerminal && (
                      <button type="button" onClick={() => onOpenTerminal(sess)} className="lab-btn lab-btn-secondary lab-btn-sm">
                        {isZh ? '终端' : 'Term'}
                      </button>
                    )}
                    {isRun && onOpenSsh && (
                      <button type="button" onClick={() => onOpenSsh(sess)} className="lab-btn lab-btn-secondary lab-btn-sm">
                        SSH
                      </button>
                    )}
                    {isRun && onOpenFiles && (
                      <button type="button" onClick={() => onOpenFiles(sess)} className="lab-btn lab-btn-secondary lab-btn-sm">
                        {isZh ? '文件' : 'Files'}
                      </button>
                    )}
                    {isRun && (
                      <button
                        type="button"
                        onClick={() => (onOpenTools ? onOpenTools(sess) : onNavigate('/tools'))}
                        className="lab-btn lab-btn-secondary lab-btn-sm"
                      >
                        <Wrench className="w-3.5 h-3.5" />
                        <span>{isZh ? '工具' : 'Tools'}</span>
                      </button>
                    )}
                    {isClean && !sess.provider_id && (
                      <button
                        type="button"
                        disabled={reconcilingId === sess.id}
                        onClick={() => void handleReconcile(sess.id)}
                        className="lab-btn lab-btn-secondary lab-btn-sm"
                      >
                        {isZh ? '清理确认' : 'Verify & Clear'}
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => onRequestStopSession(sess)}
                      data-testid={isPrimary ? 'stop-active-session-btn' : 'stop-session-btn'}
                      className="lab-btn lab-btn-danger lab-btn-sm"
                    >
                      <OctagonAlert className="w-3.5 h-3.5" />
                      <span>{isClean ? (isZh ? '重试释放' : 'Retry Stop') : isZh ? '停止' : 'Stop'}</span>
                    </button>
                  </div>
                </div>

                {isPrimary && (
                  <>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                      <div className="lab-elevated p-3 flex items-center justify-between gap-2">
                        <span className="flex items-center gap-2 text-lab-secondary">
                          <Clock className="w-4 h-4 shrink-0" />
                          {isZh ? '防空转保护' : 'Idle Watchdog'}
                        </span>
                        <span className="font-medium text-lab-primary">
                          {overview.watchdog.enabled
                            ? overview.watchdog.veto_reason
                              ? `${isZh ? '拦截：' : 'Veto: '}${overview.watchdog.veto_reason}`
                              : `${overview.watchdog.idle_minutes}m · ${overview.watchdog.gpu_busy_pct}%`
                            : isZh
                              ? '已关闭'
                              : 'Off'}
                        </span>
                      </div>
                      <div className="lab-elevated p-3 flex items-center justify-between gap-2">
                        <span className="flex items-center gap-2 text-lab-secondary">
                          <ShieldCheck className="w-4 h-4 text-sig-live shrink-0" />
                          {isZh ? '预算剩余' : 'Cap Left'}
                        </span>
                        <span className="tabular-nums font-medium text-lab-primary">
                          {sess.cu_cap !== null
                            ? `${formatCuDisplay(Math.max(0, sess.cu_cap - sess.cu_used))} CU`
                            : isZh
                              ? '滚动 1h'
                              : 'Rolling 1h'}
                        </span>
                      </div>
                    </div>

                    <SyncedTelemetryLanes
                      samples={overview.telemetry_history}
                      ratePerHour={sess.rate_per_hour}
                      vramCeilingGib={
                        overview.accelerators.find((g) => g.id === sess.accelerator)?.usable_vram_gib ??
                        overview.accelerators.find((g) => g.id === sess.accelerator)?.vram_gb ??
                        (sess.vram_total_mb ? Number((sess.vram_total_mb / 1024).toFixed(1)) : 15)
                      }
                      lang={lang}
                    />
                  </>
                )}
              </div>
            </section>
          );
        })}

      {/* Show GPU Launch Panel whenever a slot is available */}
      {availSlots > 0 && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <section className="lab-panel lab-panel-drafted lab-enter p-4 sm:p-5 lg:col-span-5 flex flex-col justify-between gap-4">
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="lab-plate-stamp">FIG. 01 · ZERO-CU TOPOLOGY</span>
                <span className="lab-badge lab-badge-sim">
                  <span className="lab-dot lab-dot-sim" />
                  {isZh ? '0-CU 默认着陆 · 零算力消耗' : '0-CU Default Landing · Zero Spend'}
                </span>
              </div>
              <h1 className="text-lg font-semibold text-lab-primary">
                {isZh ? '先在 0-CU 学院模拟，再按需上卡' : 'Simulate at 0 CU First, Launch on Demand'}
              </h1>
              <p className="text-sm text-lab-secondary">
                {isZh
                  ? '本地验证 LoRA 参数、GiB 显存、DDIM 调度与 JSONL 质检，再编译至队列。'
                  : 'Verify LoRA math, GiB VRAM, DDIM steps & JSONL quality locally before spending CU.'}
              </p>

              <ComputeTopologyStage
                selectedSpec={selectedSpec}
                lang={lang}
                onNavigate={onNavigate}
                onPreviewGpu={openCostReceipt}
              />

              {!canUseCompute && (
                <div className="lab-alert lab-alert-notice text-xs space-y-1">
                  <div className="font-semibold">{isZh ? '0-CU 学习模式' : '0-CU Learner Mode'}</div>
                  <p className="text-lab-secondary">
                    {isZh ? '4 个交互实验室免费可用；如需云端 GPU 请联系管理员。' : 'All 4 labs unlocked. Request compute quota to launch GPUs.'}
                  </p>
                </div>
              )}

              {draft.spec && (
                <div className="lab-elevated p-3 text-xs space-y-1">
                  <div className="font-medium text-lab-primary">
                    {isZh ? '已暂存实验规格 (0 CU)' : 'Staged ExperimentSpec (0 CU)'}
                  </div>
                  <div className="lab-mono text-lab-secondary truncate">
                    {draft.spec.model_id} · r={draft.spec.lora_rank ?? 16} ·{' '}
                    {draft.spec.quant ?? 'nf4'}
                  </div>
                </div>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2.5 pt-2">
              <button
                type="button"
                onClick={() => onNavigate('/learn')}
                data-testid="hero-open-learn-btn"
                className="lab-btn lab-btn-secondary flex-1"
              >
                <GraduationCap className="w-4 h-4 text-sig-sim" />
                <span>{isZh ? '进入 0-CU 学院' : 'Open 0-CU Studio'}</span>
                <ArrowRight className="w-4 h-4" />
              </button>
              <button
                type="button"
                onClick={() => onNavigate('/queue')}
                className="lab-btn lab-btn-ghost"
              >
                {isZh ? '批处理队列' : 'Batch Queue'}
              </button>
            </div>
          </section>

          <section
            className="lab-panel lab-panel-drafted lab-enter p-4 sm:p-5 lg:col-span-7 flex flex-col justify-between gap-4"
            data-testid="gpu-selector-panel"
          >
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div className="space-y-0.5">
                  <div className="lab-plate-stamp">SPEC. 02 · GPU FLEET</div>
                  <h2 className="text-base font-semibold text-lab-primary">
                    {isZh ? '选择目标加速卡' : 'Select Target Accelerator'}
                  </h2>
                  <p className="text-xs text-lab-muted">
                    {isZh ? '启动须经费用收据确认与原子配额预留' : 'Explicit receipt confirmation & atomic reserve'}
                  </p>
                </div>
                <Cpu className="w-4 h-4 text-lab-muted shrink-0" />
              </div>

              {/* Compact 5-row Hardware Radiogroup (<= 148px target density on desktop) */}
              <div
                role="radiogroup"
                aria-label={isZh ? 'GPU 型号列表' : 'GPU Accelerators'}
                className="divide-y overflow-hidden"
                style={{
                  border: '1px solid var(--border-default)',
                  borderRadius: 'var(--radius-control)',
                }}
              >
                {overview.accelerators.map((gpu) => {
                  const selected = gpu.id === selectedSpec.id;
                  const allowed = isGpuAllowed(gpu.id);
                  return (
                    <button
                      key={gpu.id}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      data-testid={`gpu-card-${gpu.id}`}
                      onClick={() => onSelectGpu(gpu.id)}
                      className="w-full px-3 py-2 flex items-center justify-between gap-3 text-left text-xs min-h-[38px]"
                      style={{
                        backgroundColor: selected ? 'var(--bg-elevated)' : 'transparent',
                        borderTopColor: 'var(--border-subtle)',
                        borderLeft: `3px solid ${selected ? 'var(--accent-primary)' : 'transparent'}`,
                      }}
                    >
                      <div className="flex items-center gap-2.5 min-w-0">
                        <span
                          className="w-3.5 h-3.5 rounded-full inline-flex items-center justify-center shrink-0"
                          style={{
                            border: `2px solid ${
                              selected ? 'var(--accent-primary)' : 'var(--border-control)'
                            }`,
                          }}
                        >
                          {selected && (
                            <span
                              className="w-1.5 h-1.5 rounded-full"
                              style={{ backgroundColor: 'var(--accent-primary)' }}
                            />
                          )}
                        </span>
                        <span className="font-semibold text-lab-primary w-11">{gpu.id}</span>
                        <span className="text-lab-secondary tabular-nums">
                          {gpu.usable_vram_gib ?? gpu.vram_gb} GiB
                        </span>
                        <span className="hidden sm:inline text-lab-muted tabular-nums">
                          {gpu.tflops_fp16 === null || gpu.tflops_fp16 === undefined
                            ? isZh
                              ? 'FP16 未公开'
                              : 'FP16 N/A'
                            : `${gpu.tflops_fp16} TFLOPS`}
                        </span>
                        {!gpu.supports_bf16 && (
                          <span className="lab-badge lab-badge-neutral">No BF16</span>
                        )}
                      </div>

                      <div className="flex items-center gap-2 shrink-0">
                        {!allowed && (
                          <span className="lab-badge lab-badge-neutral">
                            {isZh ? '未授权' : 'Locked'}
                          </span>
                        )}
                        <span className="tabular-nums font-medium text-lab-primary">
                          {formatCuDisplay(gpu.rate_per_hour)} CU/h
                        </span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <div className="text-xs text-lab-secondary tabular-nums">
                {isZh
                  ? `已选 ${selectedSpec.id} · 15m 预估 ${formatCuDisplay(
                      (selectedSpec.rate_per_hour * 15) / 60
                    )} CU + 90s 缓冲`
                  : `Selected ${selectedSpec.id} · 15m est. ${formatCuDisplay(
                      (selectedSpec.rate_per_hour * 15) / 60
                    )} CU + 90s buffer`}
              </div>
              <button
                type="button"
                disabled={!canUseCompute || !isGpuAllowed(selectedSpec.id) || paidStartLocked}
                onClick={openCostReceipt}
                data-testid="preview-start-gpu-btn"
                className="lab-btn lab-btn-primary w-full sm:w-auto"
              >
                <Play className="w-4 h-4" />
                <span>{isZh ? '预览费用并启动' : 'Preview Cost & Start'}</span>
              </button>
            </div>
          </section>
        </div>
      )}

      {/* Consumption Receipt Start Confirmation Modal */}
      <Modal
        open={previewOpen}
        onClose={() => !submittingStart && setPreviewOpen(false)}
        title={isZh ? '启动 GPU 消费收据' : 'GPU Launch Receipt'}
        subtitle={isZh ? '确认前 0 CU；核对 Q/G 与降级策略' : '0 CU until confirmed. Review Q/G & fallback.'}
        testId="start-cost-modal"
        closeLabel={isZh ? '关闭对话框' : 'Close dialog'}
        footer={
          <>
            <button
              type="button"
              data-cancel-focus="true"
              data-autofocus="true"
              onClick={() => setPreviewOpen(false)}
              disabled={submittingStart}
              data-testid="start-modal-cancel"
              className="lab-btn lab-btn-secondary"
            >
              {isZh ? '留守 0 CU' : 'Stay at 0 CU'}
            </button>
            <button
              type="button"
              disabled={
                submittingStart ||
                uncertainStart ||
                identityChanged ||
                paidStartLocked ||
                !overview.bootstrapped ||
                !isGpuAllowed(selectedSpec.id) ||
                quoteLoading ||
                !serverQuote ||
                Boolean(quoteError) ||
                serverQuote.quota_ok === false
              }
              onClick={handleConfirmStart}
              data-testid="start-modal-confirm"
              className="lab-btn lab-btn-primary"
            >
              <Activity className="w-4 h-4" />
              <span>
                {submittingStart
                  ? isZh
                    ? '正在原子预留...'
                    : 'Reserving...'
                  : isZh
                    ? `确认启动 ${selectedSpec.id}`
                    : `Confirm & Start ${selectedSpec.id}`}
              </span>
            </button>
          </>
        }
      >
        {/* Pinned Mode Anchor */}
        <div
          className={`lab-alert text-xs font-medium ${
            overview.mock_mode ? 'lab-alert-sim' : 'lab-alert-warn'
          }`}
        >
          {overview.mock_mode
            ? isZh ? '本地模拟：确认消耗 0 真实 CU。' : 'Mock mode: 0 real CU.'
            : isZh ? '云端实卡：确认将分配计费 GPU。' : 'Live cloud: billable GPU.'}
        </div>

        {/* Session Name + Duration Presets */}
        <div className="space-y-2">
          <label className="flex items-center justify-between gap-2 text-xs text-lab-secondary">
            <span>{isZh ? '会话名称' : 'Session Name'}</span>
            <input
              type="text"
              value={sessName}
              onChange={(e) => setSessName(e.target.value)}
              placeholder={defaultSessName(selectedSpec.id, activeList)}
              data-testid="start-session-name-input"
              className="lab-input w-40 min-h-8 py-1 text-xs lab-mono"
            />
          </label>
          <div className="flex items-center justify-between text-xs font-medium text-lab-secondary">
            <span>{isZh ? '预算时长预设' : 'Budget Duration Preset'}</span>
            <label className="inline-flex items-center gap-1.5 font-normal">
              <span>{isZh ? '自定义(分)' : 'Custom (m)'}</span>
              <input
                type="number"
                min={5}
                max={240}
                step={5}
                value={durationDraft}
                onChange={(e) => {
                  const raw = e.target.value;
                  setDurationDraft(raw);
                  if (/^\d+$/.test(raw.trim())) {
                    const parsed = Number(raw.trim());
                    if (parsed >= 5 && parsed <= 240) setDurationMinutes(parsed);
                  }
                }}
                onBlur={commitDurationDraft}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    commitDurationDraft();
                  }
                }}
                className="lab-input w-20 min-h-11 sm:min-h-8 py-1 text-base sm:text-xs tabular-nums"
              />
            </label>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            {DURATION_PRESETS.map((p) => (
              <button
                key={p.minutes}
                type="button"
                onClick={() => {
                  setDurationMinutes(p.minutes);
                  setDurationDraft(String(p.minutes));
                }}
                className={`lab-btn lab-btn-sm ${
                  durationMinutes === p.minutes ? 'lab-btn-primary' : 'lab-btn-secondary'
                }`}
              >
                {isZh ? p.labelZh : p.labelEn}
              </button>
            ))}
          </div>
        </div>

        {quoteError && (
          <div
            role="alert"
            data-testid="quote-error-banner"
            className="lab-alert lab-alert-danger text-xs flex items-center justify-between gap-2"
          >
            <span>{quoteError}</span>
            <button
              type="button"
              onClick={() => setQuoteRetryTick((n) => n + 1)}
              className="lab-btn lab-btn-secondary lab-btn-sm shrink-0"
            >
              {isZh ? '重试报价' : 'Retry Quote'}
            </button>
          </div>
        )}

        {localizedQuoteBlocking && (
          <div
            role="alert"
            data-testid="quote-blocking-banner"
            className="lab-alert lab-alert-danger text-xs font-medium"
          >
            {localizedQuoteBlocking}
          </div>
        )}

        {/* Itemized Receipt */}
        <div className="lab-elevated p-3.5 space-y-2 text-xs">
          {(
            [
              [isZh ? '目标显卡 / 费率' : 'GPU / Rate', `${selectedSpec.id} · ${formatCuDisplay(selectedSpec.rate_per_hour)} CU/h`, 'font-semibold text-lab-primary'],
              [isZh ? '运行预算 Q' : 'Run Budget Q', `${formatCuDisplay(runBudgetCu, 'ledger')} CU`, 'text-lab-primary'],
              [isZh ? `${stopBufferSeconds}s 风险缓冲 G` : `${stopBufferSeconds}s Buffer G`, `${formatCuDisplay(stopBufferCu, 'ledger')} CU`, 'text-lab-primary'],
            ] as const
          ).map(([k, v, cls]) => (
            <div key={k} className="flex justify-between">
              <span className="text-lab-secondary">{k}</span>
              <span className={`tabular-nums ${cls}`}>{v}</span>
            </div>
          ))}
          <hr className="lab-divider" />
          <div className="flex justify-between font-semibold">
            <span className="text-lab-primary">
              {isZh ? '原子预留合计 (Q + G)' : 'Total Reserve (Q + G)'}
              {quoteLoading && <span className="ml-1 text-lab-muted font-normal">…</span>}
            </span>
            <span className="tabular-nums text-lab-primary">{formatCuDisplay(totalReserveCu, 'ledger')} CU</span>
          </div>
          {fallbackMode === 'explicit_higher_cap' && typeof serverQuote?.max_case_total_reservation_cu === 'number' && (
            <div className="flex justify-between text-lab-secondary tabular-nums">
              <span>{isZh ? 'Mode B 最高预留' : 'Mode B Max Reserve'}</span>
              <span className="lab-mono font-medium">{formatCuDisplay(serverQuote.max_case_total_reservation_cu, 'ledger')} CU</span>
            </div>
          )}
          {availableHeadroomCu != null && (
            <div className="flex justify-between text-lab-secondary tabular-nums pt-0.5">
              <span>{isZh ? '可用 → 预留 → 剩余' : 'Avail → Res → Left'}</span>
              <span className="lab-mono">
                {formatCuDisplay(availableHeadroomCu)} → {formatCuDisplay(totalReserveCu, 'ledger')} →{' '}
                <strong className={remainingAfterReserveCu != null && remainingAfterReserveCu < 0 ? 'text-sig-danger' : 'text-lab-primary'}>
                  {remainingAfterReserveCu != null ? formatCuDisplay(remainingAfterReserveCu) : '—'} CU
                </strong>
              </span>
            </div>
          )}
          <p className="text-lab-muted pt-1">
            {isZh ? '注：到预算或空转自动停机；90s 缓冲非上游释放时限保证。' : 'Note: Auto-stops on cap/idle; 90s buffer is risk reserve, not release guarantee.'}
          </p>
        </div>

        {/* 3-State Fallback Policy */}
        <div className="space-y-2 text-xs">
          <div className="font-medium text-lab-secondary">{isZh ? 'HTTP 503 缺卡降级策略' : '503 Fallback Policy'}</div>
          {(
            [
              ['strict_non_increasing', isZh ? 'Mode A（默认）：仅降级至同价或更低费率显卡' : 'Mode A (Default): Equal/lower CU/h only'],
              ['no_fallback', isZh ? '不降级：缺卡直接返回 503' : 'No Fallback: Fail on 503'],
              ['explicit_higher_cap', isZh ? 'Mode B（显式上限）：在指定费率上限内换卡并重算 Q/G' : 'Mode B (Cap): Allow fallback up to max CU/h'],
            ] as const
          ).map(([val, lbl]) => (
            <label key={val} className="flex items-start gap-2 cursor-pointer">
              <input type="radio" name="fallback-mode" checked={fallbackMode === val} onChange={() => setFallbackMode(val)} className="mt-0.5" />
              <span className={val === 'strict_non_increasing' ? 'text-lab-primary' : 'text-lab-secondary'}>{lbl}</span>
            </label>
          ))}
          {fallbackMode === 'explicit_higher_cap' && (
            <div className="pl-6 flex items-center gap-2">
              <label htmlFor="max-rate-cap" className="text-lab-secondary">{isZh ? '最高费率 (CU/h):' : 'Max rate (CU/h):'}</label>
              <input
                id="max-rate-cap"
                type="number"
                min={selectedSpec.rate_per_hour}
                max={20}
                step={0.5}
                value={maxRateCap}
                onChange={(e) => setMaxRateCap(Number(e.target.value))}
                className="lab-input w-28 min-h-11 sm:min-h-9 py-1 text-base sm:text-xs tabular-nums"
              />
            </div>
          )}
        </div>

        <label className="flex items-center gap-2 text-xs text-lab-secondary cursor-pointer">
          <input type="checkbox" checked={allowScheduler} onChange={(e) => setAllowScheduler(e.target.checked)} className="lab-checkbox" />
          <span>{isZh ? '允许队列调度器自动使用此实例' : 'Allow Batch Queue Scheduler on this runtime'}</span>
        </label>

        {startError && (
          <div role="alert" data-testid="start-modal-error" className="lab-alert lab-alert-danger text-xs space-y-2">
            <div>{startError}</div>
            {uncertainStart && (
              <button
                type="button"
                onClick={() => void onRefreshState(true).then(() => setUncertainStart(false))}
                className="lab-btn lab-btn-secondary lab-btn-sm"
              >
                {isZh ? '立即核验状态' : 'Verify now'}
              </button>
            )}
          </div>
        )}
      </Modal>
    </div>
  );
};

export default CockpitView;
