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
  externalStartGpuRequest?: AcceleratorId | null;
  onConsumedStartGpuRequest?: () => void;
}

const DURATION_PRESETS = [
  { minutes: 15, labelZh: '15 分钟 (首飞默认)', labelEn: '15m (Default)' },
  { minutes: 30, labelZh: '30 分钟', labelEn: '30m' },
  { minutes: 60, labelZh: '1 小时', labelEn: '1h' },
  { minutes: 120, labelZh: '2 小时', labelEn: '2h' },
] as const;

/**
 * Interactive 60fps Compute-Node Topology Stage (Swiss Architectural Technical Plate, pure SVG, zero CSS gradients).
 * Links 0-CU Local Sim -> Recipe Compile -> Atomic CU Guard -> Selected Target GPU.
 */
const ComputeTopologyStage: React.FC<{
  selectedSpec: AcceleratorSpec;
  lang: Lang;
  onNavigate: (path: RoutePath) => void;
  onPreviewGpu: () => void;
}> = ({ selectedSpec, lang, onNavigate, onPreviewGpu }) => {
  const isZh = lang === 'zh';
  const [paused, setPaused] = useState(false);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const vramGib = selectedSpec.usable_vram_gib ?? selectedSpec.vram_gb;
  // Negative-phase begin offsets eliminate any initial (0,0) ghost dot before SMIL starts (FE-05)
  const buses = [
    { id: 'topo-b1', d: 'M 75.5 80 C 110 80, 124 58, 159.5 58', color: 'var(--sig-sim)', phase: -0.1 },
    { id: 'topo-b2', d: 'M 184.5 58 C 224 58, 234 98, 273.5 98', color: 'var(--sig-live)', phase: -0.72 },
    { id: 'topo-b3', d: 'M 298.5 98 C 336 98, 346 72, 384.5 72', color: 'var(--accent-primary)', phase: -1.34 },
  ];
  const packetOffsets = [0, -1.05];
  const crosshairs: readonly [number, number][] = [
    [12, 12],
    [448, 12],
    [12, 160],
    [448, 160],
  ];
  const coordCols = [
    { x: 60, code: '00' },
    { x: 172, code: '01' },
    { x: 286, code: '02' },
    { x: 400, code: '03' },
  ];

  const onActionKey = (fn: () => void) => (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      fn();
    }
  };

  const togglePause = () => {
    const next = !paused;
    setPaused(next);
    const el = svgRef.current;
    if (el && typeof el.pauseAnimations === 'function') {
      if (next) el.pauseAnimations();
      else el.unpauseAnimations();
    }
  };

  return (
    <div
      data-testid="compute-topology-stage"
      className={`rounded-[8px] overflow-hidden ${paused ? 'lab-topo-paused' : ''}`}
      style={{
        backgroundColor: 'var(--bg-canvas)',
        border: '1px solid var(--border-default)',
      }}
    >
      <div className="flex items-center justify-between px-3 py-1.5 text-[11px] lab-mono" style={{ borderBottom: '1px solid var(--border-subtle)' }}>
        <span className="text-lab-muted">{isZh ? '0-CU 拓扑管线' : '0-CU PIPELINE'}</span>
        <div className="flex items-center gap-2">
          <span className="text-accent-primary font-semibold">
            {selectedSpec.id} · {formatCuDisplay(selectedSpec.rate_per_hour)} CU/h
          </span>
          <button
            type="button"
            onClick={togglePause}
            aria-pressed={paused}
            aria-label={paused ? (isZh ? '恢复拓扑动画' : 'Resume topology animation') : (isZh ? '暂停拓扑动画' : 'Pause topology animation')}
            className="lab-badge lab-badge-neutral cursor-pointer"
          >
            {paused ? <Play className="w-3 h-3" /> : <Pause className="w-3 h-3" />}
            <span>{paused ? 'RUN' : 'PAUSE'}</span>
          </button>
        </div>
      </div>

      <svg
        ref={svgRef}
        viewBox="0 0 460 156"
        className="w-full h-auto block"
        role="group"
        aria-label={isZh ? '0-CU 算力拓扑管线' : '0-CU Compute Pipeline Topology'}
        fontFamily="var(--font-sans)"
      >
        <defs>
          <pattern id="lab-topo-grid" width="16" height="16" patternUnits="userSpaceOnUse">
            <circle cx="2" cy="2" r="0.9" fill="var(--border-control)" opacity="0.28" />
          </pattern>
          {buses.map((bus) => (
            <path key={bus.id} id={bus.id} d={bus.d} />
          ))}
        </defs>

        <rect x="0" y="0" width="460" height="156" fill="url(#lab-topo-grid)" />
        <rect x="5" y="5" width="450" height="146" rx="4" fill="none" stroke="var(--border-subtle)" strokeWidth="1" />

        <g stroke="var(--border-control)" strokeWidth="1" opacity="0.65" aria-hidden="true">
          {crosshairs.map(([cx, cy]) => (
            <path key={`${cx}-${cy}`} d={`M ${cx - 3.5} ${cy > 140 ? 144 : cy} H ${cx + 3.5} M ${cx} ${(cy > 140 ? 144 : cy) - 3.5} V ${(cy > 140 ? 144 : cy) + 3.5}`} />
          ))}
        </g>

        <g aria-hidden="true">
          <line x1="74" y1="22" x2="158" y2="22" stroke="var(--border-default)" strokeWidth="1" strokeDasharray="3 3" />
          <line x1="186" y1="22" x2="272" y2="22" stroke="var(--border-default)" strokeWidth="1" strokeDasharray="3 3" />
          <line x1="300" y1="22" x2="386" y2="22" stroke="var(--border-default)" strokeWidth="1" strokeDasharray="3 3" />
          {coordCols.map((col) => (
            <text key={col.code} x={col.x} y="25" textAnchor="middle" fontFamily="var(--font-mono)" fontSize="9" fontWeight="600" fill="var(--text-muted)">
              {col.code}
            </text>
          ))}
        </g>

        {buses.map((bus) => (
          <g key={bus.id}>
            <path d={bus.d} fill="none" stroke="var(--border-default)" strokeWidth="2.4" />
            <path d={bus.d} fill="none" stroke={bus.color} strokeWidth="2.3" strokeLinecap="round" className="lab-bus-flow" opacity="0.92" />
            {packetOffsets.map((offset, idx) => {
              const beginAttr = `${(bus.phase + offset).toFixed(2)}s`;
              return (
                <g key={`${bus.id}-p${idx}`} className="lab-topo-packet" aria-hidden="true">
                  <animateMotion dur="2.1s" begin={beginAttr} repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1">
                    <mpath href={`#${bus.id}`} />
                  </animateMotion>
                  <circle r="8" fill={bus.color} opacity="0.22" />
                  <circle r="4.2" fill={bus.color} stroke="var(--bg-surface)" strokeWidth="1.4" />
                </g>
              );
            })}
          </g>
        ))}

        {/* 4 Interactive Topology Nodes */}
        {(
          [
            {
              key: 'sim', x: 60, y: 80, ty: 114,
              aria: isZh ? '前往 0-CU 仿真核学院' : 'Open Local Sim Studio',
              onAct: () => onNavigate('/learn'),
              shape: (
                <>
                  <path d="M 53.5 64.5 H 66.5 L 75.5 73.5 V 86.5 L 66.5 95.5 H 53.5 L 44.5 86.5 V 73.5 Z" fill="var(--bg-surface)" stroke="var(--sig-sim)" strokeWidth="1.9" />
                  <circle cx="60" cy="80" r="5.2" fill="var(--sig-sim)" className="lab-node-core-breath" />
                </>
              ),
              title: isZh ? '0-CU 仿真核' : 'Local Sim', sub: '0.00 CU', subCol: 'var(--sig-sim)',
            },
            {
              key: 'queue', x: 172, y: 58, ty: 88,
              aria: isZh ? '前往配方编译与批处理队列' : 'Open Compile Batch Queue',
              onAct: () => onNavigate('/queue'),
              shape: (
                <>
                  <circle cx="172" cy="58" r="12.5" fill="var(--bg-surface)" stroke="var(--border-control)" strokeWidth="1.7" />
                  <circle cx="172" cy="58" r="4.5" fill="var(--text-primary)" />
                </>
              ),
              title: isZh ? '配方编译' : 'Compile', sub: isZh ? '批处理队列' : 'Batch Queue', subCol: 'var(--text-muted)',
            },
            {
              key: 'guard', x: 286, y: 98, ty: 128,
              aria: isZh ? '查看配额与账本保护' : 'Open Quota & Ledger Guard',
              onAct: () => onNavigate('/analytics'),
              shape: (
                <>
                  <circle cx="286" cy="98" r="12.5" fill="var(--bg-surface)" stroke="var(--sig-live)" strokeWidth="1.7" />
                  <path d="M 286 92.6 L 291.4 98 L 286 103.4 L 280.6 98 Z" fill="var(--sig-live)" />
                </>
              ),
              title: isZh ? '原子预留闸' : 'CU Guard', sub: 'Q + 90s G', subCol: 'var(--sig-live)',
            },
            {
              key: 'gpu', x: 400, y: 72, ty: 106,
              aria: isZh ? `预览 ${selectedSpec.id} 费用` : `Preview ${selectedSpec.id} Cost`,
              onAct: onPreviewGpu,
              shape: (
                <>
                  <path d="M 393.5 56.5 H 406.5 L 415.5 65.5 V 78.5 L 406.5 87.5 H 393.5 L 384.5 78.5 V 65.5 Z" fill="var(--bg-surface)" stroke="var(--accent-primary)" strokeWidth="1.9" />
                  <circle cx="400" cy="72" r="5.2" fill="var(--accent-primary)" />
                </>
              ),
              title: selectedSpec.id, sub: `${vramGib} GiB`, subCol: 'var(--accent-primary)', monoTitle: true,
            },
          ] as const
        ).map((n) => (
          <g key={n.key} role="button" tabIndex={0} aria-label={n.aria} onClick={n.onAct} onKeyDown={onActionKey(n.onAct)} style={{ cursor: 'pointer' }}>
            {n.shape}
            <text x={n.x} y={n.ty} textAnchor="middle" fontFamily={'monoTitle' in n ? 'var(--font-mono)' : undefined} fontSize="11.5" fontWeight={'monoTitle' in n ? '700' : '600'} fill="var(--text-primary)" className="hidden sm:block">{n.title}</text>
            <text x={n.x} y={n.ty + 14} textAnchor="middle" fontFamily="var(--font-mono)" fontSize="10" fill={n.subCol} className="hidden sm:block">{n.sub}</text>
          </g>
        ))}
      </svg>

      {/* <640px HTML node labels (>=12px legible touch targets, FE-05) */}
      <div className="sm:hidden grid grid-cols-4 gap-1 p-2 text-xs text-center" style={{ borderTop: '1px solid var(--border-subtle)' }}>
        {(
          [
            [() => onNavigate('/learn'), 'text-sig-sim font-medium', isZh ? '0-CU 仿真' : 'Sim'],
            [() => onNavigate('/queue'), 'text-lab-primary font-medium', isZh ? '配方编译' : 'Compile'],
            [() => onNavigate('/analytics'), 'text-sig-live font-medium', isZh ? '预留闸' : 'Guard'],
            [onPreviewGpu, 'text-accent-primary font-semibold lab-mono', selectedSpec.id],
          ] as const
        ).map(([fn, cls, lbl]) => (
          <button key={lbl} type="button" onClick={fn} className={`py-1.5 rounded ${cls}`}>{lbl}</button>
        ))}
      </div>
    </div>
  );
};

/**
 * Synced 3-lane SVG Telemetry Sparklines (GPU% / VRAM / CU/h step line).
 * Discontinuous missing samples render as true gaps rather than synthetic zeros.
 */
const SyncedTelemetryLanes: React.FC<{
  samples: TelemetrySample[];
  ratePerHour: number;
  vramCeilingGib: number;
  lang: Lang;
}> = ({ samples, ratePerHour, vramCeilingGib, lang }) => {
  const isZh = lang === 'zh';
  const width = 420;
  const height = 56;
  const gridYs = [0.25, 0.5, 0.75].map((f) =>
    Number((height - 4 - f * (height - 8)).toFixed(1))
  );

  const buildSeries = (extractor: (s: TelemetrySample) => number | null, maxVal: number) => {
    if (samples.length < 1 || maxVal <= 0) {
      return { path: '', lastPt: null as { x: number; y: number } | null };
    }
    const stepX = samples.length > 1 ? width / (samples.length - 1) : 0;
    let d = '';
    let drawing = false;
    let lastPt: { x: number; y: number } | null = null;
    samples.forEach((s, i) => {
      const val = extractor(s);
      if (val === null || !Number.isFinite(val)) {
        drawing = false;
        return;
      }
      const x = Number((samples.length > 1 ? i * stepX : width).toFixed(1));
      const clamped = Math.max(0, Math.min(maxVal, val));
      const y = Number((height - 4 - (clamped / maxVal) * (height - 8)).toFixed(1));
      lastPt = { x, y };
      if (samples.length >= 2) {
        d += drawing ? ` L ${x} ${y}` : ` M ${x} ${y}`;
        drawing = true;
      }
    });
    return { path: d, lastPt };
  };

  const maxVram =
    Number.isFinite(vramCeilingGib) && vramCeilingGib > 0
      ? vramCeilingGib
      : samples.reduce(
          (m, s) =>
            s.vram_total_gb !== null && s.vram_total_gb > 0 ? Math.max(m, s.vram_total_gb) : m,
          1
        );
  const gpuSeries = buildSeries((s) => s.gpu_util, 100);
  const vramSeries = buildSeries((s) => s.vram_used_gb, maxVram);
  const maxRate = Math.max(1, ratePerHour * 1.2);
  const rateSeries = buildSeries((s) => s.rate_per_hour ?? ratePerHour, maxRate);

  const lanes = [
    {
      label: isZh ? 'GPU 利用率 (%)' : 'GPU Util (%)',
      ...gpuSeries,
      color: 'var(--viz-1)',
    },
    {
      label: isZh ? `显存占用 (/${maxVram} GiB)` : `VRAM (/${maxVram} GiB)`,
      ...vramSeries,
      color: 'var(--viz-3)',
    },
    {
      label: isZh ? '计费速率 (CU/h)' : 'Burn Rate (CU/h)',
      ...rateSeries,
      color: 'var(--sig-active)',
    },
  ];

  return (
    <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
      {lanes.map((lane) => (
        <div key={lane.label} className="lab-elevated p-3 space-y-1.5">
          <div className="text-xs text-lab-secondary">{lane.label}</div>
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="w-full h-14 overflow-visible"
            role="img"
            aria-label={lane.label}
          >
            {gridYs.map((gy) => (
              <line
                key={gy}
                x1="0"
                y1={gy}
                x2={width}
                y2={gy}
                stroke="var(--border-subtle)"
                strokeWidth="1"
                strokeDasharray="3 3"
              />
            ))}
            <line
              x1="0"
              y1={height - 4}
              x2={width}
              y2={height - 4}
              stroke="var(--border-subtle)"
              strokeWidth="1"
            />
            {lane.path ? (
              <path
                d={lane.path}
                fill="none"
                stroke={lane.color}
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            ) : !lane.lastPt ? (
              <text x="4" y={height / 2 + 4} fill="var(--text-muted)" fontSize="12">
                {isZh ? '等待采样...' : 'Awaiting samples...'}
              </text>
            ) : null}
            {lane.lastPt && (
              <g transform={`translate(${lane.lastPt.x}, ${lane.lastPt.y})`}>
                <circle
                  cx="0"
                  cy="0"
                  r="5"
                  fill="none"
                  stroke={lane.color}
                  strokeWidth="1.5"
                  className="lab-node-ring-outer"
                />
                <circle
                  cx="0"
                  cy="0"
                  r="3.2"
                  fill={lane.color}
                  stroke="var(--bg-surface)"
                  strokeWidth="1.3"
                />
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

  const activeSession = overview.active_session;
  const activeStatus = activeSession?.status.toUpperCase() ?? 'IDLE';
  const isActive =
    activeStatus === 'RUNNING' ||
    activeStatus === 'STARTING' ||
    activeStatus === 'STOPPING' ||
    activeStatus === 'CLEANUP_PENDING';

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
    setStartError(null);
    setPreviewOpen(true);
    onConsumedStartGpuRequest?.();
  }, [
    externalStartGpuRequest,
    onSelectGpu,
    overview.mock_mode,
    overview.instance_id,
    onConsumedStartGpuRequest,
  ]);

  const openCostReceipt = () => {
    setOpenedMockMode(overview.mock_mode);
    setOpenedInstanceId(overview.instance_id);
    if (!uncertainStart) setIdempotencyKey(generateIdempotencyKey('start'));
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
          session_name: 'main',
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
                {formatCuDisplay(activeSession.rate_per_hour)} CU/h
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
        <div
          role="alert"
          data-testid="cleanup-pending-alert"
          className="lab-panel lab-rail-warn p-4 flex flex-wrap items-center justify-between gap-3"
        >
          <div className="flex items-start gap-3 min-w-0 flex-1">
            <AlertTriangle className="w-5 h-5 text-sig-warn shrink-0 mt-0.5" />
            <div className="space-y-1 text-xs">
              <div className="text-sm font-semibold text-lab-primary">
                {isZh
                  ? `${activeSession.accelerator} 清理待确认 — 可能仍在持续计费`
                  : `${activeSession.accelerator} Cleanup Pending — Billing May Continue`}
              </div>
              <p className="text-lab-secondary">
                {isZh
                  ? '远端释放尚未返回最终确认回执，系统正在后台退避核验，绝不伪造已停止状态或归零燃速。'
                  : 'Provider termination is not yet verified. Background reconciliation is retrying; status will not fake Stopped.'}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => onRequestStopSession(activeSession)}
            className="lab-btn lab-btn-danger"
          >
            {isZh ? '重试释放' : 'Retry Stop'}
          </button>
        </div>
      )}

      {/* RUNNING / STARTING / STOPPING State-Driven Active Panel */}
      {isActive && activeSession ? (
        <section
          className="lab-panel lab-panel-drafted p-5 space-y-4"
          data-testid="active-runtime-panel"
        >
          <div className="lab-plate-stamp">LIVE · 3-LANE TELEMETRY</div>
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="space-y-1.5">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`lab-badge ${
                    activeStatus === 'CLEANUP_PENDING'
                      ? 'lab-badge-warn'
                      : overview.mock_mode
                        ? 'lab-badge-sim'
                        : 'lab-badge-active'
                  }`}
                >
                  <span
                    className={`lab-dot lab-dot-pulse ${
                      activeStatus === 'CLEANUP_PENDING'
                        ? 'lab-dot-warn'
                        : overview.mock_mode
                          ? 'lab-dot-sim'
                          : 'lab-dot-active'
                    }`}
                  />
                  {activeStatus}
                </span>
                <h2 className="text-lg font-semibold text-lab-primary">
                  {activeSession.accelerator} · {activeSession.name}
                </h2>
              </div>
              <div className="flex flex-wrap items-center gap-4 text-xs text-lab-secondary">
                <SessionTimer startedAt={activeSession.started_at} lang={lang} />
                <span className="tabular-nums">
                  {overview.mock_mode
                    ? isZh
                      ? '模拟已耗 '
                      : 'Sim used '
                    : isZh
                      ? '本次已耗 '
                      : 'Burned '}
                  <strong className="text-lab-primary">
                    {formatCuDisplay(activeSession.cu_used, 'ledger')} CU
                  </strong>
                  {activeSession.cu_cap !== null && (
                    <> / {formatCuDisplay(activeSession.cu_cap)} CU</>
                  )}
                </span>
                {activeSession.stop_buffer_cu !== undefined && activeSession.stop_buffer_cu > 0 && (
                  <span className="tabular-nums text-lab-muted">
                    +{formatCuDisplay(activeSession.stop_buffer_cu)} CU ({isZh ? '90s 缓冲' : '90s buffer'})
                  </span>
                )}
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => onNavigate('/tools')}
                className="lab-btn lab-btn-secondary"
              >
                <Wrench className="w-4 h-4" />
                <span>{isZh ? '打开工具工作区' : 'Workspace Tools'}</span>
              </button>
              <button
                type="button"
                onClick={() => onRequestStopSession(activeSession)}
                data-testid="stop-active-session-btn"
                className="lab-btn lab-btn-danger"
              >
                <OctagonAlert className="w-4 h-4" />
                <span>{isZh ? '停止当前实例' : 'Stop Runtime'}</span>
              </button>
            </div>
          </div>

          {/* Dual Guardrail Strip (Hard Cap + Dual-Signal Watchdog) */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
            <div className="lab-elevated p-3 flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Clock className="w-4 h-4 text-lab-secondary shrink-0" />
                <span className="text-lab-secondary">
                  {isZh ? '双信号防空转保护' : 'Dual-Signal Idle Watchdog'}
                </span>
              </div>
              <span className="font-medium text-lab-primary">
                {overview.watchdog.enabled
                  ? overview.watchdog.veto_reason
                    ? `${isZh ? '保护拦截：' : 'Veto: '}${overview.watchdog.veto_reason}`
                    : `${overview.watchdog.idle_minutes}m · ${overview.watchdog.gpu_busy_pct}%`
                  : isZh
                    ? '已关闭'
                    : 'Disabled'}
              </span>
            </div>

            <div className="lab-elevated p-3 flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-sig-live shrink-0" />
                <span className="text-lab-secondary">
                  {overview.mock_mode
                    ? isZh
                      ? '模拟预算剩余'
                      : 'Sim Budget Left'
                    : isZh
                      ? '硬限预算剩余'
                      : 'Hard Cap Remaining'}
                </span>
              </div>
              <span className="tabular-nums font-medium text-lab-primary">
                {activeSession.cu_cap !== null
                  ? `${formatCuDisplay(Math.max(0, activeSession.cu_cap - activeSession.cu_used))} CU`
                  : isZh
                    ? '按滚动 1h 预留'
                    : 'Rolling 1h reserve'}
              </span>
            </div>
          </div>

          <SyncedTelemetryLanes
            samples={overview.telemetry_history}
            ratePerHour={activeSession.rate_per_hour}
            vramCeilingGib={
              overview.accelerators.find((g) => g.id === activeSession.accelerator)?.usable_vram_gib ??
              overview.accelerators.find((g) => g.id === activeSession.accelerator)?.vram_gb ??
              (activeSession.vram_total_mb ? Number((activeSession.vram_total_mb / 1024).toFixed(1)) : 15)
            }
            lang={lang}
          />
        </section>
      ) : (
        /* IDLE State-Driven Dual Column: Left = 0-CU Learn & Draft, Right = 5-GPU Compact Selector */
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
                  ? '在浏览器本地以精确公式验证 LoRA 参数量、GiB 显存堆栈、确定性 DDIM 调度与 JSONL 数据集质检，再无损编译至批处理队列。'
                  : 'Verify heterogeneous LoRA math, GiB VRAM budgets, deterministic DDIM schedules, and JSONL quality locally before committing a single Compute Unit.'}
              </p>

              <ComputeTopologyStage
                selectedSpec={selectedSpec}
                lang={lang}
                onNavigate={onNavigate}
                onPreviewGpu={openCostReceipt}
              />

              {!canUseCompute && (
                <div className="lab-alert lab-alert-notice text-xs space-y-1">
                  <div className="font-semibold">
                    {isZh ? '当前账号为 0-CU 学习模式' : 'Account is in 0-CU Learner Mode'}
                  </div>
                  <p className="text-lab-secondary">
                    {isZh
                      ? '全部 4 个交互实验室与数据集工具均可免费使用；如需分配云端 GPU，请联系管理员授予算力配额。'
                      : 'All 4 interactive labs are unlocked. Request compute quota from an administrator to start cloud GPUs.'}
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
                    {isZh
                      ? '所有启动均须经过费用收据二次确认与原子配额预留'
                      : 'Every launch requires explicit receipt confirmation and atomic quota reservation'}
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
                        borderLeft: selected
                          ? '3px solid var(--accent-primary)'
                          : '3px solid transparent',
                        boxShadow: selected ? 'inset 0 1px 0 var(--border-subtle)' : undefined,
                        transition:
                          'background-color var(--dur-micro) var(--ease-instrument), border-color var(--dur-micro) var(--ease-instrument)',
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
        title={isZh ? '启动 GPU 消费收据与安全确认' : 'GPU Launch Consumption Receipt'}
        subtitle={
          isZh
            ? '确认前消耗 0 CU；请核对运行预算 Q、90s 风险缓冲 G 与缺卡降级模式'
            : '0 CU until confirmed. Review Run Budget Q, 90s Risk Buffer G, and 503 fallback policy.'
        }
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
            ? isZh
              ? '本地模拟沙盒：确认后消耗 0 真实 CU，不产生实际扣费。'
              : 'Local Simulation Sandbox: confirming burns 0 real CUs.'
            : isZh
              ? '云端实卡模式：确认后将分配真实计费 GPU，双信号看门狗自动守护。'
              : 'Live Cloud Compute: confirming allocates a billable GPU protected by dual-signal watchdog.'}
        </div>

        {/* Duration Presets + Controlled Custom Duration */}
        <div className="space-y-2">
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

        {/* Itemized Receipt: Q_i + G_i = Total Reserve & Available -> Reserved -> Remaining */}
        <div className="lab-elevated p-3.5 space-y-2 text-xs">
          <div className="flex justify-between">
            <span className="text-lab-secondary">{isZh ? '目标显卡 / 费率' : 'Accelerator / Rate'}</span>
            <span className="tabular-nums font-semibold text-lab-primary">
              {selectedSpec.id} · {formatCuDisplay(selectedSpec.rate_per_hour)} CU/h
            </span>
          </div>
          <div className="flex justify-between">
            <span className="text-lab-secondary">{isZh ? '运行预算 Q' : 'Run Budget Q'}</span>
            <span className="tabular-nums text-lab-primary">{formatCuDisplay(runBudgetCu, 'ledger')} CU</span>
          </div>
          <div className="flex justify-between">
            <span className="text-lab-secondary">
              {isZh ? `${stopBufferSeconds}s 释放风险缓冲 G` : `${stopBufferSeconds}s Release Risk Buffer G`}
            </span>
            <span className="tabular-nums text-lab-primary">{formatCuDisplay(stopBufferCu, 'ledger')} CU</span>
          </div>
          <hr className="lab-divider" />
          <div className="flex justify-between font-semibold">
            <span className="text-lab-primary">
              {isZh ? '本次原子预留合计 (Q + G)' : 'Total Atomic Reservation (Q + G)'}
              {quoteLoading && <span className="ml-1.5 text-lab-muted font-normal">…</span>}
            </span>
            <span className="tabular-nums text-lab-primary">
              {formatCuDisplay(totalReserveCu, 'ledger')} CU
            </span>
          </div>
          {fallbackMode === 'explicit_higher_cap' &&
            typeof serverQuote?.max_case_total_reservation_cu === 'number' && (
              <div className="flex justify-between text-lab-secondary tabular-nums">
                <span>{isZh ? 'Mode B 最高可能预留' : 'Mode B Max-Case Reserve'}</span>
                <span className="lab-mono font-medium">
                  {formatCuDisplay(serverQuote.max_case_total_reservation_cu, 'ledger')} CU
                </span>
              </div>
            )}
          {availableHeadroomCu !== null && availableHeadroomCu !== undefined && (
            <div className="flex justify-between text-lab-secondary tabular-nums pt-0.5">
              <span>{isZh ? '可用 → 预留 → 剩余' : 'Available → Reserved → Remaining'}</span>
              <span className="lab-mono">
                {formatCuDisplay(availableHeadroomCu)} → {formatCuDisplay(totalReserveCu, 'ledger')} →{' '}
                <strong className={remainingAfterReserveCu !== null && remainingAfterReserveCu < 0 ? 'text-sig-danger' : 'text-lab-primary'}>
                  {remainingAfterReserveCu !== null ? formatCuDisplay(remainingAfterReserveCu) : '—'} CU
                </strong>
              </span>
            </div>
          )}
          <p className="text-lab-muted pt-1">
            {isZh
              ? '注：到预算上限或触发空转保护将自动停机；90s 缓冲用于覆盖异步释放风险，并非上游必在 90 秒内释放的保证。'
              : 'Note: Auto-stops at budget cap or idle timeout; 90s buffer covers async release risk, not a release-time guarantee.'}
          </p>
        </div>

        {/* 3-State Fallback Policy: Server Default (Mode A) / Explicit No-Fallback ([]) / Mode B Higher Cap */}
        <div className="space-y-2 text-xs">
          <div className="font-medium text-lab-secondary">
            {isZh ? 'HTTP 503 缺卡降级策略' : 'HTTP 503 Capacity Fallback Policy'}
          </div>
          <label className="flex items-start gap-2 cursor-pointer">
            <input
              type="radio"
              name="fallback-mode"
              checked={fallbackMode === 'strict_non_increasing'}
              onChange={() => setFallbackMode('strict_non_increasing')}
              className="mt-0.5"
            />
            <span className="text-lab-primary">
              {isZh
                ? 'Mode A（默认）：仅向同价或更低费率显卡降级，严禁自动升价'
                : 'Mode A (Default): Equal or lower CU/h rate only; never auto-upgrades cost'}
            </span>
          </label>
          <label className="flex items-start gap-2 cursor-pointer">
            <input
              type="radio"
              name="fallback-mode"
              checked={fallbackMode === 'no_fallback'}
              onChange={() => setFallbackMode('no_fallback')}
              className="mt-0.5"
            />
            <span className="text-lab-secondary">
              {isZh
                ? '不降级（严格仅所选卡）：缺卡直接返回 503，不换其他显卡'
                : 'No Fallback (Strict): Fail on 503 without substituting another GPU'}
            </span>
          </label>
          <label className="flex items-start gap-2 cursor-pointer">
            <input
              type="radio"
              name="fallback-mode"
              checked={fallbackMode === 'explicit_higher_cap'}
              onChange={() => setFallbackMode('explicit_higher_cap')}
              className="mt-0.5"
            />
            <span className="text-lab-secondary">
              {isZh
                ? 'Mode B（显式上限）：允许在指定费率上限内换卡，每跳重算 Q/G'
                : 'Mode B (Explicit Cap): Allow fallback up to max CU/h cap with re-reservation'}
            </span>
          </label>
          {fallbackMode === 'explicit_higher_cap' && (
            <div className="pl-6 flex items-center gap-2">
              <label htmlFor="max-rate-cap" className="text-lab-secondary">
                {isZh ? '最高允许费率 (CU/h):' : 'Max rate cap (CU/h):'}
              </label>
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
          <input
            type="checkbox"
            checked={allowScheduler}
            onChange={(e) => setAllowScheduler(e.target.checked)}
            className="lab-checkbox"
          />
          <span>
            {isZh
              ? '允许批处理队列调度器在此实例上自动消费排队任务'
              : 'Allow Batch Queue Scheduler to run queued jobs on this runtime'}
          </span>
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
