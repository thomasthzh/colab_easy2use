import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Check,
  CheckCircle2,
  Clock,
  Cpu,
  Flame,
  Gauge,
  HardDrive,
  OctagonAlert,
  Play,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Square,
  Terminal,
  Wifi,
  Zap,
} from 'lucide-react';
import { Modal } from '../components/Modal';
import type { TranslationDict } from '../i18n';
import {
  buildTimeWindowSparkline,
  CANONICAL_GPUS,
  computeLocalJuicer,
  formatCu,
  getGpuSpec,
  isFreshSensorTimestamp,
  normalizeTsMs,
  resolveConfiguredFallbackChain,
  resolveEffectiveFallbackChain,
} from '../math';
import type {
  AcceleratorId,
  AppSettings,
  JuicerMode,
  Lang,
  OverviewState,
  TelemetrySample,
} from '../types';

interface CockpitViewProps {
  state: OverviewState;
  settings: AppSettings | null;
  effectiveFallbackChain?: AcceleratorId[];
  canAllocateGpu: boolean;
  connectionHealthy: boolean;
  lang: Lang;
  t: TranslationDict;
  selectedGpu: AcceleratorId;
  onSelectGpu: (gpu: AcceleratorId) => void;
  onOpenStartModal: (gpu: AcceleratorId) => void;
  onOpenStopModal: (sessionId: string) => void;
  onOpenEmergencyStop: () => void;
  onChangeJuicerMode: (mode: JuicerMode) => void;
  onPatchSettingsQuick: (patch: Partial<AppSettings>) => void;
  onReconnectTunnel: () => Promise<void>;
  onRunExecPreset: (preset: 'nvidia-smi' | 'disk-usage') => Promise<string>;
  onRefreshState: () => void;
}

interface SparkPanelProps {
  title: string;
  unit: string;
  samples: TelemetrySample[];
  extractor: (s: TelemetrySample) => number | null;
  strokeVar: string;
  fillId: string;
  maxBound?: number;
  awaitingLabel: string;
  nowMs: number;
}

const SparklinePanel: React.FC<SparkPanelProps> = ({
  title,
  unit,
  samples,
  extractor,
  strokeVar,
  fillId,
  maxBound,
  awaitingLabel,
  nowMs,
}) => {
  const width = 280;
  const height = 76;
  const geom = useMemo(
    () => buildTimeWindowSparkline(samples, extractor, width, height, 0, maxBound, nowMs),
    [samples, extractor, maxBound, nowMs]
  );

  return (
    <div className="lab-elevated rounded-xl p-3.5 flex flex-col justify-between min-w-0">
      <div className="flex items-center justify-between gap-2 mb-2">
        <span className="text-xs font-medium text-lab-secondary truncate">{title}</span>
        <span className="font-mono tabular-nums text-sm font-bold text-lab-primary shrink-0">
          {geom.latestValue !== null ? `${geom.latestValue.toFixed(1)} ${unit}` : `— ${unit}`}
        </span>
      </div>

      <div className="relative w-full h-[76px]">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-full overflow-visible"
          role="img"
          aria-label={title}
        >
          <defs>
            <linearGradient id={fillId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={strokeVar} stopOpacity="0.24" />
              <stop offset="100%" stopColor={strokeVar} stopOpacity="0.0" />
            </linearGradient>
          </defs>

          <line x1="4" y1="18" x2={width - 4} y2="18" stroke="currentColor" strokeOpacity="0.1" />
          <line x1="4" y1="38" x2={width - 4} y2="38" stroke="currentColor" strokeOpacity="0.1" />
          <line x1="4" y1="58" x2={width - 4} y2="58" stroke="currentColor" strokeOpacity="0.12" />

          {geom.gapSegments.map((gap, i) => (
            <line
              key={`gap-${i}`}
              x1={gap.x1}
              y1={height - 6}
              x2={gap.x2}
              y2={height - 6}
              stroke="currentColor"
              strokeOpacity="0.28"
              strokeDasharray="3 3"
              strokeWidth="1.5"
            />
          ))}

          {geom.areaPaths.map((d, i) => (
            <path key={`area-${i}`} d={d} fill={`url(#${fillId})`} />
          ))}

          {geom.linePaths.map((d, i) => (
            <path
              key={`line-${i}`}
              d={d}
              fill="none"
              stroke={strokeVar}
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          ))}

          {geom.dots.map((pt, i) => (
            <circle key={`dot-${i}`} cx={pt.x} cy={pt.y} r="3" fill={strokeVar} />
          ))}
        </svg>

        {!geom.hasAnyData && (
          <div className="absolute inset-0 flex items-center justify-center text-[11px] font-mono text-lab-muted pointer-events-none">
            {awaitingLabel}
          </div>
        )}
      </div>
    </div>
  );
};

const extractGpuUtil = (s: TelemetrySample) => s.gpu_util;
const extractVramGb = (s: TelemetrySample) => s.vram_used_gb;
const extractTempC = (s: TelemetrySample) => s.temp_c;
const extractPowerW = (s: TelemetrySample) => s.power_w;

const MAX_SENSOR_AGE_MS = 15_000;

export const CockpitView: React.FC<CockpitViewProps> = ({
  state,
  settings,
  effectiveFallbackChain,
  canAllocateGpu,
  connectionHealthy,
  lang,
  t,
  selectedGpu,
  onSelectGpu,
  onOpenStartModal,
  onOpenStopModal,
  onOpenEmergencyStop,
  onChangeJuicerMode,
  onPatchSettingsQuick,
  onReconnectTunnel,
  onRunExecPreset,
  onRefreshState,
}) => {
  const [execModalOpen, setExecModalOpen] = useState(false);
  const [execModalTitle, setExecModalTitle] = useState('');
  const [execOutput, setExecOutput] = useState('');
  const [execLoading, setExecLoading] = useState(false);
  const [tunnelBusy, setTunnelBusy] = useState(false);

  const { usage, active_session: activeSession, watchdog } = state;
  const gpus = state.accelerators.length > 0 ? state.accelerators : CANONICAL_GPUS;

  const juicerMode: JuicerMode = state.juicer?.mode ?? settings?.juicer_mode ?? 'balanced';
  const juicerData = useMemo(() => {
    if (state.juicer && state.juicer.mode === juicerMode) {
      return state.juicer;
    }
    return computeLocalJuicer(usage.balance ?? 0, juicerMode);
  }, [state.juicer, usage.balance, juicerMode]);

  const activeStatusUpper = activeSession?.status.toUpperCase() ?? 'STOPPED';
  const hasBillableOrPendingSession = Boolean(
    activeSession &&
      ['STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING'].includes(activeStatusUpper)
  );
  const isRunningSession = Boolean(activeSession && activeStatusUpper === 'RUNNING');

  // P1-3: Ticking clock ensures sparklines and KPIs age out stale samples independently of sample-array reference identity!
  const [clockTickMs, setClockTickMs] = useState<number>(() => Date.now());
  useEffect(() => {
    if (!isRunningSession) return;
    setClockTickMs(Date.now());
    const timer = window.setInterval(() => {
      setClockTickMs(Date.now());
    }, 1000);
    return () => window.clearInterval(timer);
  }, [isRunningSession, state.telemetry_history]);

  const nowMs = Math.max(clockTickMs, Date.now());

  const telemetrySamples: TelemetrySample[] = useMemo(() => {
    if (!isRunningSession) return [];
    return [...(state.telemetry_history ?? [])]
      .filter((s) => {
        const tsMs = normalizeTsMs(s.ts);
        return tsMs > 0 && tsMs <= nowMs + 2_000;
      })
      .sort((a, b) => normalizeTsMs(a.ts) - normalizeTsMs(b.ts));
  }, [isRunningSession, state.telemetry_history, nowMs]);

  // Require fresh, valid, non-future telemetry samples (<= 15s age); reject missing/invalid/future timestamps!
  const tailSample =
    telemetrySamples.length > 0 ? telemetrySamples[telemetrySamples.length - 1]! : null;
  const tailIsFresh = Boolean(
    tailSample && isFreshSensorTimestamp(tailSample.ts, nowMs, MAX_SENSOR_AGE_MS)
  );
  const sessionProbeIsFresh = Boolean(
    isRunningSession &&
      isFreshSensorTimestamp(activeSession?.last_probe_at, nowMs, MAX_SENSOR_AGE_MS)
  );

  const liveGpuUtil = tailIsFresh
    ? tailSample!.gpu_util
    : sessionProbeIsFresh
      ? (activeSession?.gpu_util ?? null)
      : null;

  const liveTempC = tailIsFresh
    ? tailSample!.temp_c
    : sessionProbeIsFresh
      ? (activeSession?.temp_c ?? null)
      : null;

  const livePowerW = tailIsFresh
    ? tailSample!.power_w
    : sessionProbeIsFresh
      ? (activeSession?.power_w ?? null)
      : null;

  const liveVramUsedGb = tailIsFresh
    ? tailSample!.vram_used_gb
    : sessionProbeIsFresh &&
        activeSession?.vram_used_mb !== null &&
        activeSession?.vram_used_mb !== undefined
      ? activeSession.vram_used_mb / 1024
      : null;

  const liveVramTotalGb = isRunningSession
    ? (tailSample?.vram_total_gb ??
      (activeSession?.vram_total_mb !== null && activeSession?.vram_total_mb !== undefined
        ? activeSession.vram_total_mb / 1024
        : activeSession
          ? getGpuSpec(activeSession.accelerator).vram_gb
          : null))
    : null;

  const dailyPct =
    usage.daily_cap !== null && usage.daily_cap > 0
      ? Math.min(100, (usage.daily_used / usage.daily_cap) * 100)
      : 0;

  const balanceNum = usage.balance ?? 0;
  const estHours =
    usage.balance === null
      ? null
      : usage.rate_per_hour > 0
        ? balanceNum / usage.rate_per_hour
        : balanceNum / getGpuSpec('L4').rate_per_hour;

  const autoFallback = settings?.auto_fallback ?? true;
  const fallbackChain = useMemo<AcceleratorId[]>(
    () => resolveConfiguredFallbackChain(settings),
    [settings]
  );
  const effectiveDispatchChain = useMemo<AcceleratorId[]>(
    () => effectiveFallbackChain ?? resolveEffectiveFallbackChain(selectedGpu, settings),
    [effectiveFallbackChain, selectedGpu, settings]
  );

  const watchdogEnabled = settings?.watchdog_enabled ?? watchdog.enabled;
  const idleMinutes = settings?.idle_minutes ?? watchdog.idle_minutes;
  const gpuBusyPct = settings?.gpu_busy_pct ?? watchdog.gpu_busy_pct;

  const idleOptions = useMemo(
    () => Array.from(new Set([5, 15, 30, 45, 60, 90, 120, idleMinutes])).sort((a, b) => a - b),
    [idleMinutes]
  );
  const busyPctOptions = useMemo(
    () => Array.from(new Set([3, 5, 10, 15, 20, 30, gpuBusyPct])).sort((a, b) => a - b),
    [gpuBusyPct]
  );

  const toggleChainGpu = (gpuId: AcceleratorId) => {
    const exists = fallbackChain.includes(gpuId);
    const next: AcceleratorId[] = exists
      ? fallbackChain.filter((id) => id !== gpuId)
      : [...fallbackChain, gpuId];
    onPatchSettingsQuick({ fallback_chain: next });
  };

  const moveChainItem = (index: number, delta: -1 | 1) => {
    const target = index + delta;
    if (target < 0 || target >= fallbackChain.length) return;
    const copy = [...fallbackChain];
    const [item] = copy.splice(index, 1);
    if (!item) return;
    copy.splice(target, 0, item);
    onPatchSettingsQuick({ fallback_chain: copy });
  };

  const handleDiagnostic = async (preset: 'nvidia-smi' | 'disk-usage', label: string) => {
    setExecModalTitle(label);
    setExecOutput('...');
    setExecModalOpen(true);
    setExecLoading(true);
    try {
      const output = await onRunExecPreset(preset);
      setExecOutput(output || '—');
    } finally {
      setExecLoading(false);
    }
  };

  const sessionStatusLabel = (status: string) => {
    switch (status.toUpperCase()) {
      case 'STARTING':
        return t.statusStarting;
      case 'RUNNING':
        return t.statusRunning;
      case 'STOPPING':
        return t.statusStopping;
      case 'CLEANUP_PENDING':
        return t.statusCleanupPending;
      case 'ERROR':
        return t.statusError;
      default:
        return t.statusStopped;
    }
  };

  return (
    <div className="space-y-6" data-testid="cockpit-view">
      {/* Page Title & Mode / Connection / Stale Badges */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-xl sm:text-2xl font-bold text-lab-primary">{t.cockpitTitle}</h1>
            {!connectionHealthy ? (
              <span className="badge-amber text-xs font-semibold px-2.5 py-0.5 rounded-full inline-flex items-center gap-1">
                <Clock className="w-3.5 h-3.5" />
                <span>{state.usage.error ? t.offlineStaleBadge : t.verifyingModeBadge}</span>
              </span>
            ) : (
              state.mock_mode === true && (
                <span className="badge-emerald text-xs font-semibold px-2.5 py-0.5 rounded-full inline-flex items-center gap-1">
                  <ShieldCheck className="w-3.5 h-3.5" />
                  <span>{t.mockSimulatorBadge}</span>
                </span>
              )
            )}
            {usage.stale && (
              <span
                data-testid="stale-badge"
                className="badge-amber text-xs font-semibold px-2.5 py-0.5 rounded-full inline-flex items-center gap-1"
              >
                <Clock className="w-3.5 h-3.5" />
                <span>{t.staleBadge}</span>
              </span>
            )}
          </div>
          <p className="text-xs sm:text-sm text-lab-secondary mt-1">{t.cockpitDesc}</p>
        </div>

        <button
          type="button"
          onClick={onRefreshState}
          data-testid="cockpit-refresh-btn"
          className="btn-surface min-h-11 min-w-11 px-3.5 rounded-lg text-xs font-semibold inline-flex items-center justify-center gap-2 self-start sm:self-auto shrink-0"
        >
          <RefreshCw className="w-4 h-4 text-accent-cyan" />
          <span>{t.refreshBtn}</span>
        </button>
      </div>

      {/* Active Runtime Banner */}
      {activeSession && activeStatusUpper !== 'STOPPED' && (
        <div
          data-testid="active-runtime-banner"
          className={`lab-surface rounded-xl p-4 border-l-4 ${
            activeStatusUpper === 'CLEANUP_PENDING' || activeStatusUpper === 'ERROR'
              ? 'border-l-[#BE123C]'
              : 'border-l-[#0284C7]'
          }`}
        >
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
            <div className="space-y-1 min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs uppercase tracking-wider font-semibold text-lab-secondary">
                  {t.activeRuntimeTitle}
                </span>
                <span
                  className={`text-xs font-semibold px-2.5 py-0.5 rounded-full ${
                    activeStatusUpper === 'CLEANUP_PENDING' || activeStatusUpper === 'ERROR'
                      ? 'badge-rose'
                      : activeStatusUpper === 'RUNNING'
                        ? 'badge-cyan'
                        : 'badge-amber'
                  }`}
                >
                  {sessionStatusLabel(activeSession.status)}
                </span>
                <span className="font-mono text-xs px-2 py-0.5 rounded lab-elevated text-lab-primary break-anywhere">
                  {activeSession.accelerator} · {activeSession.name}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-4 text-xs text-lab-secondary font-mono tabular-nums">
                <span>
                  {t.burnRateLabel}:{' '}
                  <strong className="text-lab-primary">
                    {formatCu(activeSession.rate_per_hour)} CU{t.perHour}
                  </strong>
                </span>
                <span>
                  {t.sessionCuUsedLabel}:{' '}
                  <strong className="text-lab-primary">{formatCu(activeSession.cu_used)} CU</strong>
                </span>
                <span>
                  {t.sessionCapLabel}:{' '}
                  <strong className="text-lab-primary">
                    {activeSession.cu_cap !== null
                      ? `${formatCu(activeSession.cu_cap)} CU`
                      : t.unlimitedLabel}
                  </strong>
                </span>
              </div>

              {activeStatusUpper === 'CLEANUP_PENDING' && (
                <p className="text-xs text-accent-rose flex items-center gap-1.5 mt-1">
                  <AlertTriangle className="w-4 h-4 shrink-0" />
                  <span>{t.cleanupWarningText}</span>
                </p>
              )}
            </div>

            <button
              type="button"
              onClick={() => onOpenStopModal(activeSession.id)}
              data-testid="stop-active-session-btn"
              className="btn-danger-rose min-h-11 px-4 rounded-lg text-xs inline-flex items-center justify-center gap-2 shrink-0"
            >
              <Square className="w-3.5 h-3.5 fill-current" />
              <span>{t.stopSessionBtn}</span>
            </button>
          </div>
        </div>
      )}

      {/* 4 Instant KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        {/* KPI 1: Remaining CU */}
        <div className="lab-surface rounded-xl p-4 space-y-2.5 min-w-0" data-testid="kpi-remaining-cu">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-lab-secondary">{t.kpiRemainingCu}</span>
            <Zap className="w-4 h-4 text-accent-cyan shrink-0" />
          </div>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-lab-primary">
              {formatCu(usage.balance)}
            </span>
            <span className="text-xs font-mono text-lab-secondary">CU</span>
          </div>
          <div className="space-y-1">
            <div className="flex items-center justify-between text-[11px] text-lab-secondary font-mono tabular-nums">
              <span>{t.kpiDailyCapProgress}</span>
              <span>
                {formatCu(usage.daily_used)} /{' '}
                {usage.daily_cap !== null ? `${formatCu(usage.daily_cap)} CU` : t.unlimitedLabel}
              </span>
            </div>
            <div className="h-1.5 w-full rounded-full lab-elevated overflow-hidden">
              <div
                className="h-full transition-all"
                style={{ width: `${dailyPct}%`, backgroundColor: 'var(--chart-cyan)' }}
              />
            </div>
          </div>
        </div>

        {/* KPI 2: GPU Util % (strictly fresh readings; — when stopped or unavailable!) */}
        <div className="lab-surface rounded-xl p-4 space-y-2.5 min-w-0" data-testid="kpi-gpu-util">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-lab-secondary">{t.kpiGpuUtil}</span>
            <Gauge className="w-4 h-4 text-accent-emerald shrink-0" />
          </div>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-lab-primary">
              {liveGpuUtil !== null ? `${liveGpuUtil.toFixed(0)}%` : '—'}
            </span>
            <span
              className={`text-[11px] px-2 py-0.5 rounded-full font-medium ${
                hasBillableOrPendingSession ? 'badge-cyan' : 'badge-emerald'
              }`}
            >
              {hasBillableOrPendingSession
                ? `${activeSession?.accelerator ?? selectedGpu}`
                : t.idleZeroBurn}
            </span>
          </div>
          <div className="text-xs text-lab-secondary font-mono tabular-nums truncate">
            {isRunningSession
              ? liveTempC !== null || livePowerW !== null
                ? `${liveTempC !== null ? `${liveTempC.toFixed(0)}°C` : '— °C'} · ${
                    livePowerW !== null ? `${livePowerW.toFixed(0)}W` : '— W'
                  }`
                : t.kpiSensorUnavailable
              : hasBillableOrPendingSession
                ? sessionStatusLabel(activeSession?.status ?? '')
                : t.kpiNoActiveGpu}
          </div>
        </div>

        {/* KPI 3: VRAM Used (strictly fresh readings; — when stopped or unavailable!) */}
        <div className="lab-surface rounded-xl p-4 space-y-2.5 min-w-0" data-testid="kpi-vram-used">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-lab-secondary">{t.kpiVramUsed}</span>
            <HardDrive className="w-4 h-4 text-accent-cyan shrink-0" />
          </div>
          <div className="flex items-baseline gap-1.5">
            <span className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-lab-primary">
              {liveVramUsedGb !== null ? liveVramUsedGb.toFixed(2) : '—'}
            </span>
            <span className="text-xs font-mono text-lab-secondary tabular-nums">
              / {liveVramTotalGb !== null ? `${liveVramTotalGb.toFixed(0)} GB` : '— GB'}
            </span>
          </div>
          <div className="space-y-1">
            <div className="h-1.5 w-full rounded-full lab-elevated overflow-hidden">
              <div
                className="h-full transition-all"
                style={{
                  width: `${
                    liveVramUsedGb !== null && liveVramTotalGb
                      ? Math.min(100, (liveVramUsedGb / liveVramTotalGb) * 100)
                      : 0
                  }%`,
                  backgroundColor: 'var(--chart-emerald)',
                }}
              />
            </div>
            <div className="text-[11px] text-lab-secondary truncate">
              {isRunningSession
                ? liveVramUsedGb !== null && liveVramTotalGb
                  ? `${activeSession?.accelerator ?? ''} CUDA`
                  : t.kpiSensorUnavailable
                : t.kpiVramStandby}
            </div>
          </div>
        </div>

        {/* KPI 4: Est. Remaining Hours / Saved CU */}
        <div className="lab-surface rounded-xl p-4 space-y-2 min-w-0" data-testid="kpi-est-hours">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-lab-secondary">{t.kpiEstHoursAndSaved}</span>
            <Flame
              className={`w-4 h-4 shrink-0 ${
                usage.rate_per_hour > 0 ? 'text-accent-amber' : 'text-accent-emerald'
              }`}
            />
          </div>
          <div className="flex items-baseline gap-1.5">
            <span className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-lab-primary">
              {estHours !== null ? `~${Math.round(estHours).toLocaleString()}` : '—'}
            </span>
            <span className="text-xs font-mono text-lab-secondary">{t.hoursUnit}</span>
          </div>
          <div className="space-y-1.5 text-xs">
            <div className="text-lab-secondary">
              {usage.rate_per_hour > 0 ? t.kpiBurningHoursHint : t.kpiIdleHoursHint}
            </div>
            <div>
              <span className="badge-emerald inline-block px-2 py-0.5 rounded-full font-mono tabular-nums text-[11px]">
                {t.kpiSavedPrefix} {formatCu(usage.estimated_cu_saved)} CU
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* CU Juicer Outcome Translator */}
      <section className="lab-surface rounded-xl p-4 sm:p-5 space-y-4" data-testid="cu-juicer-card">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <Sparkles className="w-4 h-4 text-accent-cyan shrink-0" />
              <h2 className="text-base font-bold text-lab-primary">{t.juicerTitle}</h2>
              <span className="badge-cyan text-xs font-mono font-semibold px-2.5 py-0.5 rounded-full">
                {t.juicerRecGpuBadge}: {juicerData.recommended_gpu}
              </span>
            </div>
            <p className="text-xs text-lab-secondary mt-0.5">{t.juicerSubtitle}</p>
          </div>

          <div
            className="grid grid-cols-3 gap-1.5 p-1 rounded-xl lab-elevated shrink-0"
            role="group"
            aria-label={t.juicerTitle}
          >
            {(
              [
                { id: 'economy', label: t.juicerModeEconomy, testId: 'juicer-economy' },
                { id: 'balanced', label: t.juicerModeBalanced, testId: 'juicer-balanced' },
                { id: 'fastest', label: t.juicerModeFastest, testId: 'juicer-fastest' },
              ] as const
            ).map((m) => (
              <button
                key={m.id}
                type="button"
                data-testid={m.testId}
                onClick={() => onChangeJuicerMode(m.id)}
                className={`min-h-11 px-3 rounded-lg text-xs font-semibold transition-colors ${
                  juicerMode === m.id
                    ? 'btn-primary-cyan'
                    : 'text-lab-secondary hover:text-lab-primary'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          <div className="lab-elevated rounded-xl p-3.5 flex items-center justify-between gap-3">
            <div>
              <div className="text-xs text-lab-secondary">{t.juicerHeadlinePrefix}</div>
              <div className="text-xl font-bold font-mono tabular-nums text-accent-cyan mt-0.5">
                {usage.balance !== null ? `~${juicerData.lora_runs.toLocaleString()}` : '—'}
              </div>
              <div className="text-xs font-medium text-lab-primary">{t.juicerLoraUnit}</div>
            </div>
            <Cpu className="w-7 h-7 text-accent-cyan opacity-60 shrink-0" />
          </div>

          <div className="lab-elevated rounded-xl p-3.5 flex items-center justify-between gap-3">
            <div>
              <div className="text-xs text-lab-secondary">{t.juicerHeadlinePrefix}</div>
              <div className="text-xl font-bold font-mono tabular-nums text-accent-emerald mt-0.5">
                {usage.balance !== null ? `~${juicerData.video_clips.toLocaleString()}` : '—'}
              </div>
              <div className="text-xs font-medium text-lab-primary">{t.juicerVideoUnit}</div>
            </div>
            <Activity className="w-7 h-7 text-accent-emerald opacity-60 shrink-0" />
          </div>

          <div className="lab-elevated rounded-xl p-3.5 flex items-center justify-between gap-3">
            <div>
              <div className="text-xs text-lab-secondary">{t.juicerHeadlinePrefix}</div>
              <div className="text-xl font-bold font-mono tabular-nums text-accent-amber mt-0.5">
                {usage.balance !== null ? `~${juicerData.image_gens.toLocaleString()}` : '—'}
              </div>
              <div className="text-xs font-medium text-lab-primary">{t.juicerImageUnit}</div>
            </div>
            <Sparkles className="w-7 h-7 text-accent-amber opacity-60 shrink-0" />
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 pt-1 text-xs">
          <span className="text-lab-secondary font-medium">{t.juicerHoursBreakdown}:</span>
          {CANONICAL_GPUS.map((g) => {
            const hrs =
              usage.balance === null
                ? null
                : (juicerData.hours_by_gpu[g.id] ?? balanceNum / g.rate_per_hour);
            return (
              <span
                key={g.id}
                className="font-mono tabular-nums px-2.5 py-1 rounded-lg lab-elevated text-lab-primary"
              >
                {g.id}: <strong>{hrs !== null ? hrs.toFixed(1) : '—'}</strong> {t.hoursUnit}
              </span>
            );
          })}
        </div>
      </section>

      {/* 5 GPU Tier Cards with separate keyboard-accessible Select & Start controls */}
      <section className="space-y-3" data-testid="gpu-fleet-section">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-lab-primary">{t.gpuFleetTitle}</h2>
            <p className="text-xs text-lab-secondary">{t.gpuFleetSubtitle}</p>
          </div>
          <button
            type="button"
            disabled={!canAllocateGpu}
            data-testid="start-gpu-btn"
            onClick={() => onOpenStartModal(selectedGpu)}
            className="btn-primary-cyan min-h-11 px-4 rounded-xl text-xs sm:text-sm inline-flex items-center justify-center gap-2 self-start sm:self-auto"
          >
            <Play className="w-4 h-4 fill-current" />
            <span>
              {canAllocateGpu
                ? `${t.gpuStartBtn} (${selectedGpu} · ${formatCu(
                    getGpuSpec(selectedGpu).rate_per_hour
                  )} CU${t.perHour})`
                : t.gpuBootstrapWaitBtn}
            </span>
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          {gpus.map((gpu) => {
            const isSelected = selectedGpu === gpu.id;
            const isActive =
              activeSession !== null &&
              activeStatusUpper !== 'STOPPED' &&
              activeSession.accelerator.toUpperCase() === gpu.id;
            const isRec = juicerData.recommended_gpu.toUpperCase() === gpu.id;

            return (
              <div
                key={gpu.id}
                data-testid={`gpu-card-${gpu.id}`}
                onClick={() => onSelectGpu(gpu.id)}
                className={`lab-surface rounded-xl p-4 flex flex-col justify-between gap-3 cursor-pointer transition-all ${
                  isSelected
                    ? 'ring-2 ring-[var(--focus-ring)] border-[var(--focus-ring)]'
                    : 'hover:border-[var(--focus-ring)]'
                }`}
              >
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-1.5 flex-wrap">
                    <span className="font-mono text-base font-bold text-lab-primary">{gpu.id}</span>
                    {isActive ? (
                      <span className="badge-emerald text-[11px] font-semibold px-2 py-0.5 rounded-full">
                        {t.gpuActiveNowBadge}
                      </span>
                    ) : isRec ? (
                      <span className="badge-cyan text-[11px] font-semibold px-2 py-0.5 rounded-full">
                        {lang === 'zh' ? gpu.tier_zh : gpu.tier}
                      </span>
                    ) : (
                      <span className="text-[11px] px-2 py-0.5 rounded-full lab-elevated text-lab-secondary">
                        {lang === 'zh' ? gpu.tier_zh : gpu.tier}
                      </span>
                    )}
                  </div>

                  <div className="text-xs font-medium text-lab-secondary break-anywhere">
                    {gpu.name}
                  </div>

                  <div className="pt-1 space-y-1 text-xs font-mono tabular-nums">
                    <div className="flex items-center justify-between">
                      <span className="text-lab-secondary">{t.gpuVramLabel}</span>
                      <span className="font-bold text-lab-primary">{gpu.vram_gb} GB</span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-lab-secondary">{t.gpuRateLabel}</span>
                      <span className="font-bold text-accent-cyan">
                        {formatCu(gpu.rate_per_hour)} CU{t.perHour}
                      </span>
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-1.5 pt-1">
                  <button
                    type="button"
                    aria-pressed={isSelected}
                    data-testid={`select-gpu-btn-${gpu.id}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelectGpu(gpu.id);
                    }}
                    className={`min-h-11 w-full rounded-lg text-xs font-semibold inline-flex items-center justify-center gap-1.5 ${
                      isSelected ? 'badge-cyan' : 'btn-surface text-lab-secondary'
                    }`}
                  >
                    {isSelected && <Check className="w-3.5 h-3.5" />}
                    <span>{isSelected ? t.gpuSelectedBtn : t.gpuSelectBtn}</span>
                  </button>

                  <button
                    type="button"
                    disabled={!canAllocateGpu}
                    data-testid={`launch-card-btn-${gpu.id}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelectGpu(gpu.id);
                      onOpenStartModal(gpu.id);
                    }}
                    className={`min-h-11 w-full rounded-lg text-xs font-semibold inline-flex items-center justify-center gap-1.5 ${
                      isSelected ? 'btn-primary-cyan' : 'btn-surface'
                    }`}
                  >
                    <Play className="w-3.5 h-3.5" />
                    <span>{t.gpuStartBtn}</span>
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Auto-Fallback + Dual-Signal Watchdog 2-Column Row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <section className="lab-surface rounded-xl p-4 sm:p-5 space-y-4" data-testid="fallback-card">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <h3 className="text-sm sm:text-base font-bold text-lab-primary">
                {t.fallbackCardTitle}
              </h3>
              <p className="text-xs text-lab-secondary mt-1">{t.fallbackCardDesc}</p>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={autoFallback}
              aria-label={t.fallbackToggleLabel}
              data-testid="auto-fallback-switch"
              onClick={() => onPatchSettingsQuick({ auto_fallback: !autoFallback })}
              className={`min-h-11 min-w-14 px-2 rounded-full inline-flex items-center transition-colors shrink-0 ${
                autoFallback ? 'bg-[#34D399]/25 border border-[#059669]' : 'lab-elevated'
              }`}
            >
              <span
                className={`w-5 h-5 rounded-full transition-transform ${
                  autoFallback ? 'translate-x-5 bg-[#10B981]' : 'translate-x-0 bg-[#94A3B8]'
                }`}
              />
            </button>
          </div>

          <div className="space-y-2">
            <div className="text-xs font-medium text-lab-secondary">{t.fallbackChainLabel}</div>
            <div className="flex flex-wrap items-center gap-2">
              {fallbackChain.length === 0 && (
                <span className="badge-amber text-xs font-mono px-2.5 py-1.5 rounded-lg">
                  {t.fallbackEmptyChainBadge}
                </span>
              )}
              {fallbackChain.map((gpuId, idx) => (
                <div
                  key={gpuId}
                  className="inline-flex items-center rounded-lg lab-elevated p-0.5 gap-0.5"
                >
                  <button
                    type="button"
                    disabled={idx === 0}
                    onClick={() => moveChainItem(idx, -1)}
                    aria-label={`${t.moveLeftLabel} ${gpuId}`}
                    className="min-h-11 min-w-11 inline-flex items-center justify-center rounded-md text-lab-secondary hover:text-lab-primary disabled:opacity-30"
                  >
                    <ArrowLeft className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => toggleChainGpu(gpuId)}
                    className="min-h-11 px-2.5 font-mono text-xs font-bold text-accent-cyan"
                  >
                    #{idx + 1} {gpuId}
                  </button>
                  <button
                    type="button"
                    disabled={idx === fallbackChain.length - 1}
                    onClick={() => moveChainItem(idx, 1)}
                    aria-label={`${t.moveRightLabel} ${gpuId}`}
                    className="min-h-11 min-w-11 inline-flex items-center justify-center rounded-md text-lab-secondary hover:text-lab-primary disabled:opacity-30"
                  >
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}

              {CANONICAL_GPUS.filter((g) => !fallbackChain.includes(g.id)).map((g) => (
                <button
                  key={g.id}
                  type="button"
                  onClick={() => toggleChainGpu(g.id)}
                  className="btn-surface min-h-11 min-w-11 px-3 rounded-lg font-mono text-xs text-lab-muted"
                >
                  + {g.id}
                </button>
              ))}
            </div>

            <div
              data-testid="cockpit-effective-fallback-chain"
              className="lab-elevated rounded-lg px-3 py-2 font-mono text-xs text-accent-cyan break-anywhere"
            >
              {t.startModalFallbackChainPrefix} ({selectedGpu}): {effectiveDispatchChain.join(' → ')}
            </div>
          </div>
        </section>

        {/* Smart Dual-Signal Watchdog Card */}
        <section className="lab-surface rounded-xl p-4 sm:p-5 space-y-4" data-testid="watchdog-card">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <h3 className="text-sm sm:text-base font-bold text-lab-primary">
                {t.watchdogCardTitle}
              </h3>
              <p className="text-xs text-lab-secondary mt-1">{t.watchdogCardDesc}</p>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={watchdogEnabled}
              aria-label={t.watchdogToggleLabel}
              data-testid="watchdog-switch"
              onClick={() => onPatchSettingsQuick({ watchdog_enabled: !watchdogEnabled })}
              className={`min-h-11 min-w-14 px-2 rounded-full inline-flex items-center transition-colors shrink-0 ${
                watchdogEnabled ? 'bg-[#34D399]/25 border border-[#059669]' : 'lab-elevated'
              }`}
            >
              <span
                className={`w-5 h-5 rounded-full transition-transform ${
                  watchdogEnabled ? 'translate-x-5 bg-[#10B981]' : 'translate-x-0 bg-[#94A3B8]'
                }`}
              />
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label
                htmlFor="watchdog-idle-select"
                className="block text-xs font-medium text-lab-secondary mb-1"
              >
                {t.watchdogIdleTimeout}
              </label>
              <select
                id="watchdog-idle-select"
                value={idleMinutes}
                onChange={(e) => onPatchSettingsQuick({ idle_minutes: Number(e.target.value) })}
                className="w-full min-h-11 px-3 rounded-lg lab-elevated text-xs font-mono text-lab-primary"
              >
                {idleOptions.map((m) => (
                  <option key={m} value={m}>
                    {m} {t.minutesUnit}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="watchdog-busy-select"
                className="block text-xs font-medium text-lab-secondary mb-1"
              >
                {t.watchdogBusyThreshold}
              </label>
              <select
                id="watchdog-busy-select"
                value={gpuBusyPct}
                onChange={(e) => onPatchSettingsQuick({ gpu_busy_pct: Number(e.target.value) })}
                className="w-full min-h-11 px-3 rounded-lg lab-elevated text-xs font-mono text-lab-primary"
              >
                {busyPctOptions.map((pct) => (
                  <option key={pct} value={pct}>
                    &lt; {pct}%
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-xs">
            <div className="flex items-center gap-2 min-w-0">
              <span className="text-lab-secondary">{t.watchdogVetoLabel}:</span>
              {!watchdogEnabled ? (
                <span className="badge-amber px-2.5 py-0.5 rounded-full font-medium">
                  {t.watchdogDisabledState}
                </span>
              ) : watchdog.veto_reason ? (
                <span className="badge-cyan px-2.5 py-0.5 rounded-full font-mono break-anywhere">
                  {t.watchdogVetoPrefix}: {watchdog.veto_reason}
                </span>
              ) : (
                <span className="badge-emerald px-2.5 py-0.5 rounded-full inline-flex items-center gap-1 font-medium">
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  <span>{t.watchdogArmed}</span>
                </span>
              )}
            </div>

            <div className="font-mono tabular-nums text-accent-emerald font-semibold">
              {t.watchdogSavedLabel}: {formatCu(usage.estimated_cu_saved)} CU
            </div>
          </div>
        </section>
      </div>

      {/* Live 60-Second Timestamp-Accurate SVG Telemetry Sparklines */}
      <section className="lab-surface rounded-xl p-4 sm:p-5 space-y-4" data-testid="telemetry-section">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h3 className="text-sm sm:text-base font-bold text-lab-primary">{t.telemetryTitle}</h3>
            <p className="text-xs text-lab-secondary">{t.telemetryGapHint}</p>
          </div>
          <span className="font-mono text-xs text-lab-secondary">{t.telemetryWindowBadge}</span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
          <SparklinePanel
            title={t.sparkGpuUtil}
            unit="%"
            samples={telemetrySamples}
            extractor={extractGpuUtil}
            strokeVar="var(--chart-cyan)"
            fillId="spark-gpu-util"
            maxBound={100}
            awaitingLabel={t.sparkAwaiting}
            nowMs={nowMs}
          />
          <SparklinePanel
            title={t.sparkVram}
            unit="GB"
            samples={telemetrySamples}
            extractor={extractVramGb}
            strokeVar="var(--chart-emerald)"
            fillId="spark-vram"
            maxBound={liveVramTotalGb ?? 24}
            awaitingLabel={t.sparkAwaiting}
            nowMs={nowMs}
          />
          <SparklinePanel
            title={t.sparkTemp}
            unit="°C"
            samples={telemetrySamples}
            extractor={extractTempC}
            strokeVar="var(--chart-amber)"
            fillId="spark-temp"
            maxBound={95}
            awaitingLabel={t.sparkAwaiting}
            nowMs={nowMs}
          />
          <SparklinePanel
            title={t.sparkPower}
            unit="W"
            samples={telemetrySamples}
            extractor={extractPowerW}
            strokeVar="var(--chart-rose)"
            fillId="spark-power"
            maxBound={350}
            awaitingLabel={t.sparkAwaiting}
            nowMs={nowMs}
          />
        </div>
      </section>

      {/* Quick Actions Strip */}
      <section className="lab-surface rounded-xl p-4 sm:p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="text-sm font-bold text-lab-primary">{t.quickActionsTitle}</div>
        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            disabled={tunnelBusy}
            onClick={async () => {
              setTunnelBusy(true);
              try {
                await onReconnectTunnel();
              } finally {
                setTunnelBusy(false);
              }
            }}
            data-testid="quick-reconnect-tunnel"
            className="btn-surface min-h-11 px-3.5 rounded-lg text-xs font-semibold inline-flex items-center gap-2"
          >
            <Wifi className="w-4 h-4 text-accent-cyan" />
            <span>{t.actionReconnectTunnel}</span>
          </button>

          <button
            type="button"
            onClick={() => handleDiagnostic('nvidia-smi', t.actionNvidiaSmi)}
            data-testid="quick-nvidia-smi"
            className="btn-surface min-h-11 px-3.5 rounded-lg text-xs font-semibold inline-flex items-center gap-2"
          >
            <Terminal className="w-4 h-4 text-accent-emerald" />
            <span>{t.actionNvidiaSmi}</span>
          </button>

          <button
            type="button"
            onClick={() => handleDiagnostic('disk-usage', t.actionDiskUsage)}
            data-testid="quick-disk-usage"
            className="btn-surface min-h-11 px-3.5 rounded-lg text-xs font-semibold inline-flex items-center gap-2"
          >
            <HardDrive className="w-4 h-4 text-accent-amber" />
            <span>{t.actionDiskUsage}</span>
          </button>

          <button
            type="button"
            onClick={onOpenEmergencyStop}
            data-testid="quick-emergency-stop"
            className="btn-danger-rose min-h-11 px-4 rounded-lg text-xs inline-flex items-center gap-2"
          >
            <OctagonAlert className="w-4 h-4" />
            <span>{t.emergencyStopBtn}</span>
          </button>
        </div>
      </section>

      <Modal
        open={execModalOpen}
        onClose={() => setExecModalOpen(false)}
        title={execModalTitle || t.execOutputModalTitle}
        subtitle="POST /api/v1/exec"
        closeLabel={t.closeDialogLabel}
        maxWidthClass="max-w-2xl"
        testId="exec-output-modal"
      >
        <pre className="lab-canvas rounded-xl p-4 font-mono text-xs text-lab-primary overflow-x-auto whitespace-pre-wrap break-anywhere max-h-96">
          {execLoading ? '...' : execOutput}
        </pre>
      </Modal>
    </div>
  );
};
