import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Clock,
  Download,
  Save,
  ShieldCheck,
  Sliders,
} from 'lucide-react';
import { ApiClientError, api } from '../api';
import type { TranslationDict } from '../i18n';
import { CANONICAL_GPUS, formatCu } from '../math';
import type {
  AnalyticsResponse,
  AppSettings,
  JuicerMode,
  Lang,
  OverviewState,
  ReadyHealth,
  ThemeMode,
} from '../types';

interface AnalyticsViewProps {
  state: OverviewState;
  settings: AppSettings | null;
  theme: ThemeMode;
  lang: Lang;
  t: TranslationDict;
  onSaveSettings: (patch: Partial<AppSettings>, baseRevision: number | null) => Promise<AppSettings>;
  onNoChangesNotify: () => void;
  onSetTheme: (theme: ThemeMode) => void;
  onSetLang: (lang: Lang) => void;
}

type DirtyFieldKey =
  | 'daily_cu_cap'
  | 'session_cu_cap'
  | 'idle_minutes'
  | 'gpu_busy_pct'
  | 'juicer_mode';

interface SyncedSettingsBaseline {
  revision: number;
  daily_cu_cap: number | null;
  session_cu_cap: number | null;
  idle_minutes: number;
  gpu_busy_pct: number;
  juicer_mode: JuicerMode;
}

export const AnalyticsView: React.FC<AnalyticsViewProps> = ({
  state,
  settings,
  theme,
  lang,
  t,
  onSaveSettings,
  onNoChangesNotify,
  onSetTheme,
  onSetLang,
}) => {
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);
  const [analyticsLoading, setAnalyticsLoading] = useState<boolean>(true);
  const [analyticsFailed, setAnalyticsFailed] = useState<boolean>(false);
  const [health, setHealth] = useState<ReadyHealth | null>(null);
  const [healthFailed, setHealthFailed] = useState<boolean>(false);

  const [baseRevision, setBaseRevision] = useState<number | null>(settings?.revision ?? null);
  const baseRevisionRef = useRef<number | null>(settings?.revision ?? null);
  const commitBaseRevision = (rev: number) => {
    baseRevisionRef.current = rev;
    setBaseRevision(rev);
  };

  const [dailyUnlimited, setDailyUnlimited] = useState<boolean>(
    settings ? settings.daily_cu_cap === null : state.usage.daily_cap === null
  );
  const [dailyCap, setDailyCap] = useState<string>(
    String(settings?.daily_cu_cap ?? state.usage.daily_cap ?? 100)
  );
  const [sessionUnlimited, setSessionUnlimited] = useState<boolean>(
    settings ? settings.session_cu_cap === null : state.usage.session_cap === null
  );
  const [sessionCap, setSessionCap] = useState<string>(
    String(settings?.session_cu_cap ?? state.usage.session_cap ?? 40)
  );
  const [idleMinutes, setIdleMinutes] = useState<string>(
    String(settings?.idle_minutes ?? state.watchdog.idle_minutes ?? 45)
  );
  const [gpuBusyPct, setGpuBusyPct] = useState<string>(
    String(settings?.gpu_busy_pct ?? state.watchdog.gpu_busy_pct ?? 5)
  );
  const [juicerMode, setJuicerMode] = useState<JuicerMode>(settings?.juicer_mode ?? 'balanced');
  const [validationError, setValidationError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const ALL_GOVERNANCE_KEYS: readonly DirtyFieldKey[] = [
    'daily_cu_cap',
    'session_cu_cap',
    'idle_minutes',
    'gpu_busy_pct',
    'juicer_mode',
  ];

  // Per-field edit generations + per-field origin baselines (value + revision) so:
  // 1) Reverting a field (45 -> 25 -> 45) reconciles cleanly to its origin baseline;
  // 2) Genuine dirty edits preserve unresolved conflicts across subsequent unrelated SSE updates (e.g. theme at rev 3);
  // 3) Post-submit keystrokes & SSE-during-409 drafts are NEVER overwritten!
  const fieldEditGenRef = useRef<Record<DirtyFieldKey, number>>({
    daily_cu_cap: 0,
    session_cu_cap: 0,
    idle_minutes: 0,
    gpu_busy_pct: 0,
    juicer_mode: 0,
  });
  const syncedFieldGenRef = useRef<Record<DirtyFieldKey, number>>({
    daily_cu_cap: 0,
    session_cu_cap: 0,
    idle_minutes: 0,
    gpu_busy_pct: 0,
    juicer_mode: 0,
  });
  const fieldOriginValueRef = useRef<Record<DirtyFieldKey, number | string | null>>({
    daily_cu_cap: settings ? settings.daily_cu_cap : state.usage.daily_cap,
    session_cu_cap: settings ? settings.session_cu_cap : state.usage.session_cap,
    idle_minutes: settings?.idle_minutes ?? state.watchdog.idle_minutes ?? 45,
    gpu_busy_pct: settings?.gpu_busy_pct ?? state.watchdog.gpu_busy_pct ?? 5,
    juicer_mode: settings?.juicer_mode ?? 'balanced',
  });
  const fieldOriginRevRef = useRef<Record<DirtyFieldKey, number>>({
    daily_cu_cap: settings?.revision ?? 0,
    session_cu_cap: settings?.revision ?? 0,
    idle_minutes: settings?.revision ?? 0,
    gpu_busy_pct: settings?.revision ?? 0,
    juicer_mode: settings?.revision ?? 0,
  });
  const hasInitializedOriginsRef = useRef<boolean>(settings !== null);
  const savingInFlightRef = useRef<boolean>(false);

  const syncedBaselineRef = useRef<SyncedSettingsBaseline | null>(
    settings
      ? {
          revision: settings.revision,
          daily_cu_cap: settings.daily_cu_cap,
          session_cu_cap: settings.session_cu_cap,
          idle_minutes: settings.idle_minutes,
          gpu_busy_pct: settings.gpu_busy_pct,
          juicer_mode: settings.juicer_mode,
        }
      : null
  );
  const latestServerSettingsRef = useRef<AppSettings | null>(settings);
  latestServerSettingsRef.current = settings;

  const readCurrentFormFieldValue = (
    key: DirtyFieldKey
  ): { valid: boolean; value: number | string | null } => {
    if (key === 'daily_cu_cap') {
      if (dailyUnlimited) return { valid: true, value: null };
      const trimmed = dailyCap.trim();
      const num = trimmed === '' ? NaN : Number(trimmed);
      return { valid: Number.isFinite(num) && num > 0, value: num };
    }
    if (key === 'session_cu_cap') {
      if (sessionUnlimited) return { valid: true, value: null };
      const trimmed = sessionCap.trim();
      const num = trimmed === '' ? NaN : Number(trimmed);
      return { valid: Number.isFinite(num) && num > 0, value: num };
    }
    if (key === 'idle_minutes') {
      const trimmed = idleMinutes.trim();
      const num = trimmed === '' ? NaN : Number(trimmed);
      return { valid: Number.isInteger(num) && num >= 5 && num <= 720, value: num };
    }
    if (key === 'gpu_busy_pct') {
      const trimmed = gpuBusyPct.trim();
      const num = trimmed === '' ? NaN : Number(trimmed);
      return { valid: Number.isInteger(num) && num >= 1 && num <= 100, value: num };
    }
    return { valid: true, value: juicerMode };
  };
  const readCurrentFormFieldRef = useRef(readCurrentFormFieldValue);
  readCurrentFormFieldRef.current = readCurrentFormFieldValue;

  const syncFormFieldFromSettings = (key: DirtyFieldKey, s: AppSettings) => {
    if (key === 'daily_cu_cap') {
      setDailyUnlimited(s.daily_cu_cap === null);
      if (s.daily_cu_cap !== null) {
        setDailyCap(String(s.daily_cu_cap));
      }
      fieldOriginValueRef.current.daily_cu_cap = s.daily_cu_cap;
    } else if (key === 'session_cu_cap') {
      setSessionUnlimited(s.session_cu_cap === null);
      if (s.session_cu_cap !== null) {
        setSessionCap(String(s.session_cu_cap));
      }
      fieldOriginValueRef.current.session_cu_cap = s.session_cu_cap;
    } else if (key === 'idle_minutes') {
      setIdleMinutes(String(s.idle_minutes));
      fieldOriginValueRef.current.idle_minutes = s.idle_minutes;
    } else if (key === 'gpu_busy_pct') {
      setGpuBusyPct(String(s.gpu_busy_pct));
      fieldOriginValueRef.current.gpu_busy_pct = s.gpu_busy_pct;
    } else if (key === 'juicer_mode') {
      setJuicerMode(s.juicer_mode);
      fieldOriginValueRef.current.juicer_mode = s.juicer_mode;
    }
    fieldOriginRevRef.current[key] = s.revision;
    syncedFieldGenRef.current[key] = fieldEditGenRef.current[key];
  };

  // Reconcile incoming server settings per field while preserving unresolved conflicts across unrelated SSE updates!
  useEffect(() => {
    if (!settings) return;

    let hasUnresolvedDirtyConflict = false;
    for (const k of ALL_GOVERNANCE_KEYS) {
      const noEditsSinceSync = fieldEditGenRef.current[k] === syncedFieldGenRef.current[k];
      const curParsed = readCurrentFormFieldRef.current(k);
      // If not saving in-flight and user reverted the field back to its origin baseline, treat it as clean!
      const revertedToOrigin =
        !savingInFlightRef.current &&
        hasInitializedOriginsRef.current &&
        curParsed.valid &&
        Object.is(curParsed.value, fieldOriginValueRef.current[k]);

      if (noEditsSinceSync || revertedToOrigin) {
        syncFormFieldFromSettings(k, settings);
      } else {
        // Field is genuinely dirty: compare its ORIGINAL baseline value against the latest server value!
        if (!hasInitializedOriginsRef.current) {
          fieldOriginValueRef.current[k] = settings[k];
          fieldOriginRevRef.current[k] = settings.revision;
        } else if (!Object.is(fieldOriginValueRef.current[k], settings[k])) {
          hasUnresolvedDirtyConflict = true;
        } else {
          // Server did NOT change field `k` in this SSE update, so field `k`'s baseline safely advances to `settings.revision`!
          fieldOriginRevRef.current[k] = settings.revision;
        }
      }
    }

    hasInitializedOriginsRef.current = true;
    if (!hasUnresolvedDirtyConflict) {
      commitBaseRevision(settings.revision);
    }

    syncedBaselineRef.current = {
      revision: settings.revision,
      daily_cu_cap: settings.daily_cu_cap,
      session_cu_cap: settings.session_cu_cap,
      idle_minutes: settings.idle_minutes,
      gpu_busy_pct: settings.gpu_busy_pct,
      juicer_mode: settings.juicer_mode,
    };
  }, [settings]);

  useEffect(() => {
    let cancelled = false;
    setAnalyticsLoading(true);
    api
      .getAnalytics()
      .then((res) => {
        if (!cancelled) {
          setAnalytics(res);
          setAnalyticsFailed(false);
          setAnalyticsLoading(false);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setAnalyticsFailed(true);
          setAnalyticsLoading(false);
        }
      });

    api
      .getReadyHealth()
      .then((res) => {
        if (!cancelled) {
          setHealth(res);
          setHealthFailed(false);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setHealth(null);
          setHealthFailed(true);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [state.sessions.length, state.usage.balance]);

  const ledgerSessions = analytics?.sessions ?? [];

  const spendByGpu = useMemo(() => {
    const map = new Map<string, { spent: number; count: number }>();
    for (const g of CANONICAL_GPUS) {
      map.set(g.id, { spent: 0, count: 0 });
    }
    for (const item of analytics?.by_accelerator ?? []) {
      const key = item.accelerator.toUpperCase();
      map.set(key, { spent: item.cu_spent, count: item.sessions_count });
    }
    return CANONICAL_GPUS.map((g) => ({
      id: g.id,
      spent: map.get(g.id)?.spent ?? 0,
      sessionsCount: map.get(g.id)?.count ?? 0,
      rate: g.rate_per_hour,
    }));
  }, [analytics?.by_accelerator]);

  const maxSpend = Math.max(1.0, ...spendByGpu.map((s) => s.spent));
  const snapshots = useMemo(() => {
    const raw = analytics?.snapshots ?? [];
    const balanceOnly = raw.filter(
      (s) => s.source !== 'accrual' && s.source !== 'session_stop'
    );
    const baseList = balanceOnly.length >= 2 ? balanceOnly : raw;
    const hasPositive = baseList.some((s) => s.balance > 0.01);
    const cleaned = hasPositive
      ? baseList.filter(
          (s) => !(s.balance === 0 && (s.source === 'accrual' || s.source === 'session_stop'))
        )
      : baseList;
    return [...cleaned]
      .sort((a, b) => Number(a.sampled_at) - Number(b.sampled_at))
      .slice(-40);
  }, [analytics?.snapshots]);

  const markFieldDirty = (key: DirtyFieldKey) => {
    fieldEditGenRef.current[key] += 1;
    if (validationError) setValidationError(null);
  };

  const handleSettingsSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    // Never submit before authoritative server settings have loaded!
    const authoritativeBase = syncedBaselineRef.current ?? settings;
    if (!authoritativeBase || !settings || saving) {
      return;
    }

    const parsedDaily = dailyUnlimited ? null : Number(dailyCap);
    const parsedSession = sessionUnlimited ? null : Number(sessionCap);
    const rawIdle = idleMinutes.trim();
    const rawBusy = gpuBusyPct.trim();
    const idleNum = rawIdle === '' ? NaN : Number(rawIdle);
    const busyNum = rawBusy === '' ? NaN : Number(rawBusy);

    if (
      !dailyUnlimited &&
      (parsedDaily === null || !Number.isFinite(parsedDaily) || parsedDaily <= 0)
    ) {
      setValidationError(t.settingsValidationDailyErr);
      return;
    }
    if (
      !sessionUnlimited &&
      (parsedSession === null ||
        !Number.isFinite(parsedSession) ||
        parsedSession <= 0 ||
        (parsedDaily !== null && parsedSession > parsedDaily))
    ) {
      setValidationError(t.settingsValidationSessionErr);
      return;
    }
    if (!Number.isInteger(idleNum) || idleNum < 5 || idleNum > 720) {
      setValidationError(t.settingsValidationIdleErr);
      return;
    }
    if (!Number.isInteger(busyNum) || busyNum < 1 || busyNum > 100) {
      setValidationError(t.settingsValidationBusyErr);
      return;
    }

    // Compare each field against its own authored origin baseline (so reverted fields are NEVER submitted,
    // and any genuinely dirty field with an unresolved SSE conflict forces OCC conflict detection via its origin revision!)
    const parsedByKey: Record<DirtyFieldKey, number | string | null> = {
      daily_cu_cap: parsedDaily,
      session_cu_cap: parsedSession,
      idle_minutes: idleNum,
      gpu_busy_pct: busyNum,
      juicer_mode: juicerMode,
    };
    const deltaPatch: Partial<AppSettings> = {};
    const dirtySubmittedKeys: DirtyFieldKey[] = [];

    for (const k of ALL_GOVERNANCE_KEYS) {
      if (!Object.is(parsedByKey[k], fieldOriginValueRef.current[k])) {
        dirtySubmittedKeys.push(k);
        if (k === 'daily_cu_cap') deltaPatch.daily_cu_cap = parsedDaily;
        else if (k === 'session_cu_cap') deltaPatch.session_cu_cap = parsedSession;
        else if (k === 'idle_minutes') deltaPatch.idle_minutes = idleNum;
        else if (k === 'gpu_busy_pct') deltaPatch.gpu_busy_pct = busyNum;
        else if (k === 'juicer_mode') deltaPatch.juicer_mode = juicerMode;
      } else {
        // P1-8: Synchronize BOTH the displayed reverted/clean input AND its origin baseline to authoritative server state!
        syncFormFieldFromSettings(k, settings);
      }
    }

    if (dirtySubmittedKeys.length === 0) {
      syncedBaselineRef.current = {
        revision: settings.revision,
        daily_cu_cap: settings.daily_cu_cap,
        session_cu_cap: settings.session_cu_cap,
        idle_minutes: settings.idle_minutes,
        gpu_busy_pct: settings.gpu_busy_pct,
        juicer_mode: settings.juicer_mode,
      };
      commitBaseRevision(settings.revision);
      onNoChangesNotify();
      return;
    }

    const submittedGensSnapshot: Record<DirtyFieldKey, number> = {
      ...fieldEditGenRef.current,
    };
    const minDirtyOriginRev = Math.min(
      ...dirtySubmittedKeys.map((k) => fieldOriginRevRef.current[k] || settings.revision)
    );
    const submitBaseRevision =
      minDirtyOriginRev > 0
        ? minDirtyOriginRev
        : (baseRevisionRef.current ?? baseRevision ?? settings.revision);

    setValidationError(null);
    setSaving(true);
    savingInFlightRef.current = true;
    try {
      const updated = await onSaveSettings(deltaPatch, submitBaseRevision);
      for (const k of ALL_GOVERNANCE_KEYS) {
        fieldOriginValueRef.current[k] = updated[k];
        fieldOriginRevRef.current[k] = updated.revision;
        if (fieldEditGenRef.current[k] === submittedGensSnapshot[k]) {
          syncFormFieldFromSettings(k, updated);
        }
      }
      syncedBaselineRef.current = {
        revision: updated.revision,
        daily_cu_cap: updated.daily_cu_cap,
        session_cu_cap: updated.session_cu_cap,
        idle_minutes: updated.idle_minutes,
        gpu_busy_pct: updated.gpu_busy_pct,
        juicer_mode: updated.juicer_mode,
      };
      commitBaseRevision(updated.revision);
    } catch (err) {
      if (err instanceof ApiClientError && err.status === 409) {
        // Conflict explicitly surfaced: re-anchor origin baselines to refreshed server snapshot so deliberate retry submits cleanly at the new revision!
        const freshFromErr =
          (err as ApiClientError & { freshSettings?: AppSettings }).freshSettings ??
          latestServerSettingsRef.current;
        if (freshFromErr) {
          for (const k of ALL_GOVERNANCE_KEYS) {
            const wasCleanAtSubmit =
              !dirtySubmittedKeys.includes(k) &&
              fieldEditGenRef.current[k] === submittedGensSnapshot[k];
            if (wasCleanAtSubmit) {
              syncFormFieldFromSettings(k, freshFromErr);
            } else {
              fieldOriginValueRef.current[k] = freshFromErr[k];
              fieldOriginRevRef.current[k] = freshFromErr.revision;
            }
          }
          syncedBaselineRef.current = {
            revision: freshFromErr.revision,
            daily_cu_cap: freshFromErr.daily_cu_cap,
            session_cu_cap: freshFromErr.session_cu_cap,
            idle_minutes: freshFromErr.idle_minutes,
            gpu_busy_pct: freshFromErr.gpu_busy_pct,
            juicer_mode: freshFromErr.juicer_mode,
          };
          commitBaseRevision(freshFromErr.revision);
        }
        setValidationError(t.settingsConflictErr);
      } else {
        setValidationError(err instanceof Error ? err.message : t.settingsSaveFailedErr);
      }
    } finally {
      savingInFlightRef.current = false;
      setSaving(false);
    }
  };

  const resolvedMockMode = settings?.mock_mode ?? state.mock_mode;

  return (
    <div className="space-y-6" data-testid="analytics-view">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl sm:text-2xl font-bold text-lab-primary">{t.analyticsTitle}</h1>
          <p className="text-xs sm:text-sm text-lab-secondary mt-1">{t.analyticsDesc}</p>
        </div>
        {analyticsFailed && analytics !== null && (
          <span className="badge-amber text-xs font-semibold px-3 py-1 rounded-full inline-flex items-center gap-1.5">
            <Clock className="w-3.5 h-3.5" />
            <span>{t.anaStaleNotice}</span>
          </span>
        )}
      </div>

      {analyticsFailed && analytics === null && (
        <div role="alert" className="badge-rose rounded-xl p-4 text-xs flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{t.anaUnavailableText}</span>
        </div>
      )}

      {/* Summary KPIs */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="lab-surface rounded-xl p-4">
          <div className="text-xs text-lab-secondary">{t.anaTotalSpent}</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-accent-cyan mt-1">
            {analytics ? formatCu(analytics.summary.total_cu_spent) : '—'}{' '}
            <span className="text-xs font-normal">CU</span>
          </div>
        </div>
        <div className="lab-surface rounded-xl p-4">
          <div className="text-xs text-lab-secondary">{t.anaTotalSessions}</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-lab-primary mt-1">
            {analytics ? analytics.summary.total_sessions : '—'}
          </div>
        </div>
        <div className="lab-surface rounded-xl p-4">
          <div className="text-xs text-lab-secondary">{t.anaCompletedJobs}</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-lab-primary mt-1">
            {analytics ? analytics.summary.completed_jobs : '—'}
          </div>
        </div>
        <div className="lab-surface rounded-xl p-4">
          <div className="text-xs text-lab-secondary">{t.anaCuSaved}</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-accent-emerald mt-1">
            {analytics ? formatCu(analytics.summary.estimated_cu_saved) : '—'}{' '}
            <span className="text-xs font-normal">CU</span>
          </div>
        </div>
      </div>

      {/* 2 SVG Charts (gated on explicit analytics success — never renders fake zero-spend bars on failure!) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <section className="lab-surface rounded-xl p-5 space-y-3">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <h2 className="text-sm font-bold text-lab-primary flex items-center gap-2">
              <BarChart3 className="w-4 h-4 text-accent-cyan" />
              <span>{t.anaChartByGpu}</span>
            </h2>
            {analytics && analytics.summary.total_cu_spent === 0 && (
              <span className="text-[11px] text-accent-emerald font-mono">{t.anaNoSpendYet}</span>
            )}
          </div>

          {analyticsLoading && !analytics ? (
            <div className="h-40 flex items-center justify-center text-xs text-lab-secondary">
              {t.anaLoadingText}
            </div>
          ) : !analytics ? (
            <div className="h-40 lab-elevated rounded-xl p-4 flex items-center justify-center text-center text-xs text-lab-secondary">
              {t.anaUnavailableText}
            </div>
          ) : (
            <svg
              viewBox="0 0 450 160"
              className="w-full h-40"
              role="img"
              aria-label={t.anaChartByGpu}
            >
              {spendByGpu.map((item, idx) => {
                const y = 12 + idx * 29;
                const barW = item.spent > 0 ? Math.max(6, (item.spent / maxSpend) * 235) : 6;
                return (
                  <g key={item.id}>
                    <text
                      x="6"
                      y={y + 14}
                      fill="currentColor"
                      fontSize="12"
                      fontFamily="monospace"
                      fontWeight="bold"
                    >
                      {item.id}
                    </text>
                    <rect
                      x="54"
                      y={y + 2}
                      width="240"
                      height="16"
                      rx="4"
                      fill="var(--bg-elevated)"
                      stroke="var(--border-subtle)"
                      strokeWidth="1"
                    />
                    <rect
                      x="54"
                      y={y + 2}
                      width={barW}
                      height="16"
                      rx="4"
                      fill={item.spent > 0 ? 'var(--chart-cyan)' : 'var(--text-muted)'}
                      fillOpacity={1}
                    />
                    <text
                      x="304"
                      y={y + 14}
                      fill="currentColor"
                      fontSize="11"
                      fontFamily="monospace"
                    >
                      {formatCu(item.spent)} CU ({item.sessionsCount} {t.anaSessionsUnit})
                    </text>
                  </g>
                );
              })}
            </svg>
          )}
        </section>

        {/* SVG Trend Line: Single Unified Domain for Plotted Geometry & Y-Axis Labels */}
        <section className="lab-surface rounded-xl p-5 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm font-bold text-lab-primary flex items-center gap-2">
              <Activity className="w-4 h-4 text-accent-emerald" />
              <span>{t.anaChartTrend}</span>
            </h2>
            <span className="font-mono tabular-nums text-xs text-lab-secondary">
              {formatCu(state.usage.balance)} CU
            </span>
          </div>

          {!analytics && analyticsFailed ? (
            <div className="h-40 lab-elevated rounded-xl p-4 flex items-center justify-center text-center text-xs text-lab-secondary">
              {t.anaUnavailableText}
            </div>
          ) : snapshots.length < 2 ? (
            <div className="h-40 lab-elevated rounded-xl p-4 flex items-center justify-center text-center text-xs text-lab-secondary">
              {analyticsLoading ? t.anaLoadingText : t.anaInsufficientTrend}
            </div>
          ) : (
            <svg
              viewBox="0 0 420 160"
              className="w-full h-40"
              role="img"
              aria-label={t.anaChartTrend}
            >
              <line x1="68" y1="26" x2="406" y2="26" stroke="currentColor" strokeOpacity="0.12" />
              <line x1="68" y1="80" x2="406" y2="80" stroke="currentColor" strokeOpacity="0.12" />
              <line x1="68" y1="134" x2="406" y2="134" stroke="currentColor" strokeOpacity="0.18" />
              {(() => {
                const vals = snapshots.map((s) => s.balance);
                const minVal = Math.min(...vals);
                const maxVal = Math.max(...vals);
                const rawDiff = maxVal - minVal;

                // Single shared domain for BOTH SVG Y-coordinates AND Y-axis labels;
                // preserves all nonzero balance changes without flattening!
                const domainLo =
                  rawDiff === 0
                    ? Math.max(0, minVal - 1.0)
                    : Math.max(0, minVal - rawDiff * 0.1);
                const domainHi =
                  rawDiff === 0
                    ? domainLo + 2.0
                    : maxVal + rawDiff * 0.1;
                const domainMid = (domainLo + domainHi) / 2;
                const domainSpan = Math.max(1e-6, domainHi - domainLo);

                const pts = snapshots.map((s, idx) => {
                  const x = 68 + (idx / Math.max(1, snapshots.length - 1)) * 338;
                  const y = 134 - ((s.balance - domainLo) / domainSpan) * 108;
                  return { x, y };
                });
                const d = pts
                  .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
                  .join(' ');
                const lastPt = pts[pts.length - 1];
                return (
                  <>
                    <text
                      x="4"
                      y="30"
                      fill="currentColor"
                      fillOpacity="0.78"
                      fontSize="10"
                      fontFamily="monospace"
                    >
                      {formatCu(domainHi)}
                    </text>
                    <text
                      x="4"
                      y="83"
                      fill="currentColor"
                      fillOpacity="0.62"
                      fontSize="10"
                      fontFamily="monospace"
                    >
                      {formatCu(domainMid)}
                    </text>
                    <text
                      x="4"
                      y="137"
                      fill="currentColor"
                      fillOpacity="0.78"
                      fontSize="10"
                      fontFamily="monospace"
                    >
                      {formatCu(domainLo)}
                    </text>
                    <path
                      d={d}
                      fill="none"
                      stroke="var(--chart-emerald)"
                      strokeWidth="2.5"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                    {lastPt && (
                      <circle cx={lastPt.x} cy={lastPt.y} r="3.5" fill="var(--chart-emerald)" />
                    )}
                  </>
                );
              })()}
            </svg>
          )}
        </section>
      </div>

      {/* Session Cost-per-Task Ledger */}
      <section className="lab-surface rounded-xl p-4 sm:p-5 space-y-4" data-testid="session-ledger">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <h2 className="text-base font-bold text-lab-primary">{t.anaLedgerTitle}</h2>
          <div className="flex flex-wrap items-center gap-2">
            <a
              href="/api/v1/analytics/export?format=csv"
              download="colab_sessions_ledger.csv"
              data-testid="export-csv-btn"
              className="btn-surface min-h-11 px-3.5 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5 text-accent-cyan" />
              <span>{t.anaExportCsv}</span>
            </a>
            <a
              href="/api/v1/analytics/export?format=json"
              download="colab_sessions_ledger.json"
              data-testid="export-json-btn"
              className="btn-surface min-h-11 px-3.5 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5 text-accent-emerald" />
              <span>{t.anaExportJson}</span>
            </a>
          </div>
        </div>

        {ledgerSessions.length === 0 ? (
          <div className="py-6 text-center text-xs text-lab-secondary">
            {analyticsLoading
              ? t.anaLoadingText
              : analyticsFailed
                ? t.anaUnavailableText
                : t.ledgerEmpty}
          </div>
        ) : (
          <>
            <div className="hidden md:block overflow-x-auto">
              <table className="w-full text-left text-xs font-mono tabular-nums border-collapse">
                <thead>
                  <tr className="border-b text-lab-secondary">
                    <th className="py-2.5 pr-3">{t.ledgerColSession}</th>
                    <th className="py-2.5 px-3">{t.ledgerColGpu}</th>
                    <th className="py-2.5 px-3">{t.ledgerColStatus}</th>
                    <th className="py-2.5 px-3">{t.ledgerColRate}</th>
                    <th className="py-2.5 px-3">{t.ledgerColUsed}</th>
                    <th className="py-2.5 pl-3">{t.ledgerColStopReason}</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {ledgerSessions.map((sess) => (
                    <tr key={sess.id}>
                      <td className="py-2.5 pr-3 font-semibold text-lab-primary break-anywhere max-w-[220px]">
                        {sess.name}
                      </td>
                      <td className="py-2.5 px-3 text-accent-cyan">{sess.accelerator}</td>
                      <td className="py-2.5 px-3">{sess.status}</td>
                      <td className="py-2.5 px-3">{formatCu(sess.rate_per_hour)}</td>
                      <td className="py-2.5 px-3 font-bold">{formatCu(sess.cu_used)} CU</td>
                      <td className="py-2.5 pl-3 text-lab-secondary break-anywhere">
                        {sess.stop_reason || '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="md:hidden space-y-2.5">
              {ledgerSessions.map((sess) => (
                <div
                  key={sess.id}
                  className="lab-elevated rounded-xl p-3.5 space-y-1.5 text-xs font-mono tabular-nums min-w-0"
                >
                  <div className="flex items-start justify-between gap-2">
                    <span className="font-bold text-lab-primary break-anywhere min-w-0">
                      {sess.name}
                    </span>
                    <span className="text-accent-cyan font-bold shrink-0">{sess.accelerator}</span>
                  </div>
                  <div className="flex items-center justify-between text-lab-secondary">
                    <span>{sess.status}</span>
                    <span>{formatCu(sess.cu_used)} CU</span>
                  </div>
                </div>
              ))}
            </div>
          </>
        )}
      </section>

      {/* Settings & Diagnostics Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <form
          onSubmit={handleSettingsSubmit}
          noValidate
          className="lg:col-span-7 lab-surface rounded-xl p-5 space-y-4 text-xs"
          data-testid="settings-form"
        >
          <div className="flex items-center gap-2">
            <Sliders className="w-4 h-4 text-accent-cyan" />
            <h2 className="text-base font-bold text-lab-primary">{t.settingsTitle}</h2>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
            {/* Daily CU Cap with >=44px Unlimited toggle */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <label htmlFor="daily-cap-field" className="font-semibold text-lab-secondary">
                  {t.settingsDailyCap}
                </label>
                <label className="inline-flex items-center justify-center gap-1.5 cursor-pointer text-[11px] text-lab-secondary min-h-11 min-w-11 px-2 rounded-lg hover:bg-black/5 dark:hover:bg-white/5">
                  <input
                    type="checkbox"
                    className="w-4 h-4 accent-[#0284C7]"
                    checked={dailyUnlimited}
                    onChange={(e) => {
                      markFieldDirty('daily_cu_cap');
                      setDailyUnlimited(e.target.checked);
                    }}
                  />
                  <span>{t.settingsUnlimitedToggle}</span>
                </label>
              </div>
              <input
                id="daily-cap-field"
                name="daily_cu_cap"
                data-testid="daily-cap-input"
                type="number"
                min={1}
                step={1}
                disabled={dailyUnlimited}
                value={dailyUnlimited ? '' : dailyCap}
                placeholder={dailyUnlimited ? t.unlimitedLabel : '100'}
                onChange={(e) => {
                  markFieldDirty('daily_cu_cap');
                  setDailyCap(e.target.value);
                }}
                className="w-full min-h-11 px-3.5 rounded-lg lab-elevated font-mono text-sm text-lab-primary disabled:opacity-50"
              />
            </div>

            {/* Session CU Cap with >=44px Unlimited toggle */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <label htmlFor="session-cap-field" className="font-semibold text-lab-secondary">
                  {t.settingsSessionCap}
                </label>
                <label className="inline-flex items-center justify-center gap-1.5 cursor-pointer text-[11px] text-lab-secondary min-h-11 min-w-11 px-2 rounded-lg hover:bg-black/5 dark:hover:bg-white/5">
                  <input
                    type="checkbox"
                    className="w-4 h-4 accent-[#0284C7]"
                    checked={sessionUnlimited}
                    onChange={(e) => {
                      markFieldDirty('session_cu_cap');
                      setSessionUnlimited(e.target.checked);
                    }}
                  />
                  <span>{t.settingsUnlimitedToggle}</span>
                </label>
              </div>
              <input
                id="session-cap-field"
                name="session_cu_cap"
                data-testid="session-cap-input"
                type="number"
                min={1}
                step={1}
                disabled={sessionUnlimited}
                value={sessionUnlimited ? '' : sessionCap}
                placeholder={sessionUnlimited ? t.unlimitedLabel : '40'}
                onChange={(e) => {
                  markFieldDirty('session_cu_cap');
                  setSessionCap(e.target.value);
                }}
                className="w-full min-h-11 px-3.5 rounded-lg lab-elevated font-mono text-sm text-lab-primary disabled:opacity-50"
              />
            </div>

            <div className="space-y-1">
              <label htmlFor="idle-min-field" className="block font-semibold text-lab-secondary">
                {t.settingsIdleMinutes}
              </label>
              <input
                id="idle-min-field"
                type="number"
                min={5}
                max={720}
                step={1}
                value={idleMinutes}
                onChange={(e) => {
                  markFieldDirty('idle_minutes');
                  setIdleMinutes(e.target.value);
                }}
                className="w-full min-h-11 px-3.5 rounded-lg lab-elevated font-mono text-sm text-lab-primary"
              />
            </div>

            <div className="space-y-1">
              <label htmlFor="busy-pct-field" className="block font-semibold text-lab-secondary">
                {t.settingsGpuBusyPct}
              </label>
              <input
                id="busy-pct-field"
                type="number"
                min={1}
                max={100}
                step={1}
                value={gpuBusyPct}
                onChange={(e) => {
                  markFieldDirty('gpu_busy_pct');
                  setGpuBusyPct(e.target.value);
                }}
                className="w-full min-h-11 px-3.5 rounded-lg lab-elevated font-mono text-sm text-lab-primary"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="space-y-1">
              <label htmlFor="settings-juicer-select" className="block font-semibold text-lab-secondary">
                {t.settingsDefaultJuicer}
              </label>
              <select
                id="settings-juicer-select"
                value={juicerMode}
                onChange={(e) => {
                  markFieldDirty('juicer_mode');
                  setJuicerMode(e.target.value as JuicerMode);
                }}
                className="w-full min-h-11 px-3 rounded-lg lab-elevated text-xs text-lab-primary"
              >
                <option value="economy">{t.juicerModeEconomy}</option>
                <option value="balanced">{t.juicerModeBalanced}</option>
                <option value="fastest">{t.juicerModeFastest}</option>
              </select>
            </div>

            <div className="space-y-1">
              <label htmlFor="settings-theme-select" className="block font-semibold text-lab-secondary">
                {t.toggleThemeLabel}
              </label>
              <select
                id="settings-theme-select"
                value={theme}
                onChange={(e) => onSetTheme(e.target.value as ThemeMode)}
                className="w-full min-h-11 px-3 rounded-lg lab-elevated text-xs text-lab-primary"
              >
                <option value="dark">{t.themeDark}</option>
                <option value="light">{t.themeLight}</option>
              </select>
            </div>

            <div className="space-y-1">
              <label htmlFor="settings-lang-select" className="block font-semibold text-lab-secondary">
                {t.toggleLangLabel}
              </label>
              <select
                id="settings-lang-select"
                value={lang}
                onChange={(e) => onSetLang(e.target.value as Lang)}
                className="w-full min-h-11 px-3 rounded-lg lab-elevated text-xs text-lab-primary"
              >
                <option value="zh">简体中文 (ZH)</option>
                <option value="en">English (EN)</option>
              </select>
            </div>
          </div>

          {validationError && (
            <div
              role="alert"
              data-testid="settings-validation-error"
              className="badge-rose rounded-lg px-3.5 py-2.5 text-xs font-medium"
            >
              {validationError}
            </div>
          )}

          <div className="pt-1 flex justify-end">
            <button
              type="submit"
              disabled={saving || settings === null}
              data-testid="save-settings-btn"
              className="btn-primary-cyan min-h-11 px-5 rounded-lg text-xs inline-flex items-center gap-2 disabled:opacity-50"
            >
              <Save className="w-4 h-4" />
              <span>{saving ? t.settingsSavingBtn : t.settingsSaveBtn}</span>
            </button>
          </div>
        </form>

        {/* System Diagnostics Panel */}
        <section className="lg:col-span-5 lab-surface rounded-xl p-5 space-y-4 text-xs">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-accent-emerald" />
            <h2 className="text-base font-bold text-lab-primary">{t.diagTitle}</h2>
          </div>

          <div className="space-y-2.5 font-mono">
            <div className="lab-elevated rounded-lg p-3 flex items-center justify-between gap-2">
              <span className="text-lab-secondary">{t.diagAuthMode}</span>
              <span className="badge-cyan px-2.5 py-0.5 rounded-full font-bold">
                {settings?.auth_mode ?? health?.auth_mode ?? state.user.mode}
              </span>
            </div>
            <div className="lab-elevated rounded-lg p-3 flex items-center justify-between gap-2">
              <span className="text-lab-secondary">{t.diagMockMode}</span>
              {resolvedMockMode === null ? (
                <span className="badge-amber px-2.5 py-0.5 rounded-full font-bold">
                  {t.diagChecking}
                </span>
              ) : (
                <span
                  className={`px-2.5 py-0.5 rounded-full font-bold ${
                    resolvedMockMode ? 'badge-emerald' : 'badge-cyan'
                  }`}
                >
                  {resolvedMockMode ? t.diagMockEngineLabel : t.diagCliEngineLabel}
                </span>
              )}
            </div>
            <div className="lab-elevated rounded-lg p-3 flex items-center justify-between gap-2">
              <span className="text-lab-secondary">{t.diagProxyStatus}</span>
              <span className="text-lab-primary">
                {settings?.proxy_configured ? t.diagEnabled : t.diagDisabled}
              </span>
            </div>
            <div className="lab-elevated rounded-lg p-3 flex items-center justify-between gap-2">
              <span className="text-lab-secondary">{t.diagHealthDb}</span>
              {healthFailed ? (
                <span className="text-accent-rose inline-flex items-center gap-1 font-bold">
                  <AlertTriangle className="w-3.5 h-3.5" />
                  <span>{t.diagDegraded}</span>
                </span>
              ) : health === null ? (
                <span className="text-lab-secondary inline-flex items-center gap-1">
                  <Clock className="w-3.5 h-3.5" />
                  <span>{t.diagChecking}</span>
                </span>
              ) : health.db && health.ok ? (
                <span className="text-accent-emerald inline-flex items-center gap-1 font-bold">
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  <span>{t.diagHealthy}</span>
                </span>
              ) : (
                <span className="text-accent-rose inline-flex items-center gap-1 font-bold">
                  <AlertTriangle className="w-3.5 h-3.5" />
                  <span>{t.diagDegraded}</span>
                </span>
              )}
            </div>
            <div className="lab-elevated rounded-lg p-3 flex items-center justify-between gap-2">
              <span className="text-lab-secondary">{t.diagRevision}</span>
              <span className="text-lab-primary">#{settings?.revision ?? '—'}</span>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
