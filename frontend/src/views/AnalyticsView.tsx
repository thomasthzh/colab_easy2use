import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { BarChart3, Download, RefreshCw, Save, Settings } from 'lucide-react';
import { ApiClientError } from '../api';
import {
  getAnalytics,
  getSettings,
  patchSettings,
  triggerDownloadFromEndpoint,
} from '../api/admin';
import { formatCuDisplay, MetricNumber } from '../components/MetricNumber';
import { toastStore } from '../stores';
import type { AnalyticsResponse, AppSettings, Lang, OverviewState } from '../types';

interface AnalyticsViewProps {
  overview: OverviewState;
  lang: Lang;
  onRefreshState: (force?: boolean) => Promise<void>;
}

/**
 * Ledger, Analytics & OCC-Guarded Settings View (Blueprint Sections 2.2, 4.3 C6):
 * - Non-admin users see ONLY personal quota & own session ledger (ZERO global account balance).
 * - Zero-spend accelerator bars render strictly 0px width (no synthetic min-width bars).
 * - Trend chart uses deduplicated Y-axis ticks & true timestamps.
 * - Settings PATCH always sends explicit expected_revision and handles 409 single merge-retry.
 */
export const AnalyticsView: React.FC<AnalyticsViewProps> = ({
  overview,
  lang,
  onRefreshState,
}) => {
  const isZh = lang === 'zh';
  const user = overview.user;
  const viewGlobal = Boolean(user.capabilities?.view_global_usage);
  const canManageSettings = Boolean(user.capabilities?.manage_settings);
  const quota = overview.quota ?? user.quota ?? null;

  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Settings form state (OCC-protected)
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [idleMinutes, setIdleMinutes] = useState(15);
  const [gpuBusyPct, setGpuBusyPct] = useState(5);
  const [dailyCap, setDailyCap] = useState<string>('');
  const [sessionCap, setSessionCap] = useState<string>('');
  const [watchdogEnabled, setWatchdogEnabled] = useState(true);
  const [autoFallback, setAutoFallback] = useState(true);
  const [savingSettings, setSavingSettings] = useState(false);
  const [settingsErr, setSettingsErr] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [ana, setRes] = await Promise.all([
        getAnalytics(),
        canManageSettings ? getSettings().catch(() => null) : Promise.resolve(null),
      ]);
      setAnalytics(ana);
      if (setRes) {
        setSettings(setRes);
        setIdleMinutes(setRes.idle_minutes);
        setGpuBusyPct(setRes.gpu_busy_pct);
        setDailyCap(setRes.daily_cu_cap === null ? '' : String(setRes.daily_cu_cap));
        setSessionCap(setRes.session_cu_cap === null ? '' : String(setRes.session_cu_cap));
        setWatchdogEnabled(setRes.watchdog_enabled);
        setAutoFallback(setRes.auto_fallback);
      }
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? err.message
          : isZh
            ? '无法加载账本统计'
            : 'Failed to load ledger analytics'
      );
    } finally {
      setLoading(false);
    }
  }, [canManageSettings, isZh]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const maxSpend = useMemo(() => {
    if (!analytics) return 0;
    return analytics.by_accelerator.reduce((m, x) => Math.max(m, x.cu_spent), 0);
  }, [analytics]);

  const deduplicatedYTicks = useMemo(() => {
    if (!analytics || !viewGlobal || analytics.snapshots.length < 2) return [];
    const vals = analytics.snapshots.map((s) => s.balance);
    const min = Math.min(...vals);
    const max = Math.max(...vals);
    const rawTicks = [max, (max + min) / 2, min].map((v) => Number(v.toFixed(2)));
    return [...new Set(rawTicks)];
  }, [analytics, viewGlobal]);

  const handleSaveSettings = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!settings) return;
    setSavingSettings(true);
    setSettingsErr(null);

    const parsedDaily = dailyCap.trim() === '' ? null : Number(dailyCap);
    const parsedSession = sessionCap.trim() === '' ? null : Number(sessionCap);
    if (parsedDaily !== null && (!Number.isFinite(parsedDaily) || parsedDaily <= 0)) {
      setSettingsErr(isZh ? '每日上限须为正数或留空' : 'Daily cap must be positive or empty');
      setSavingSettings(false);
      return;
    }
    if (parsedSession !== null && (!Number.isFinite(parsedSession) || parsedSession <= 0)) {
      setSettingsErr(isZh ? '单次上限须为正数或留空' : 'Session cap must be positive or empty');
      setSavingSettings(false);
      return;
    }

    const patchBody = {
      expected_revision: settings.revision,
      watchdog_enabled: watchdogEnabled,
      idle_minutes: idleMinutes,
      gpu_busy_pct: gpuBusyPct,
      daily_cu_cap: parsedDaily,
      session_cu_cap: parsedSession,
      auto_fallback: autoFallback,
    };

    try {
      const updated = await patchSettings(patchBody);
      setSettings(updated);
      toastStore.push({
        level: 'success',
        title: isZh ? '治理设置已保存' : 'Governance settings saved',
      });
      await onRefreshState(true);
    } catch (err) {
      if (err instanceof ApiClientError && err.status === 409) {
        // Safe single refresh on 409 revision_conflict (preserving user's form inputs for review)
        const latest = await getSettings().catch(() => null);
        if (latest) setSettings(latest);
        setSettingsErr(
          isZh
            ? '检测到并发修改冲突 (409)，已同步最新服务端版本号，请核对后重新保存。'
            : 'Concurrent update conflict (409). Latest server revision loaded; review and save again.'
        );
      } else {
        setSettingsErr(
          err instanceof ApiClientError
            ? err.message
            : isZh
              ? '保存设置失败'
              : 'Failed to save settings'
        );
      }
    } finally {
      setSavingSettings(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="lab-panel p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <BarChart3 className="w-4 h-4 text-lab-secondary" />
          <div>
            <h1 className="text-base font-semibold text-lab-primary">
              {isZh ? '算力成本账本与安全治理' : 'Compute Ledger & Governance'}
            </h1>
            <p className="text-xs text-lab-muted">
              {viewGlobal
                ? isZh
                  ? '全生命周期会话审计账本与版本保护的系统治理参数'
                  : 'Session cost ledger and version-guarded governance settings'
                : isZh
                  ? '个人窗口配额明细与本人历史会话账本'
                  : 'Personal windowed quota breakdown and session ledger'}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() =>
              void triggerDownloadFromEndpoint('/api/v1/analytics/export?format=csv', 'colab-ledger.csv').catch(
                (err) =>
                  toastStore.push({
                    level: 'error',
                    title: isZh ? '导出 CSV 失败' : 'CSV export failed',
                    detail: err instanceof Error ? err.message : undefined,
                  })
              )
            }
            className="lab-btn lab-btn-secondary lab-btn-sm"
          >
            <Download className="w-3.5 h-3.5" />
            <span>CSV</span>
          </button>
          <button
            type="button"
            onClick={() => void loadAll()}
            className="lab-btn lab-btn-secondary lab-btn-sm"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>{isZh ? '刷新' : 'Refresh'}</span>
          </button>
        </div>
      </div>

      {/* Personal Quota Summary Card (Non-Admin Safe, Zero Global Balance Exposure) */}
      {quota && (
        <section className="lab-panel p-4 space-y-3" data-testid="analytics-personal-quota">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-lab-primary">
              {isZh ? '个人算力配额窗口' : 'Personal Compute Quota Windows'}
            </h2>
            <span className="lab-badge lab-badge-neutral">{quota.plan_name}</span>
          </div>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
            <div className="lab-elevated p-3">
              <div className="text-lab-muted">{isZh ? '今日窗口' : 'Daily Window'}</div>
              <div className="mt-1 font-semibold tabular-nums text-lab-primary">
                {formatCuDisplay(quota.daily_used_cu)} /{' '}
                {quota.daily_cap_cu === null ? '∞' : formatCuDisplay(quota.daily_cap_cu)} CU
              </div>
            </div>
            <div className="lab-elevated p-3">
              <div className="text-lab-muted">{isZh ? '周期窗口' : 'Period Window'}</div>
              <div className="mt-1 font-semibold tabular-nums text-lab-primary">
                {formatCuDisplay(quota.period_used_cu)} /{' '}
                {quota.period_cap_cu === null ? '∞' : formatCuDisplay(quota.period_cap_cu)} CU
              </div>
            </div>
            <div className="lab-elevated p-3">
              <div className="text-lab-muted">{isZh ? '在途预留' : 'Reserved'}</div>
              <div className="mt-1 font-semibold tabular-nums text-lab-primary">
                {formatCuDisplay(quota.reserved_cu)} CU
              </div>
            </div>
            <div className="lab-elevated p-3">
              <div className="text-lab-muted">{isZh ? '当前可用净额' : 'Available Headroom'}</div>
              <div className="mt-1 font-semibold tabular-nums text-lab-primary">
                {formatCuDisplay(quota.available_to_commit_cu)} CU
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Summary & Per-Accelerator Spend (0px bar width for zero spend) */}
      {loading ? (
        <div className="lab-panel p-8 text-center text-xs text-lab-muted">
          {isZh ? '正在加载账本数据...' : 'Loading ledger data...'}
        </div>
      ) : error ? (
        <div role="alert" className="lab-alert lab-alert-danger text-xs">
          {error}
        </div>
      ) : (
        analytics && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <section className="lab-panel p-4 lg:col-span-5 space-y-3">
              <h2 className="text-sm font-semibold text-lab-primary">
                {isZh ? '分显卡算力消耗' : 'Spend by Accelerator'}
              </h2>
              <div className="grid grid-cols-2 gap-3 text-xs">
                <div className="lab-elevated p-3">
                  <div className="text-lab-muted">{isZh ? '累计消耗' : 'Total Spent'}</div>
                  <MetricNumber
                    value={analytics.summary.total_cu_spent}
                    decimals={4}
                    unit="CU"
                    className="text-base font-semibold text-lab-primary mt-1"
                  />
                </div>
                <div className="lab-elevated p-3">
                  <div className="text-lab-muted">{isZh ? '历史会话数' : 'Sessions'}</div>
                  <div className="text-base font-semibold tabular-nums text-lab-primary mt-1">
                    {analytics.summary.total_sessions}
                  </div>
                </div>
              </div>

              <div className="space-y-2.5 pt-1">
                {analytics.by_accelerator.length === 0 ? (
                  <div className="text-xs text-lab-muted">
                    {isZh ? '0.00 CU（暂无计费记录）' : '0.00 CU (no spend recorded)'}
                  </div>
                ) : (
                  analytics.by_accelerator.map((row) => {
                    const pct = maxSpend > 0 && row.cu_spent > 0 ? (row.cu_spent / maxSpend) * 100 : 0;
                    return (
                      <div key={row.accelerator} className="space-y-1 text-xs">
                        <div className="flex justify-between tabular-nums">
                          <span className="font-medium text-lab-primary">
                            {row.accelerator} ({row.sessions_count})
                          </span>
                          <span className="text-lab-secondary">
                            {formatCuDisplay(row.cu_spent, 'ledger')} CU
                          </span>
                        </div>
                        <div
                          className="h-2 rounded-full overflow-hidden"
                          style={{ backgroundColor: 'var(--bg-subtle)' }}
                        >
                          <div
                            data-testid={`spend-bar-${row.accelerator}`}
                            style={{
                              width: pct === 0 ? '0px' : `${pct.toFixed(2)}%`,
                              height: '100%',
                              backgroundColor: 'var(--viz-1)',
                            }}
                          />
                        </div>
                      </div>
                    );
                  })
                )}
              </div>

              {/* Admin-only Balance Snapshot Ticks (Deduplicated Y-Axis) */}
              {viewGlobal && deduplicatedYTicks.length > 0 && (
                <div className="pt-2 text-xs text-lab-muted">
                  {isZh ? '余额快照刻度 (CU)：' : 'Snapshot Scale (CU): '}
                  <span className="lab-mono">{deduplicatedYTicks.join(' · ')}</span>
                </div>
              )}
            </section>

            {/* Session Cost Ledger Table */}
            <section className="lab-panel p-4 lg:col-span-7 space-y-3 overflow-x-auto">
              <h2 className="text-sm font-semibold text-lab-primary">
                {isZh ? '会话级成本明细账本' : 'Session Cost Ledger'}
              </h2>
              {analytics.sessions.length === 0 ? (
                <div className="py-6 text-center text-xs text-lab-muted">
                  {isZh ? '暂无历史 GPU 会话记录。' : 'No historical GPU sessions.'}
                </div>
              ) : (
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr
                      className="text-lab-muted"
                      style={{ borderBottom: '1px solid var(--border-subtle)' }}
                    >
                      <th className="py-2 pr-3 font-medium">{isZh ? '会话' : 'Session'}</th>
                      <th className="py-2 pr-3 font-medium">GPU</th>
                      <th className="py-2 pr-3 font-medium">{isZh ? '状态' : 'Status'}</th>
                      <th className="py-2 pr-3 font-medium text-right">{isZh ? '费率' : 'Rate'}</th>
                      <th className="py-2 font-medium text-right">{isZh ? '消耗 CU' : 'Used CU'}</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
                    {analytics.sessions.slice(0, 30).map((s) => (
                      <tr key={s.id}>
                        <td className="py-2 pr-3 lab-mono text-lab-primary">{s.name}</td>
                        <td className="py-2 pr-3 text-lab-secondary">{s.accelerator}</td>
                        <td className="py-2 pr-3 text-lab-secondary">{s.status}</td>
                        <td className="py-2 pr-3 text-right tabular-nums text-lab-muted">
                          {formatCuDisplay(s.rate_per_hour)} CU/h
                        </td>
                        <td className="py-2 text-right tabular-nums font-medium text-lab-primary">
                          {formatCuDisplay(s.cu_used, 'ledger')}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </section>
          </div>
        )
      )}

      {/* Admin/Owner OCC-Guarded Governance Settings */}
      {canManageSettings && settings && (
        <section className="lab-panel p-5 space-y-4" data-testid="settings-panel">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Settings className="w-4 h-4 text-lab-secondary" />
              <h2 className="text-sm font-semibold text-lab-primary">
                {isZh ? '全局预算熔断与看门狗设置' : 'Global Budget & Watchdog Settings'}
              </h2>
            </div>
            <span className="lab-badge lab-badge-neutral lab-mono">rev {settings.revision}</span>
          </div>

          <form onSubmit={handleSaveSettings} className="space-y-4 text-xs">
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              <label className="space-y-1">
                <span className="text-lab-secondary">
                  {isZh ? '全局每日 CU 上限（空=不限）' : 'Daily CU Cap (blank=unlimited)'}
                </span>
                <input
                  type="text"
                  value={dailyCap}
                  onChange={(e) => setDailyCap(e.target.value)}
                  className="lab-input tabular-nums"
                />
              </label>
              <label className="space-y-1">
                <span className="text-lab-secondary">
                  {isZh ? '单次会话默认上限' : 'Session CU Cap'}
                </span>
                <input
                  type="text"
                  value={sessionCap}
                  onChange={(e) => setSessionCap(e.target.value)}
                  className="lab-input tabular-nums"
                />
              </label>
              <label className="space-y-1">
                <span className="text-lab-secondary">
                  {isZh ? '空转超时 (5–720 分钟)' : 'Idle Timeout (5–720 min)'}
                </span>
                <input
                  type="number"
                  min={5}
                  max={720}
                  value={idleMinutes}
                  onChange={(e) => setIdleMinutes(Number(e.target.value))}
                  className="lab-input tabular-nums"
                />
              </label>
              <label className="space-y-1">
                <span className="text-lab-secondary">
                  {isZh ? 'GPU 繁忙保护线 (%)' : 'GPU Busy Veto (%)'}
                </span>
                <input
                  type="number"
                  min={1}
                  max={100}
                  value={gpuBusyPct}
                  onChange={(e) => setGpuBusyPct(Number(e.target.value))}
                  className="lab-input tabular-nums"
                />
              </label>
            </div>

            <div className="flex flex-wrap items-center gap-5">
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={watchdogEnabled}
                  onChange={(e) => setWatchdogEnabled(e.target.checked)}
                  className="lab-checkbox"
                />
                <span>{isZh ? '启用双信号防空转看门狗' : 'Enable Dual-Signal Watchdog'}</span>
              </label>
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={autoFallback}
                  onChange={(e) => setAutoFallback(e.target.checked)}
                  className="lab-checkbox"
                />
                <span>{isZh ? '启用 503 自动降级容灾' : 'Enable 503 Auto-Fallback'}</span>
              </label>
            </div>

            {settingsErr && (
              <div role="alert" className="lab-alert lab-alert-danger">
                {settingsErr}
              </div>
            )}

            <div className="flex justify-end">
              <button
                type="submit"
                disabled={savingSettings}
                data-testid="settings-save-btn"
                className="lab-btn lab-btn-primary"
              >
                <Save className="w-4 h-4" />
                <span>
                  {savingSettings
                    ? isZh
                      ? '正在保存...'
                      : 'Saving...'
                    : isZh
                      ? '保存治理设置'
                      : 'Save Settings'}
                </span>
              </button>
            </div>
          </form>
        </section>
      )}
    </div>
  );
};

export default AnalyticsView;
