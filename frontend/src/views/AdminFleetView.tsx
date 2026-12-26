import React, { useCallback, useEffect, useState } from 'react';
import {
  ExternalLink,
  OctagonAlert,
  RefreshCw,
  Shield,
  SlidersHorizontal,
  UserX,
} from 'lucide-react';
import { api, ApiClientError, isVerifiedStoppedOperation } from '../api';
import {
  getAdminFleet,
  getAdminOverview,
  getAdminQuotas,
  patchAdminQuota,
  terminateOwnerSessions,
} from '../api/admin';
import { formatCuDisplay } from '../components/MetricNumber';
import { Modal } from '../components/Modal';
import { toastStore } from '../stores';
import type {
  AdminFleetItem,
  AdminFleetResponse,
  AdminOverviewSummary,
  AdminQuotaPolicyRecord,
  Lang,
  OverviewState,
} from '../types';

interface AdminFleetViewProps {
  overview: OverviewState;
  lang: Lang;
  onRefreshState: (force?: boolean) => Promise<void>;
}

const ALL_GPUS = ['T4', 'L4', 'A100', 'G4', 'H100'];

/**
 * Admin Fleet & Quota Operations Console (Blueprint Sections 3.1 A3, 4.4, 7.1):
 * - Pending approval callout strictly uses --sig-notice blue (NEVER billing orange --sig-active).
 * - Fleet table displays active sessions, phase, burn/cap, and single-click Stop or Freeze & Reclaim.
 * - Member quota editor enforces OCC expected_revision.
 */
export const AdminFleetView: React.FC<AdminFleetViewProps> = ({
  overview,
  lang,
  onRefreshState,
}) => {
  const isZh = lang === 'zh';
  const user = overview.user;
  const pendingCount = user.pending_admin_count ?? 0;

  const [fleet, setFleet] = useState<AdminFleetResponse | null>(null);
  const [adminOverview, setAdminOverview] = useState<AdminOverviewSummary | null>(null);
  const [quotas, setQuotas] = useState<AdminQuotaPolicyRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [quotasError, setQuotasError] = useState<string | null>(null);

  const [freezeTarget, setFreezeTarget] = useState<string | null>(null);
  const [freezing, setFreezing] = useState(false);

  const [editQuota, setEditQuota] = useState<AdminQuotaPolicyRecord | null>(null);
  const [editEnabled, setEditEnabled] = useState(false);
  const [editDaily, setEditDaily] = useState('');
  const [editPeriod, setEditPeriod] = useState('');
  const [editSession, setEditSession] = useState('');
  const [editGpus, setEditGpus] = useState<string[]>([]);
  const [savingQuota, setSavingQuota] = useState(false);
  const [quotaErr, setQuotaErr] = useState<string | null>(null);

  const loadAdminData = useCallback(async () => {
    setLoading(true);
    setError(null);
    setQuotasError(null);
    try {
      const [fleetRes, quotasRes, overviewRes] = await Promise.allSettled([
        getAdminFleet(),
        getAdminQuotas(),
        getAdminOverview(),
      ]);
      if (overviewRes.status === 'fulfilled') {
        setAdminOverview(overviewRes.value);
      }
      if (fleetRes.status === 'fulfilled') {
        setFleet(fleetRes.value);
      } else {
        const err = fleetRes.reason;
        setError(
          err instanceof ApiClientError
            ? err.message
            : isZh
              ? '加载算力管控视图失败'
              : 'Failed to load admin fleet console'
        );
      }
      if (quotasRes.status === 'fulfilled') {
        setQuotas(quotasRes.value);
      } else {
        const err = quotasRes.reason;
        setQuotasError(
          err instanceof ApiClientError
            ? err.message
            : isZh
              ? '无法加载成员配额策略'
              : 'Failed to load member quota policies'
        );
      }
    } finally {
      setLoading(false);
    }
  }, [isZh]);

  useEffect(() => {
    void loadAdminData();
  }, [loadAdminData]);

  const handleStopSession = async (item: AdminFleetItem) => {
    try {
      const res = await api.stopGpu(item.session_id);
      const verified = isVerifiedStoppedOperation(res.operation);
      toastStore.push({
        level: verified ? 'success' : res.operation?.status === 'CLEANUP_PENDING' ? 'warn' : 'info',
        persistent: !verified,
        title: verified
          ? isZh ? `已核验停止：${item.name}` : `Verified stopped: ${item.name}`
          : res.operation?.status === 'CLEANUP_PENDING'
            ? isZh ? `${item.name} 清理待确认（可能持续计费）` : `${item.name} cleanup pending (billing may continue)`
            : isZh ? `已受理停卡指令，等待核验：${item.name}` : `Stop pending verification: ${item.name}`,
      });
      await loadAdminData();
      await onRefreshState(true);
    } catch (err) {
      toastStore.push({
        level: 'error',
        title: isZh ? '停止会话失败' : 'Failed to stop session',
        detail: err instanceof ApiClientError ? err.message : undefined,
      });
    }
  };

  const confirmFreezeOwner = async () => {
    if (!freezeTarget) return;
    setFreezing(true);
    try {
      const op = await terminateOwnerSessions(freezeTarget, {
        freeze_compute: true,
        reason: 'admin_fleet_freeze',
      });
      setFreezeTarget(null);
      toastStore.push({
        level: 'warn',
        title: isZh ? `已冻结 ${freezeTarget} 算力并触发回收` : `Frozen & reclaiming compute for ${freezeTarget}`,
        detail: `op=${op.operation_id} (${op.status})`,
      });
      await loadAdminData();
      await onRefreshState(true);
    } catch (err) {
      toastStore.push({
        level: 'error',
        title: isZh ? '冻结回收失败' : 'Freeze & reclaim failed',
        detail: err instanceof ApiClientError ? err.message : undefined,
      });
    } finally {
      setFreezing(false);
    }
  };

  const openQuotaEditor = (rec: AdminQuotaPolicyRecord) => {
    setEditQuota(rec);
    setEditEnabled(rec.compute_enabled);
    setEditDaily(rec.daily_cap_cu === null ? '' : String(rec.daily_cap_cu));
    setEditPeriod(rec.period_cap_cu === null ? '' : String(rec.period_cap_cu));
    setEditSession(rec.session_cap_cu === null ? '' : String(rec.session_cap_cu));
    setEditGpus([...rec.allowed_accelerators]);
    setQuotaErr(null);
  };

  const handleSaveQuota = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!editQuota) return;
    setSavingQuota(true);
    setQuotaErr(null);
    try {
      await patchAdminQuota(editQuota.owner, {
        expected_revision: editQuota.revision,
        compute_enabled: editEnabled,
        unfreeze: !editQuota.compute_enabled && editEnabled,
        daily_cu_cap: editDaily.trim() === '' ? null : Number(editDaily),
        period_cu_cap: editPeriod.trim() === '' ? null : Number(editPeriod),
        session_cu_cap: editSession.trim() === '' ? null : Number(editSession),
        allowed_accelerators: editGpus,
        reason: 'admin_console_update',
      });
      setEditQuota(null);
      toastStore.push({
        level: 'success',
        title: isZh ? `已更新 ${editQuota.owner} 的配额策略` : `Updated quota policy for ${editQuota.owner}`,
      });
      await loadAdminData();
    } catch (err) {
      setQuotaErr(
        err instanceof ApiClientError
          ? err.message
          : isZh
            ? '配额保存失败（请检查版本冲突）'
            : 'Quota update failed'
      );
    } finally {
      setSavingQuota(false);
    }
  };

  return (
    <div className="space-y-4" data-testid="admin-fleet-view">
      {/* Pending Approval Inbox Callout (Dedicated --sig-notice blue, NEVER --sig-active orange) */}
      {(pendingCount > 0 || user.admin_url) && (
        <section
          data-testid="admin-approval-notice"
          className="lab-panel lab-rail-notice p-4 flex flex-wrap items-center justify-between gap-3"
        >
          <div className="flex items-center gap-3 text-xs">
            <span className="lab-badge lab-badge-notice" data-testid="admin-pending-badge">
              <span className="lab-dot lab-dot-notice" />
              {pendingCount > 0
                ? isZh
                  ? `${pendingCount} 项待审批`
                  : `${pendingCount} Pending Approvals`
                : isZh
                  ? '成员审批收件箱'
                  : 'Approval Inbox'}
            </span>
            <span className="text-lab-secondary">
              {isZh
                ? '待审成员申请与邮件通知状态在独立审批管理页集中处理。'
                : 'Review pending access requests and mail delivery states in the approval portal.'}
            </span>
          </div>
          {user.admin_url && (
            <a href={user.admin_url} className="lab-btn lab-btn-secondary lab-btn-sm">
              <ExternalLink className="w-3.5 h-3.5" />
              <span>{isZh ? '打开成员审批后台' : 'Open Approval Portal'}</span>
            </a>
          )}
        </section>
      )}

      {/* Fleet Header */}
      <div className="lab-panel p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <Shield className="w-4 h-4 text-sig-notice" />
          <div>
            <h1 className="text-base font-semibold text-lab-primary">
              {isZh ? '算力管控与配额控制台' : 'Admin Fleet & Quota Operations'}
            </h1>
            <p className="text-xs text-lab-muted">
              {isZh
                ? '实时管控全站租约槽位、清理积压及成员并发版本保护配额策略'
                : 'Monitor active lease slots, cleanup backlog, and version-guarded member quotas'}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => void loadAdminData()}
          className="lab-btn lab-btn-secondary lab-btn-sm"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          <span>{isZh ? '刷新状态' : 'Refresh'}</span>
        </button>
      </div>

      {/* Loaded Body Marker */}
      <div className="space-y-4" data-testid={loading ? undefined : 'admin-fleet-ready'}>
      {/* Fleet Status Summary */}
      {fleet && (
        <div className="grid grid-cols-2 md:grid-cols-5 gap-3 text-xs">
          <div className="lab-panel p-3.5">
            <div className="text-lab-muted">{isZh ? '活跃租约槽位' : 'Active Lease Slots'}</div>
            <div className="mt-1 text-base font-semibold tabular-nums text-lab-primary">
              {fleet.active_count} / {fleet.max_concurrent_sessions}
            </div>
          </div>
          <div className="lab-panel p-3.5">
            <div className="text-lab-muted">{isZh ? '清理积压' : 'Cleanup Backlog'}</div>
            <div
              className={`mt-1 text-base font-semibold tabular-nums ${
                fleet.cleanup_pending_count > 0 ? 'text-sig-warn' : 'text-lab-primary'
              }`}
            >
              {fleet.cleanup_pending_count}
            </div>
          </div>
          <div className="lab-panel p-3.5">
            <div className="text-lab-muted">{isZh ? '控制器角色' : 'Controller Role'}</div>
            <div className="mt-1 text-base font-semibold lab-mono text-lab-primary">
              {fleet.deployment_role}
            </div>
          </div>
          <div className="lab-panel p-3.5">
            <div className="text-lab-muted">{isZh ? '付费启动门禁' : 'Paid Starts Gate'}</div>
            <div className="mt-1 text-base font-semibold text-lab-primary">
              {fleet.accept_paid_starts
                ? isZh
                  ? '开放'
                  : 'Open'
                : isZh
                  ? '已熔断锁定'
                  : 'Locked'}
            </div>
          </div>
          <div className="lab-panel p-3.5" data-testid="admin-owner-floor-card">
            <div className="text-lab-muted">{isZh ? '管理员保底池' : 'Owner Floor Reserve'}</div>
            <div className="mt-1 text-base font-semibold tabular-nums text-lab-primary">
              {adminOverview?.owner_floor_cu !== null && adminOverview?.owner_floor_cu !== undefined
                ? `${formatCuDisplay(adminOverview.owner_floor_cu)} CU`
                : '—'}
            </div>
          </div>
        </div>
      )}

      {/* Active Fleet Table */}
      <section className="lab-panel p-4 space-y-3 overflow-x-auto">
        <h2 className="text-sm font-semibold text-lab-primary">
          {isZh ? '全站活跃与待清理会话' : 'Active & Cleanup-Pending Fleet'}
        </h2>
        {loading ? (
          <div className="py-6 text-center text-xs text-lab-muted">
            {isZh ? '正在读取算力管控状态...' : 'Loading fleet...'}
          </div>
        ) : error ? (
          <div role="alert" className="lab-alert lab-alert-danger text-xs">
            {error}
          </div>
        ) : !fleet || fleet.items.length === 0 ? (
          <div className="py-6 text-center text-xs text-lab-muted">
            {isZh ? '当前无活跃或待清理 GPU 会话。' : 'No active or cleanup-pending sessions.'}
          </div>
        ) : (
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr
                className="text-lab-muted"
                style={{ borderBottom: '1px solid var(--border-subtle)' }}
              >
                <th className="py-2 pr-3 font-medium">{isZh ? '成员' : 'Owner'}</th>
                <th className="py-2 pr-3 font-medium">{isZh ? '显卡 / 状态' : 'GPU / Status'}</th>
                <th className="py-2 pr-3 font-medium">{isZh ? '阶段' : 'Phase'}</th>
                <th className="py-2 pr-3 font-medium text-right">{isZh ? '已耗 / 上限' : 'Used / Cap'}</th>
                <th className="py-2 font-medium text-right">{isZh ? '操作' : 'Actions'}</th>
              </tr>
            </thead>
            <tbody className="divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
              {fleet.items.map((item) => (
                <tr key={item.session_id}>
                  <td className="py-2.5 pr-3">
                    <div className="font-medium text-lab-primary">
                      {item.owner_display_name ?? item.owner}
                    </div>
                    <div className="lab-mono text-lab-muted">{item.name}</div>
                  </td>
                  <td className="py-2.5 pr-3">
                    <span
                      className={`lab-badge ${
                        item.status === 'CLEANUP_PENDING'
                          ? 'lab-badge-warn'
                          : 'lab-badge-active'
                      }`}
                    >
                      {item.accelerator} · {item.status}
                    </span>
                  </td>
                  <td className="py-2.5 pr-3 lab-mono text-lab-secondary">
                    {item.allocation_phase}
                  </td>
                  <td className="py-2.5 pr-3 text-right tabular-nums text-lab-primary">
                    {formatCuDisplay(item.cu_used, 'ledger')} /{' '}
                    {item.cu_cap === null ? '∞' : formatCuDisplay(item.cu_cap)} CU
                  </td>
                  <td className="py-2.5 text-right">
                    <div className="inline-flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => void handleStopSession(item)}
                        className="lab-btn lab-btn-secondary lab-btn-sm"
                      >
                        <OctagonAlert className="w-3.5 h-3.5" />
                        <span>{isZh ? '停止' : 'Stop'}</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => setFreezeTarget(item.owner)}
                        className="lab-btn lab-btn-danger lab-btn-sm"
                      >
                        <UserX className="w-3.5 h-3.5" />
                        <span>{isZh ? '冻结回收' : 'Freeze'}</span>
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      {/* Member Quota Policy Table (OCC Editor) */}
      <section className="lab-panel p-4 space-y-3 overflow-x-auto">
        <h2 className="text-sm font-semibold text-lab-primary">
          {isZh ? '成员算力配额策略 (OCC)' : 'Member Quota Policies (OCC)'}
        </h2>
        {quotasError ? (
          <div role="alert" className="lab-alert lab-alert-danger text-xs">
            {quotasError}
          </div>
        ) : quotas.length === 0 ? (
          <div className="py-4 text-xs text-lab-muted">
            {isZh ? '暂无独立成员配额投影记录。' : 'No member quota projections found.'}
          </div>
        ) : (
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr
                className="text-lab-muted"
                style={{ borderBottom: '1px solid var(--border-subtle)' }}
              >
                <th className="py-2 pr-3 font-medium">{isZh ? '成员' : 'Member'}</th>
                <th className="py-2 pr-3 font-medium">{isZh ? '状态 / 套餐' : 'Status / Plan'}</th>
                <th className="py-2 pr-3 font-medium">{isZh ? '允许显卡' : 'GPUs'}</th>
                <th className="py-2 pr-3 font-medium text-right">{isZh ? '可用净额' : 'Headroom'}</th>
                <th className="py-2 font-medium text-right">{isZh ? '编辑' : 'Edit'}</th>
              </tr>
            </thead>
            <tbody className="divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
              {quotas.map((q) => (
                <tr key={q.owner}>
                  <td className="py-2.5 pr-3">
                    <div className="font-medium text-lab-primary">
                      {q.display_name ?? q.owner}
                    </div>
                    <div className="lab-mono text-lab-muted">
                      rev {q.revision} · ep {q.access_epoch}
                    </div>
                  </td>
                  <td className="py-2.5 pr-3">
                    <span
                      className={`lab-badge ${
                        q.compute_enabled ? 'lab-badge-live' : 'lab-badge-sim'
                      }`}
                    >
                      {q.compute_enabled ? q.plan_name : '0-CU Learner'}
                    </span>
                  </td>
                  <td className="py-2.5 pr-3 lab-mono text-lab-secondary">
                    {q.allowed_accelerators.join(', ') || '—'}
                  </td>
                  <td className="py-2.5 pr-3 text-right tabular-nums text-lab-primary">
                    {formatCuDisplay(q.available_to_commit_cu)} CU
                  </td>
                  <td className="py-2.5 text-right">
                    <button
                      type="button"
                      onClick={() => openQuotaEditor(q)}
                      className="lab-btn lab-btn-secondary lab-btn-sm"
                    >
                      <SlidersHorizontal className="w-3.5 h-3.5" />
                      <span>{isZh ? '调整配额' : 'Edit'}</span>
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
      </div>

      {/* Confirm Freeze Owner Modal */}
      <Modal
        open={Boolean(freezeTarget)}
        onClose={() => !freezing && setFreezeTarget(null)}
        title={isZh ? '确认冻结成员算力并定向回收' : 'Freeze Member Compute & Reclaim GPUs'}
        footer={
          <>
            <button
              type="button"
              data-cancel-focus="true"
              onClick={() => setFreezeTarget(null)}
              disabled={freezing}
              className="lab-btn lab-btn-secondary"
            >
              {isZh ? '取消' : 'Cancel'}
            </button>
            <button
              type="button"
              disabled={freezing}
              onClick={() => void confirmFreezeOwner()}
              className="lab-btn lab-btn-danger"
            >
              {freezing ? (isZh ? '正在冻结...' : 'Freezing...') : isZh ? '确认冻结并回收' : 'Freeze & Reclaim'}
            </button>
          </>
        }
      >
        <p className="text-xs text-lab-secondary">
          {freezeTarget
            ? isZh
              ? `将在核心库立即锁定 ${freezeTarget} 的算力权限、递增 access_epoch 与 source_revision，并在 3 秒内定向回收其活跃 GPU，不影响其他成员。`
              : `Immediately locks compute for ${freezeTarget} in core DB, increments access_epoch and source_revision, and reclaims their active GPUs without affecting other members.`
            : ''}
        </p>
      </Modal>

      {/* OCC Member Quota Editor Modal */}
      <Modal
        open={Boolean(editQuota)}
        onClose={() => !savingQuota && setEditQuota(null)}
        title={
          editQuota
            ? isZh
              ? `编辑配额：${editQuota.display_name ?? editQuota.owner} (rev ${editQuota.revision})`
              : `Edit Quota: ${editQuota.display_name ?? editQuota.owner} (rev ${editQuota.revision})`
            : ''
        }
        footer={
          <>
            <button
              type="button"
              data-cancel-focus="true"
              onClick={() => setEditQuota(null)}
              disabled={savingQuota}
              className="lab-btn lab-btn-secondary"
            >
              {isZh ? '取消' : 'Cancel'}
            </button>
            <button
              type="submit"
              form="admin-quota-form"
              disabled={savingQuota}
              className="lab-btn lab-btn-primary"
            >
              {savingQuota ? (isZh ? '保存中...' : 'Saving...') : isZh ? '提交配额更新' : 'Save Quota'}
            </button>
          </>
        }
      >
        <form id="admin-quota-form" onSubmit={handleSaveQuota} className="space-y-3 text-xs">
          <label className="inline-flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={editEnabled}
              onChange={(e) => setEditEnabled(e.target.checked)}
              className="lab-checkbox"
            />
            <span className="font-medium text-lab-primary">
              {isZh ? '启用云端算力权限 (compute_enabled)' : 'Enable Cloud Compute (compute_enabled)'}
            </span>
          </label>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            <label className="space-y-1">
              <span className="text-lab-secondary">{isZh ? '日限 (CU)' : 'Daily Cap'}</span>
              <input
                type="text"
                value={editDaily}
                onChange={(e) => setEditDaily(e.target.value)}
                className="lab-input tabular-nums"
              />
            </label>
            <label className="space-y-1">
              <span className="text-lab-secondary">{isZh ? '周期限 (CU)' : 'Period Cap'}</span>
              <input
                type="text"
                value={editPeriod}
                onChange={(e) => setEditPeriod(e.target.value)}
                className="lab-input tabular-nums"
              />
            </label>
            <label className="space-y-1">
              <span className="text-lab-secondary">{isZh ? '单次限 (CU)' : 'Session Cap'}</span>
              <input
                type="text"
                value={editSession}
                onChange={(e) => setEditSession(e.target.value)}
                className="lab-input tabular-nums"
              />
            </label>
          </div>

          <div className="space-y-1">
            <span className="text-lab-secondary">{isZh ? '允许显卡白名单' : 'Allowed Accelerators'}</span>
            <div className="flex flex-wrap gap-1.5">
              {ALL_GPUS.map((gpu) => {
                const active = editGpus.includes(gpu);
                return (
                  <button
                    key={gpu}
                    type="button"
                    onClick={() =>
                      setEditGpus((prev) =>
                        prev.includes(gpu) ? prev.filter((g) => g !== gpu) : [...prev, gpu]
                      )
                    }
                    className={`lab-badge cursor-pointer ${
                      active ? 'lab-badge-notice' : 'lab-badge-neutral'
                    }`}
                  >
                    {gpu}
                  </button>
                );
              })}
            </div>
          </div>

          {quotaErr && (
            <div role="alert" className="lab-alert lab-alert-danger">
              {quotaErr}
            </div>
          )}
        </form>
      </Modal>
    </div>
  );
};

export default AdminFleetView;
