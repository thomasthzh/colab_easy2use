import { api, ApiClientError, generateIdempotencyKey, isVerifiedStoppedOperation } from '../api';
import type { I18nKey } from '../i18n';
import { operationScope, overviewCoordinator, toastStore } from '../stores';
import type { Lang, OperationResponse, SessionRecord } from '../types';

type TranslateFn = (key: I18nKey, params?: Record<string, string | number>) => string;

export type SessionActionStatus = 'verified' | 'pending' | 'uncertain' | 'failed';

export interface SessionActionOutcome {
  ok: boolean;
  status: SessionActionStatus;
  uncertain: boolean;
}

function isAmbiguousTransportError(err: unknown): boolean {
  if (err instanceof ApiClientError) {
    return (
      err.status === 408 ||
      err.status === 502 ||
      err.status === 504 ||
      err.code === 'timeout_error' ||
      err.ambiguousAllocation === true
    );
  }
  return err instanceof TypeError;
}

function pushStopOperationToast(op: OperationResponse, lang: Lang, t: TranslateFn): void {
  if (isVerifiedStoppedOperation(op)) {
    toastStore.push({ level: 'success', title: t('cockpit.operationVerifiedStopped') });
    return;
  }
  if (op.status === 'PENDING') {
    toastStore.push({ level: 'info', persistent: true, title: t('cockpit.operationPending') });
    return;
  }
  if (op.status === 'FAILED') {
    toastStore.push({
      level: 'error',
      persistent: true,
      title: lang === 'zh' ? '停机核验失败，计费可能继续' : 'Stop verification failed; billing may continue',
      detail: op.error_code ?? undefined,
    });
    return;
  }
  toastStore.push({
    level: 'warn',
    persistent: true,
    title: t('cockpit.operationCleanupPending'),
    detail:
      op.cleanup_pending_count === null
        ? lang === 'zh'
          ? '待清理实例数量未明，请稍后核查'
          : 'Cleanup count unknown; verify status'
        : undefined,
  });
}

export async function runStopSessionAction(params: {
  session: SessionRecord;
  authEpoch: number;
  instanceId: string | null;
  principalId: string;
  expectedGeneration?: number | null;
  idempotencyKey?: string;
  lang: Lang;
  t: TranslateFn;
}): Promise<SessionActionOutcome> {
  const { session, authEpoch, instanceId, principalId, expectedGeneration, lang, t } = params;
  const idempotencyKey = params.idempotencyKey ?? generateIdempotencyKey('stop');
  const tracked = operationScope.begin({
    opType: 'stop',
    scope: { authEpoch, instanceId, principalId },
    sessionId: session.id,
    idempotencyKey,
  });
  try {
    const res = await api.stopGpu(session.id, {
      expectedGeneration: expectedGeneration ?? overviewCoordinator.getSnapshot().overview.tunnel.generation ?? null,
      idempotencyKey,
    });
    if (res.operation) {
      operationScope.attachServerOperation(tracked.localId, res.operation);
      pushStopOperationToast(res.operation, lang, t);
      if (res.operation.status === 'PENDING' && res.operation.operation_id) {
        void operationScope.pollUntilTerminal(tracked.localId, res.operation.operation_id).then((finalOp) => {
          if (finalOp) pushStopOperationToast(finalOp, lang, t);
          void overviewCoordinator.refresh({ force: true });
        });
      }
      await overviewCoordinator.refresh({ force: true });
      const verified = isVerifiedStoppedOperation(res.operation);
      return { ok: true, status: verified ? 'verified' : 'pending', uncertain: false };
    }
    operationScope.markUncertain(tracked.localId, 'missing_operation', 'Missing stop operation status');
    toastStore.push({
      level: 'warn',
      persistent: true,
      title: t('cockpit.operationCleanupPending'),
    });
    await overviewCoordinator.refresh({ force: true });
    return { ok: false, status: 'uncertain', uncertain: true };
  } catch (err) {
    const code = err instanceof ApiClientError ? err.code : 'stop_failed';
    const msg = err instanceof ApiClientError ? err.message : undefined;
    if (isAmbiguousTransportError(err)) {
      operationScope.markUncertain(tracked.localId, code, msg ?? 'Stop outcome uncertain');
      toastStore.push({
        level: 'warn',
        persistent: true,
        title: t('err.operation_uncertain'),
        detail: msg,
      });
      void overviewCoordinator.refresh({ force: true });
      return { ok: false, status: 'uncertain', uncertain: true };
    }
    operationScope.fail(tracked.localId, code, msg ?? 'Stop failed');
    toastStore.push({
      level: 'error',
      persistent: true,
      title: lang === 'zh' ? '停止实例失败' : 'Stop failed',
      detail: msg,
    });
    return { ok: false, status: 'failed', uncertain: false };
  }
}

export async function runEmergencyStopAllAction(params: {
  idempotencyKey?: string;
  lang: Lang;
  t: TranslateFn;
}): Promise<SessionActionOutcome> {
  const { lang, t } = params;
  const ov = overviewCoordinator.getSnapshot();
  const idempotencyKey = params.idempotencyKey ?? generateIdempotencyKey('stop-all');
  const tracked = operationScope.begin({
    opType: 'stop_all',
    scope: {
      authEpoch: ov.authEpoch,
      instanceId: ov.overview.instance_id,
      principalId: ov.overview.user.id,
    },
    idempotencyKey,
  });
  try {
    const res = await api.stopAllGpus(idempotencyKey);
    const op: OperationResponse = {
      operation_id: res.operation_id ?? '',
      op_type: 'stop_all',
      status:
        res.status ??
        (res.cleanup_pending_count === 0 &&
        res.all_confirmed_stopped === true &&
        res.billing_may_continue === false
          ? 'VERIFIED_STOPPED'
          : 'CLEANUP_PENDING'),
      access_revoked: false,
      all_confirmed_stopped: res.all_confirmed_stopped === true,
      billing_may_continue: res.billing_may_continue !== false,
      cleanup_pending_count: res.cleanup_pending_count,
    };
    operationScope.attachServerOperation(tracked.localId, op);
    pushStopOperationToast(op, lang, t);
    if (op.status === 'PENDING' && op.operation_id) {
      void operationScope.pollUntilTerminal(tracked.localId, op.operation_id).then((finalOp) => {
        if (finalOp) pushStopOperationToast(finalOp, lang, t);
        void overviewCoordinator.refresh({ force: true });
      });
    }
    await overviewCoordinator.refresh({ force: true });
    const verified = isVerifiedStoppedOperation(op);
    return { ok: true, status: verified ? 'verified' : 'pending', uncertain: false };
  } catch (err) {
    const code = err instanceof ApiClientError ? err.code : 'stop_all_failed';
    const msg = err instanceof ApiClientError ? err.message : undefined;
    if (isAmbiguousTransportError(err)) {
      operationScope.markUncertain(tracked.localId, code, msg ?? 'Emergency stop outcome uncertain');
      toastStore.push({
        level: 'warn',
        persistent: true,
        title: t('err.operation_uncertain'),
        detail: msg,
      });
      void overviewCoordinator.refresh({ force: true });
      return { ok: false, status: 'uncertain', uncertain: true };
    }
    operationScope.fail(tracked.localId, code, msg ?? 'Emergency stop failed');
    toastStore.push({
      level: 'error',
      persistent: true,
      title: lang === 'zh' ? '紧急全停失败' : 'Emergency stop failed',
      detail: msg,
    });
    return { ok: false, status: 'failed', uncertain: false };
  }
}

export async function runClearEmergencyLockAction(params: {
  expectedLockRevision: number;
  lang: Lang;
}): Promise<boolean> {
  const { expectedLockRevision, lang } = params;
  try {
    await api.clearEmergencyLock(expectedLockRevision);
    await overviewCoordinator.refresh({ force: true });
    toastStore.push({
      level: 'success',
      title:
        lang === 'zh'
          ? '紧急全停锁已解除，允许恢复新算力启动'
          : 'Emergency Stop-All lock cleared; compute launches unlocked',
    });
    return true;
  } catch (err) {
    const msg = err instanceof ApiClientError ? err.message : undefined;
    toastStore.push({
      level: 'error',
      persistent: true,
      title:
        lang === 'zh'
          ? '解除紧急全停锁失败'
          : 'Failed to clear Emergency Stop-All lock',
      detail: msg,
    });
    await overviewCoordinator.refresh({ force: true });
    return false;
  }
}
