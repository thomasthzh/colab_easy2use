import { api } from '../api';
import type { OperationResponse, OperationType } from '../types';
import type {
  AuthEpochScope,
  OperationScopeContract,
  OperationScopeState,
  TrackedOperation,
  Unsubscribe,
} from './contracts';

let opLocalSeq = 0;

function createOperationScopeStore(): OperationScopeContract & {
  pollUntilTerminal(localId: string, operationId: string, opts?: { maxMs?: number }): Promise<OperationResponse | null>;
} {
  let state: OperationScopeState = {
    active: {},
    lastCompleted: null,
  };
  let currentAuthEpoch = 1;

  const listeners = new Set<() => void>();
  const emit = () => {
    for (const fn of listeners) fn();
  };

  const updateOp = (localId: string, patch: Partial<TrackedOperation>) => {
    const existing = state.active[localId];
    if (!existing) return;
    const updated: TrackedOperation = {
      ...existing,
      ...patch,
      updatedAt: Date.now(),
    };
    state = {
      ...state,
      active: {
        ...state.active,
        [localId]: updated,
      },
    };
    emit();
  };

  const store: OperationScopeContract & {
    pollUntilTerminal(localId: string, operationId: string, opts?: { maxMs?: number }): Promise<OperationResponse | null>;
  } = {
    getSnapshot: () => state,
    subscribe(listener: () => void): Unsubscribe {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    begin(params: {
      opType: OperationType;
      scope: AuthEpochScope;
      sessionId?: string | null;
      idempotencyKey: string;
    }): TrackedOperation {
      currentAuthEpoch = params.scope.authEpoch;
      const localId = `op-${++opLocalSeq}-${Date.now()}`;
      const now = Date.now();
      const entry: TrackedOperation = {
        localId,
        opType: params.opType,
        authEpoch: params.scope.authEpoch,
        instanceId: params.scope.instanceId,
        sessionId: params.sessionId ?? null,
        operationId: null,
        idempotencyKey: params.idempotencyKey,
        lifecycle: 'submitting',
        response: null,
        errorCode: null,
        errorMessage: null,
        startedAt: now,
        updatedAt: now,
      };
      state = {
        ...state,
        active: { ...state.active, [localId]: entry },
      };
      emit();
      return entry;
    },
    attachServerOperation(localId: string, response: OperationResponse): void {
      if (response.status !== 'PENDING') {
        store.resolve(localId, response);
        return;
      }
      updateOp(localId, {
        operationId: response.operation_id,
        sessionId: response.session_id ?? response.target_session_id ?? null,
        response,
        lifecycle: 'polling',
      });
    },
    markUncertain(localId: string, errorCode: string, message: string): void {
      updateOp(localId, {
        lifecycle: 'uncertain',
        errorCode,
        errorMessage: message,
      });
    },
    resolve(localId: string, response: OperationResponse): void {
      const existing = state.active[localId];
      if (!existing) return;
      const completed: TrackedOperation = {
        ...existing,
        operationId: response.operation_id || existing.operationId,
        response,
        lifecycle: 'resolved',
        updatedAt: Date.now(),
      };
      const rest = { ...state.active };
      delete rest[localId];
      state = { active: rest, lastCompleted: completed };
      emit();
    },
    fail(localId: string, errorCode: string, message: string): void {
      const existing = state.active[localId];
      if (!existing) return;
      const failed: TrackedOperation = {
        ...existing,
        lifecycle: 'failed',
        errorCode,
        errorMessage: message,
        updatedAt: Date.now(),
      };
      const rest = { ...state.active };
      delete rest[localId];
      state = { active: rest, lastCompleted: failed };
      emit();
    },
    clearForAuthTransition(nextAuthEpoch: number): void {
      currentAuthEpoch = nextAuthEpoch;
      state = { active: {}, lastCompleted: null };
      emit();
    },
    async pollUntilTerminal(
      localId: string,
      operationId: string,
      opts = {}
    ): Promise<OperationResponse | null> {
      const maxMs = opts.maxMs ?? 30_000;
      const started = Date.now();
      const delays = [500, 1000, 1500, 2000, 3000];
      let attempt = 0;

      while (Date.now() - started < maxMs) {
        const entry = state.active[localId];
        if (!entry || entry.authEpoch !== currentAuthEpoch) return null;
        try {
          const op = await api.getOperation(operationId);
          if (op.status !== 'PENDING') {
            store.resolve(localId, op);
            return op;
          }
          store.attachServerOperation(localId, op);
        } catch {
          // keep polling until bounded deadline
        }
        const waitMs = delays[Math.min(attempt, delays.length - 1)] ?? 3000;
        attempt += 1;
        await new Promise((r) => window.setTimeout(r, waitMs));
      }
      return state.active[localId]?.response ?? null;
    },
  };

  return store;
}

export const operationScope = createOperationScopeStore();
