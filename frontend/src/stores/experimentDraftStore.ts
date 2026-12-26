import type { ExperimentSpec, RecipeCompileResponse } from '../types';
import type {
  CompileTicket,
  DraftCompileStatus,
  ExperimentDraftState,
  ExperimentDraftStoreContract,
  Unsubscribe,
} from './contracts';

function createExperimentDraftStore(): ExperimentDraftStoreContract {
  let reqSeq = 0;
  let state: ExperimentDraftState = {
    spec: null,
    compiled: null,
    pendingToolId: null,
    compileStatus: 'idle',
    compileError: null,
    draftRevision: 0,
    activeTicket: null,
    updatedAt: null,
  };

  const listeners = new Set<() => void>();
  const emit = () => {
    for (const fn of listeners) fn();
  };

  const isTicketCurrent = (t: CompileTicket): boolean =>
    Boolean(
      state.activeTicket &&
        state.activeTicket.requestId === t.requestId &&
        state.activeTicket.authEpoch === t.authEpoch &&
        state.draftRevision === t.draftRevision
    );

  return {
    getSnapshot: () => state,
    subscribe(listener: () => void): Unsubscribe {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    setDraft(spec: ExperimentSpec): number {
      const nextRev = state.draftRevision + 1;
      state = {
        ...state,
        spec,
        compiled: null,
        compileStatus: 'idle',
        compileError: null,
        draftRevision: nextRev,
        activeTicket: null,
        updatedAt: Date.now(),
      };
      emit();
      return nextRev;
    },
    patchDraft(partial: Partial<ExperimentSpec>): number {
      const base: ExperimentSpec = state.spec ?? {
        model_id: 'Qwen/Qwen2.5-7B-Instruct',
        task_type: 'lora_finetune',
      };
      const nextRev = state.draftRevision + 1;
      state = {
        ...state,
        spec: { ...base, ...partial },
        compiled: null,
        compileStatus: 'idle',
        compileError: null,
        draftRevision: nextRev,
        activeTicket: null,
        updatedAt: Date.now(),
      };
      emit();
      return nextRev;
    },
    beginCompile(authEpoch: number): CompileTicket {
      const ticket: CompileTicket = {
        authEpoch,
        draftRevision: state.draftRevision,
        requestId: ++reqSeq,
      };
      state = {
        ...state,
        compileStatus: 'compiling',
        compileError: null,
        activeTicket: ticket,
      };
      emit();
      return ticket;
    },
    commitCompileSuccess(ticket: CompileTicket, compiled: RecipeCompileResponse): boolean {
      if (!isTicketCurrent(ticket)) return false;
      state = {
        ...state,
        compiled,
        spec: compiled.spec ?? state.spec,
        compileStatus: 'ready',
        compileError: null,
        activeTicket: null,
        updatedAt: Date.now(),
      };
      emit();
      return true;
    },
    commitCompileError(ticket: CompileTicket, error: string): boolean {
      if (!isTicketCurrent(ticket)) return false;
      state = {
        ...state,
        compileStatus: 'error',
        compileError: error,
        activeTicket: null,
      };
      emit();
      return true;
    },
    setCompileStatus(compileStatus: DraftCompileStatus, compileError: string | null = null): void {
      state = { ...state, compileStatus, compileError };
      emit();
    },
    setCompiled(compiled: RecipeCompileResponse | null): void {
      state = {
        ...state,
        compiled,
        spec: compiled?.spec ?? state.spec,
        compileStatus: compiled ? 'ready' : 'idle',
        compileError: null,
        activeTicket: null,
        updatedAt: Date.now(),
      };
      emit();
    },
    setPendingTool(pendingToolId: string | null): void {
      if (state.pendingToolId === pendingToolId) return;
      state = { ...state, pendingToolId };
      emit();
    },
    clearDraft(): void {
      state = {
        spec: null,
        compiled: null,
        pendingToolId: null,
        compileStatus: 'idle',
        compileError: null,
        draftRevision: state.draftRevision + 1,
        activeTicket: null,
        updatedAt: null,
      };
      emit();
    },
    clearDraftIfRevisionMatches(expectedRevision: number): boolean {
      if (state.draftRevision !== expectedRevision) return false;
      state = {
        spec: null,
        compiled: null,
        pendingToolId: null,
        compileStatus: 'idle',
        compileError: null,
        draftRevision: state.draftRevision + 1,
        activeTicket: null,
        updatedAt: null,
      };
      emit();
      return true;
    },
  };
}

export const experimentDraftStore = createExperimentDraftStore();
