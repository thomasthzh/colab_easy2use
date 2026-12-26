import type { DatasetItem } from '../types';
import type {
  AuthEpochScope,
  DatasetEditorDraft,
  DatasetSyncState,
  DatasetSyncStoreContract,
  Unsubscribe,
} from './contracts';

function createDatasetSyncStore(): DatasetSyncStoreContract {
  let state: DatasetSyncState = {
    scope: { authEpoch: 1, instanceId: null, principalId: null },
    items: [],
    selectedDatasetId: null,
    selectedDatasetSha256: null,
    hasUnsavedChanges: false,
    loading: false,
    error: null,
    version: 0,
    editorDraft: null,
  };

  const listeners = new Set<() => void>();
  const emit = () => {
    for (const fn of listeners) fn();
  };

  return {
    getSnapshot: () => state,
    subscribe(listener: () => void): Unsubscribe {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    setItems(items: DatasetItem[], scope: AuthEpochScope): void {
      if (scope.authEpoch !== state.scope.authEpoch) return;
      state = {
        ...state,
        scope,
        items,
        loading: false,
        error: null,
        version: state.version + 1,
      };
      emit();
    },
    setLoading(loading: boolean): void {
      if (state.loading === loading) return;
      state = { ...state, loading };
      emit();
    },
    setError(error: string | null): void {
      state = { ...state, error, loading: false };
      emit();
    },
    selectDataset(selectedDatasetId: string | null, selectedDatasetSha256: string | null = null): void {
      state = {
        ...state,
        selectedDatasetId,
        selectedDatasetSha256,
      };
      emit();
    },
    setUnsavedChanges(hasUnsavedChanges: boolean): void {
      if (state.hasUnsavedChanges === hasUnsavedChanges) return;
      state = { ...state, hasUnsavedChanges };
      emit();
    },
    setEditorDraft(editorDraft: DatasetEditorDraft | null): void {
      state = {
        ...state,
        editorDraft,
        hasUnsavedChanges: Boolean(editorDraft && editorDraft.contentText !== editorDraft.cleanText),
      };
      emit();
    },
    patchEditorDraft(patch: Partial<DatasetEditorDraft>, bumpInputRevision = false): number {
      const cur = state.editorDraft;
      if (!cur) return 0;
      const nextRev = bumpInputRevision ? cur.inputRevision + 1 : cur.inputRevision;
      const next: DatasetEditorDraft = { ...cur, ...patch, inputRevision: nextRev };
      state = {
        ...state,
        editorDraft: next,
        hasUnsavedChanges: next.contentText !== next.cleanText,
      };
      emit();
      return nextRev;
    },
    commitEditorSaveIfRevisionMatches(
      expectedInputRevision: number,
      saved: { id: string; revision: number; sha256: string | null; savedText: string }
    ): boolean {
      const cur = state.editorDraft;
      if (!cur || cur.inputRevision !== expectedInputRevision) return false;
      const next: DatasetEditorDraft = {
        ...cur,
        editId: saved.id,
        revision: saved.revision,
        serverSha: saved.sha256,
        cleanText: saved.savedText,
      };
      state = {
        ...state,
        editorDraft: next,
        hasUnsavedChanges: next.contentText !== next.cleanText,
      };
      emit();
      return true;
    },
    invalidate(): void {
      state = { ...state, version: state.version + 1 };
      emit();
    },
    resetForAuthTransition(scope: AuthEpochScope): void {
      state = {
        scope,
        items: [],
        selectedDatasetId: null,
        selectedDatasetSha256: null,
        hasUnsavedChanges: false,
        loading: false,
        error: null,
        version: state.version + 1,
        editorDraft: null,
      };
      emit();
    },
  };
}

export const datasetSyncStore = createDatasetSyncStore();
