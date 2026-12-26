import { useSyncExternalStore } from 'react';
import type { ExternalStore } from './contracts';

export function useStore<T>(store: ExternalStore<T>): T {
  return useSyncExternalStore(store.subscribe, store.getSnapshot, store.getSnapshot);
}

export * from './contracts';
export { uiPrefsStore, resolveRoutePath } from './uiPrefsStore';
export { toastStore } from './toastStore';
export { viewportStore, acquireScrollLock } from './viewportStore';
export { overviewCoordinator } from './overviewCoordinator';
export { operationScope } from './operationScope';
export { experimentDraftStore } from './experimentDraftStore';
export { datasetSyncStore } from './datasetSyncStore';
