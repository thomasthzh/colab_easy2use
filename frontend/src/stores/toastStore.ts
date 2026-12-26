import type { ToastMessage } from '../types';
import type { ToastStoreContract, ToastStoreState, Unsubscribe } from './contracts';

const MAX_VISIBLE_TOASTS = 3;
let toastSeq = 0;

function createToastStore(): ToastStoreContract {
  let state: ToastStoreState = {
    items: [],
    pausedByModal: false,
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
    push(toast: Omit<ToastMessage, 'id'>): string {
      const id = `toast-${++toastSeq}-${Date.now()}`;
      const existingIdx = toast.key
        ? state.items.findIndex((item) => item.key === toast.key)
        : -1;
      let nextItems: ToastMessage[];
      if (existingIdx !== -1) {
        nextItems = [...state.items];
        nextItems[existingIdx] = { ...toast, id };
      } else {
        nextItems = [...state.items, { ...toast, id }];
        while (nextItems.length > MAX_VISIBLE_TOASTS) {
          const removableIdx = nextItems.findIndex((item) => !item.persistent);
          nextItems.splice(removableIdx === -1 ? 0 : removableIdx, 1);
        }
      }
      state = { ...state, items: nextItems };
      emit();
      return id;
    },
    dismiss(id: string): void {
      const nextItems = state.items.filter((item) => item.id !== id);
      if (nextItems.length === state.items.length) return;
      state = { ...state, items: nextItems };
      emit();
    },
    clearAll(): void {
      if (state.items.length === 0) return;
      state = { ...state, items: [] };
      emit();
    },
    setModalPaused(paused: boolean): void {
      if (state.pausedByModal === paused) return;
      state = { ...state, pausedByModal: paused };
      emit();
    },
  };
}

export const toastStore = createToastStore();
