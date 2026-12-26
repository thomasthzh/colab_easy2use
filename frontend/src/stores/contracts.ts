/**
 * Frozen Wave 0 Store & Coordinator Contracts (Blueprint Sections 3.4, 5.5, 6.1, 6.2).
 * All state stores implement React 19 native useSyncExternalStore compatibility
 * (zero Redux / Zustand / React Router dependencies).
 */

import type {
  AcceleratorId,
  DatasetItem,
  EventLogItem,
  ExperimentSpec,
  Lang,
  LogoutState,
  OperationResponse,
  OperationType,
  OverviewState,
  RecipeCompileResponse,
  RoutePath,
  ThemeMode,
  ToastMessage,
} from '../types';

export type Unsubscribe = () => void;

export interface ExternalStore<T> {
  getSnapshot(): T;
  subscribe(listener: () => void): Unsubscribe;
}

export interface AuthEpochScope {
  authEpoch: number;
  instanceId: string | null;
  principalId: string | null;
}

/* =========================================================================
 * 1. Overview Coordinator Store (Single-Flight + Dirty Bit + Stale Guard)
 * ========================================================================= */

export type SseConnectionState =
  | 'connecting'
  | 'live'
  | 'suspect'
  | 'reconnecting'
  | 'polling';

export interface OverviewStoreState {
  overview: OverviewState;
  lastSuccessfulSyncAt: number | null;
  /** >10s without fresh sync marks telemetry stale. */
  isStale: boolean;
  /** >30s without fresh sync locks new paid starts (NEVER disables stop/emergency). */
  paidStartLockedByStaleness: boolean;
  sseStatus: SseConnectionState;
  lastSseFrameAt: number | null;
  eventWatermark: number;
  authEpoch: number;
  logoutState: LogoutState;
}

export interface OverviewCoordinatorContract extends ExternalStore<OverviewStoreState> {
  refresh(opts?: { force?: boolean; silent?: boolean }): Promise<OverviewState | null>;
  applyEvent(event: EventLogItem): void;
  markSseHeartbeat(serverWatermark?: number | null): { resyncNeeded: boolean };
  setSseStatus(status: SseConnectionState): void;
  setLogoutState(state: LogoutState): void;
  resetForAuthTransition(nextEpoch: number): void;
}

/* =========================================================================
 * 2. Operation Scope Store (202 Async Operations & Idempotency-Key Preservation)
 * ========================================================================= */

export type OperationLifecycleState =
  | 'idle'
  | 'submitting'
  | 'polling'
  | 'uncertain'
  | 'resolved'
  | 'failed';

export interface TrackedOperation {
  localId: string;
  opType: OperationType;
  authEpoch: number;
  instanceId: string | null;
  sessionId: string | null;
  operationId: string | null;
  /** Preserved across 502/504 ambiguity; NEVER rotated while outcome is UNCERTAIN. */
  idempotencyKey: string;
  lifecycle: OperationLifecycleState;
  response: OperationResponse | null;
  errorCode: string | null;
  errorMessage: string | null;
  startedAt: number;
  updatedAt: number;
}

export interface OperationScopeState {
  active: Record<string, TrackedOperation>;
  lastCompleted: TrackedOperation | null;
}

export interface OperationScopeContract extends ExternalStore<OperationScopeState> {
  begin(params: {
    opType: OperationType;
    scope: AuthEpochScope;
    sessionId?: string | null;
    idempotencyKey: string;
  }): TrackedOperation;
  attachServerOperation(localId: string, response: OperationResponse): void;
  markUncertain(localId: string, errorCode: string, message: string): void;
  resolve(localId: string, response: OperationResponse): void;
  fail(localId: string, errorCode: string, message: string): void;
  clearForAuthTransition(nextAuthEpoch: number): void;
}

/* =========================================================================
 * 3. Experiment Draft Store (0-CU LearnView -> Compile -> Queue/Tools Bridge)
 * ========================================================================= */

export type DraftCompileStatus = 'idle' | 'compiling' | 'ready' | 'error';

export interface CompileTicket {
  authEpoch: number;
  draftRevision: number;
  requestId: number;
}

export interface ExperimentDraftState {
  spec: ExperimentSpec | null;
  compiled: RecipeCompileResponse | null;
  /** Preserves user's tool intent when no RUNNING GPU is active yet (ToolsView -> StartModal). */
  pendingToolId: string | null;
  compileStatus: DraftCompileStatus;
  compileError: string | null;
  draftRevision: number;
  activeTicket: CompileTicket | null;
  updatedAt: number | null;
}

export interface ExperimentDraftStoreContract extends ExternalStore<ExperimentDraftState> {
  setDraft(spec: ExperimentSpec): number;
  patchDraft(partial: Partial<ExperimentSpec>): number;
  beginCompile(authEpoch: number): CompileTicket;
  commitCompileSuccess(ticket: CompileTicket, result: RecipeCompileResponse): boolean;
  commitCompileError(ticket: CompileTicket, error: string): boolean;
  setCompileStatus(status: DraftCompileStatus, error?: string | null): void;
  setCompiled(result: RecipeCompileResponse | null): void;
  setPendingTool(recipeId: string | null): void;
  clearDraft(): void;
  clearDraftIfRevisionMatches(expectedRevision: number): boolean;
}

/* =========================================================================
 * 4. Dataset Sync Store (Replaces DOM querySelector('[data-testid=...]'))
 * ========================================================================= */

export interface DatasetEditorDraft {
  contentText: string;
  cleanText: string;
  format: 'alpaca' | 'sharegpt' | 'jsonl';
  name: string;
  editId: string | null;
  revision: number;
  serverSha: string | null;
  inputRevision: number;
}

export interface DatasetSyncState {
  scope: AuthEpochScope;
  items: DatasetItem[];
  selectedDatasetId: string | null;
  selectedDatasetSha256: string | null;
  hasUnsavedChanges: boolean;
  loading: boolean;
  error: string | null;
  version: number;
  editorDraft: DatasetEditorDraft | null;
}

export interface DatasetSyncStoreContract extends ExternalStore<DatasetSyncState> {
  setItems(items: DatasetItem[], scope: AuthEpochScope): void;
  setLoading(loading: boolean): void;
  setError(error: string | null): void;
  selectDataset(id: string | null, sha256?: string | null): void;
  setUnsavedChanges(dirty: boolean): void;
  setEditorDraft(draft: DatasetEditorDraft | null): void;
  patchEditorDraft(patch: Partial<DatasetEditorDraft>, bumpInputRevision?: boolean): number;
  commitEditorSaveIfRevisionMatches(expectedInputRevision: number, saved: { id: string; revision: number; sha256: string | null; savedText: string }): boolean;
  invalidate(): void;
  resetForAuthTransition(scope: AuthEpochScope): void;
}

/* =========================================================================
 * 5. UI Preferences, Navigation & Toast Stores
 * ========================================================================= */

export interface UiPrefsState {
  theme: ThemeMode;
  lang: Lang;
  route: RoutePath;
  sidebarCollapsed: boolean;
  terminalOpen: boolean;
  paletteOpen: boolean;
  selectedAccelerator: AcceleratorId;
}

export interface UiPrefsStoreContract extends ExternalStore<UiPrefsState> {
  setTheme(theme: ThemeMode): void;
  setLang(lang: Lang): void;
  setRoute(route: RoutePath): void;
  setSidebarCollapsed(collapsed: boolean): void;
  setTerminalOpen(open: boolean): void;
  setPaletteOpen(open: boolean): void;
  setSelectedAccelerator(acc: AcceleratorId): void;
}

export interface ToastStoreState {
  items: ToastMessage[];
  /** Non-blocking toasts pause while a modal (z-modal: 50 > z-toast: 45) is open. */
  pausedByModal: boolean;
}

export interface ToastStoreContract extends ExternalStore<ToastStoreState> {
  push(toast: Omit<ToastMessage, 'id'>): string;
  dismiss(id: string): void;
  clearAll(): void;
  setModalPaused(paused: boolean): void;
}

/* =========================================================================
 * 6. Viewport & Canvas Visualization Shared Contracts (w3 <-> w4)
 * ========================================================================= */

export interface VisualViewportMetrics {
  width: number;
  height: number;
  offsetTop: number;
  keyboardInset: number;
  isShortViewport: boolean;
  isMobile: boolean;
}

export interface VizPalette {
  theme: ThemeMode;
  bgCanvas: string;
  bgSurface: string;
  bgElevated: string;
  bgSubtle: string;
  borderDefault: string;
  borderControl: string;
  textPrimary: string;
  textSecondary: string;
  textMuted: string;
  accentPrimary: string;
  sigSim: string;
  sigLive: string;
  sigActive: string;
  sigNotice: string;
  sigWarn: string;
  sigDanger: string;
  viz: readonly [string, string, string, string, string];
  heat: readonly [string, string, string, string, string];
  divNeg: string;
  divZero: string;
  divPos: string;
}
