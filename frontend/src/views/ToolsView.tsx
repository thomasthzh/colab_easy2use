import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  ExternalLink,
  FileText,
  Loader2,
  Play,
  Rocket,
  Search,
  Star,
} from 'lucide-react';
import { api } from '../api';
import { Modal } from '../components/Modal';
import type { TranslationDict } from '../i18n';
import {
  CANONICAL_GPUS,
  CANONICAL_RECIPES,
  computeVramFitForValues,
  formatCu,
  getGpuSpec,
} from '../math';
import type {
  AcceleratorId,
  Lang,
  OverviewState,
  RecipeItem,
  SessionRecord,
  VramFitStatus,
} from '../types';

interface ToolsViewProps {
  state: OverviewState;
  lang: Lang;
  t: TranslationDict;
  selectedGpu: AcceleratorId;
  onSelectGpu: (gpu: AcceleratorId) => void;
  onRequestStartGpu: (gpu: AcceleratorId, opts?: { minVramGb?: number }) => void;
  quickDeployRecipeId: string | null;
  onClearQuickDeploy: () => void;
  onRecipeLaunched: (recipeId: string) => void;
  onNotifyError: (title: string, detail?: string) => void;
}

type CategoryFilter = 'all' | 'finetune' | 'inference' | 'media' | 'ops';

export const ToolsView: React.FC<ToolsViewProps> = ({
  state,
  lang,
  t,
  selectedGpu,
  onSelectGpu,
  onRequestStartGpu,
  quickDeployRecipeId,
  onClearQuickDeploy,
  onRecipeLaunched,
  onNotifyError,
}) => {
  // Require RUNNING managed session (STARTING does NOT qualify for tool deployment!)
  const boundRunningSession = useMemo<SessionRecord | null>(() => {
    if (
      state.active_session &&
      state.active_session.status.toUpperCase() === 'RUNNING' &&
      !state.active_session.external_unmanaged
    ) {
      return state.active_session;
    }
    const fallbackRunning = state.sessions.find(
      (s) => s.status.toUpperCase() === 'RUNNING' && !s.external_unmanaged
    );
    return fallbackRunning ?? null;
  }, [state.active_session, state.sessions]);

  const activeGpuId =
    (boundRunningSession?.accelerator?.toUpperCase() as AcceleratorId | undefined) ?? selectedGpu;

  const [targetGpu, setTargetGpu] = useState<AcceleratorId>(activeGpuId);
  const [recipes, setRecipes] = useState<RecipeItem[]>(
    state.recipes.length > 0 ? state.recipes : CANONICAL_RECIPES
  );
  const [category, setCategory] = useState<CategoryFilter>('all');
  const [query, setQuery] = useState('');

  // Deploy modal state (freezes bound RUNNING session_id on open; retains open on HTTP 202 ok:false!)
  const [deployRecipeId, setDeployRecipeId] = useState<string | null>(null);
  const [frozenDeploySession, setFrozenDeploySession] = useState<SessionRecord | null>(null);
  const [submittingDeploy, setSubmittingDeploy] = useState(false);
  const [deployError, setDeployError] = useState<string | null>(null);

  // Quick logs modal state
  const [logModalRecipe, setLogModalRecipe] = useState<RecipeItem | null>(null);
  const [logContent, setLogContent] = useState<string>('');
  const [logLoading, setLogLoading] = useState(false);

  useEffect(() => {
    if (state.recipes.length > 0) {
      setRecipes(state.recipes);
    }
  }, [state.recipes]);

  const fetchLatestRecipes = useCallback(
    async (signal?: AbortSignal) => {
      const spec = getGpuSpec(targetGpu);
      try {
        const items = await api.getRecipes(targetGpu, spec.vram_gb, signal);
        if (items.length > 0) {
          setRecipes(items);
        }
      } catch {
        // Keep synchronized state.recipes cleanly
      }
    },
    [targetGpu]
  );

  useEffect(() => {
    const ctrl = new AbortController();
    void fetchLatestRecipes(ctrl.signal);
    return () => ctrl.abort();
  }, [fetchLatestRecipes, boundRunningSession?.id, boundRunningSession?.status]);

  const anyDeploying = useMemo(
    () => recipes.some((r) => r.status === 'deploying') || deployRecipeId !== null,
    [recipes, deployRecipeId]
  );

  useEffect(() => {
    if (!anyDeploying) return;
    const timer = window.setInterval(() => {
      void fetchLatestRecipes();
    }, 1000);
    return () => window.clearInterval(timer);
  }, [anyDeploying, fetchLatestRecipes]);

  const previewGpuSpec = getGpuSpec(targetGpu);

  const enrichedRecipes = useMemo(() => {
    return recipes.map((item) => {
      const fitInfo = computeVramFitForValues(
        item.min_vram_gb,
        item.recommended_vram_gb,
        item.requires_gpu,
        previewGpuSpec.vram_gb
      );
      return {
        ...item,
        vram_fit: fitInfo.fit,
        vram_reason_zh: fitInfo.reason_zh,
        vram_reason_en: fitInfo.reason_en,
      };
    });
  }, [recipes, previewGpuSpec.vram_gb]);

  const deployTarget = useMemo(
    () => (deployRecipeId ? enrichedRecipes.find((r) => r.id === deployRecipeId) ?? null : null),
    [deployRecipeId, enrichedRecipes]
  );

  const openDeployModal = useCallback(
    (recipeId: string) => {
      setDeployError(null);
      setFrozenDeploySession(boundRunningSession);
      setDeployRecipeId(recipeId);
    },
    [boundRunningSession]
  );

  const closeDeployModal = useCallback(() => {
    setDeployError(null);
    setDeployRecipeId(null);
    setFrozenDeploySession(null);
  }, []);

  useEffect(() => {
    if (!quickDeployRecipeId) return;
    const found = enrichedRecipes.find((r) => r.id === quickDeployRecipeId);
    if (found) {
      openDeployModal(found.id);
    }
    onClearQuickDeploy();
  }, [quickDeployRecipeId, enrichedRecipes, onClearQuickDeploy, openDeployModal]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const categoryAliases: Record<Exclude<CategoryFilter, 'all'>, string[]> = {
      finetune: ['finetune', 'training'],
      inference: ['inference'],
      media: ['media', 'generation'],
      ops: ['ops', 'notebook', 'learning', 'utility', 'monitoring'],
    };
    return enrichedRecipes.filter((item) => {
      const cat = item.category.toLowerCase();
      if (category !== 'all' && !categoryAliases[category].includes(cat)) {
        return false;
      }
      if (!q) return true;
      return (
        item.name.toLowerCase().includes(q) ||
        item.description_zh.toLowerCase().includes(q) ||
        item.description_en.toLowerCase().includes(q) ||
        item.proxy_path.toLowerCase().includes(q)
      );
    });
  }, [enrichedRecipes, category, query]);

  const renderFitBadge = (fit: VramFitStatus) => {
    if (fit === 'fits') {
      return (
        <span className="badge-emerald text-xs font-semibold px-2.5 py-0.5 rounded-full">
          {t.fitFits}
        </span>
      );
    }
    if (fit === 'tight') {
      return (
        <span className="badge-amber text-xs font-semibold px-2.5 py-0.5 rounded-full">
          {t.fitTight}
        </span>
      );
    }
    if (fit === 'insufficient') {
      return (
        <span className="badge-rose text-xs font-semibold px-2.5 py-0.5 rounded-full">
          {t.fitInsufficient}
        </span>
      );
    }
    return (
      <span className="lab-elevated text-lab-secondary text-xs font-semibold px-2.5 py-0.5 rounded-full">
        {t.fitUnknown}
      </span>
    );
  };

  // P1-4: Verify frozen RUNNING session_id has not drifted or stopped since modal opened!
  const modalSession = frozenDeploySession ?? boundRunningSession;
  const sessionChangedDuringConfirm = Boolean(
    deployTarget?.requires_gpu &&
      frozenDeploySession !== null &&
      (!boundRunningSession ||
        boundRunningSession.id !== frozenDeploySession.id ||
        boundRunningSession.status.toUpperCase() !== 'RUNNING' ||
        boundRunningSession.external_unmanaged)
  );

  const handleConfirmDeploy = async () => {
    if (!deployTarget || submittingDeploy) return;
    if (deployTarget.requires_gpu) {
      if (!frozenDeploySession || !boundRunningSession) {
        setDeployError(t.deployNoActiveGpuWarn);
        return;
      }
      if (sessionChangedDuringConfirm || boundRunningSession.id !== frozenDeploySession.id) {
        setDeployError(t.deploySessionChangedErr);
        return;
      }
    }

    setSubmittingDeploy(true);
    setDeployError(null);
    try {
      const targetSessionName = frozenDeploySession?.name ?? 'main';
      const targetSessionId = deployTarget.requires_gpu ? (frozenDeploySession?.id ?? null) : null;
      const res = await api.launchRecipe(deployTarget.id, targetSessionName, targetSessionId);
      if (!res.ok) {
        const errMsg = res.error || t.toolStatusError;
        setDeployError(errMsg);
        setRecipes((prev) =>
          prev.map((item) =>
            item.id === deployTarget.id
              ? { ...item, status: res.status || 'idle', error: errMsg }
              : item
          )
        );
        onNotifyError(deployTarget.name, errMsg);
        return;
      }

      setRecipes((prev) =>
        prev.map((item) =>
          item.id === deployTarget.id
            ? {
                ...item,
                status: res.status || 'deploying',
                stage: res.status || 'deploying',
                error: null,
              }
            : item
        )
      );
      onRecipeLaunched(deployTarget.id);
      await fetchLatestRecipes();
      closeDeployModal();
    } catch (err) {
      const msg = err instanceof Error ? err.message : t.toolStatusError;
      setDeployError(msg);
      onNotifyError(deployTarget.name, msg);
    } finally {
      setSubmittingDeploy(false);
    }
  };

  const handleOpenLogs = async (recipe: RecipeItem) => {
    setLogModalRecipe(recipe);
    setLogLoading(true);
    setLogContent('...');
    try {
      const presetMap: Record<string, 'llama-log' | 'comfy-log' | 'webui-log'> = {
        llama: 'llama-log',
        comfy: 'comfy-log',
        webui: 'webui-log',
      };
      const preset = presetMap[recipe.id];
      if (preset && boundRunningSession) {
        const res = await api.execPreset(preset, boundRunningSession.name);
        setLogContent(res.output || `[${recipe.id}] Awaiting service output.`);
      } else {
        const matching = state.logs
          .filter((l) => l.entity_id === recipe.id || l.message.toLowerCase().includes(recipe.id))
          .map((l) => `[${l.level.toUpperCase()}] ${l.message}`)
          .join('\n');
        setLogContent(
          matching ||
            recipe.stage_message ||
            recipe.error ||
            `[${recipe.name}] Route ${recipe.proxy_path} (${recipe.status}).`
        );
      }
    } catch (err) {
      setLogContent(err instanceof Error ? err.message : 'Unable to fetch logs.');
    } finally {
      setLogLoading(false);
    }
  };

  // Single frozen RUNNING session drives confirmation hardware, VRAM fit, hourly rate, and dispatch!
  const boundGpuSpec = modalSession ? getGpuSpec(modalSession.accelerator) : previewGpuSpec;
  const boundRate = modalSession ? modalSession.rate_per_hour : previewGpuSpec.rate_per_hour;
  const boundFit = deployTarget
    ? computeVramFitForValues(
        deployTarget.min_vram_gb,
        deployTarget.recommended_vram_gb,
        deployTarget.requires_gpu,
        modalSession ? boundGpuSpec.vram_gb : null
      ).fit
    : 'unknown';

  const requiresGpuButNoRunning = Boolean(
    deployTarget?.requires_gpu && !frozenDeploySession && !boundRunningSession
  );
  const previewDiffersFromBound = Boolean(
    deployTarget?.requires_gpu &&
      modalSession &&
      modalSession.accelerator.toUpperCase() !== targetGpu
  );

  const completedStagesFor = (item: RecipeItem | null): number => {
    if (!item) return 0;
    if (item.status === 'ready' || item.status === 'running' || item.progress_pct >= 100) return 4;
    if (item.progress_pct >= 70) return 3;
    if (item.progress_pct >= 35) return 2;
    if (item.status === 'deploying' || item.progress_pct > 0) return 1;
    return 0;
  };

  return (
    <div className="space-y-6" data-testid="tools-view">
      {/* Header & Pre-flight Preview GPU Selector */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <h1 className="text-xl sm:text-2xl font-bold text-lab-primary">{t.toolsTitle}</h1>
          <p className="text-xs sm:text-sm text-lab-secondary mt-1">{t.toolsDesc}</p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <Cpu className="w-4 h-4 text-accent-cyan" />
          <label htmlFor="preflight-gpu-select" className="text-xs font-semibold text-lab-secondary">
            {t.toolsTargetGpuLabel}:
          </label>
          <select
            id="preflight-gpu-select"
            data-testid="tools-gpu-select"
            value={targetGpu}
            onChange={(e) => {
              const g = e.target.value as AcceleratorId;
              setTargetGpu(g);
              onSelectGpu(g);
            }}
            className="min-h-11 px-3 rounded-lg lab-surface text-xs font-mono font-semibold text-lab-primary"
          >
            {CANONICAL_GPUS.map((g) => (
              <option key={g.id} value={g.id}>
                {g.id} ({g.vram_gb} GB · {formatCu(g.rate_per_hour)} CU/hr)
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Category Filter Pills + Search */}
      <div className="flex flex-col md:flex-row items-stretch md:items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label={t.toolsTitle}>
          {(
            [
              { id: 'all', label: t.catAll },
              { id: 'finetune', label: t.catFinetune },
              { id: 'inference', label: t.catInference },
              { id: 'media', label: t.catMedia },
              { id: 'ops', label: t.catOps },
            ] as const
          ).map((c) => (
            <button
              key={c.id}
              type="button"
              data-testid={`cat-pill-${c.id}`}
              onClick={() => setCategory(c.id)}
              className={`min-h-11 px-3.5 rounded-lg text-xs font-semibold transition-colors ${
                category === c.id ? 'btn-primary-cyan' : 'btn-surface text-lab-secondary'
              }`}
            >
              {c.label}
            </button>
          ))}
        </div>

        <div className="relative w-full md:w-72">
          <Search className="w-4 h-4 text-lab-muted absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={t.toolsSearchPlaceholder}
            aria-label={t.toolsSearchPlaceholder}
            data-testid="tools-search-input"
            className="w-full min-h-11 pl-9 pr-3.5 rounded-lg lab-surface text-xs text-lab-primary placeholder:text-lab-muted"
          />
        </div>
      </div>

      {/* Tool Cards Grid (both fit badge AND preview rate derive consistently from previewGpuSpec!) */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
        {filtered.map((recipe) => {
          const isReady = recipe.status === 'ready' || recipe.status === 'running';
          const isDeploying = recipe.status === 'deploying';
          const isError =
            recipe.status === 'error' || recipe.status === 'failed' || Boolean(recipe.error);

          return (
            <article
              key={recipe.id}
              data-testid={`recipe-card-${recipe.id}`}
              className="lab-surface rounded-xl p-5 flex flex-col justify-between gap-4 min-w-0"
            >
              <div className="space-y-3">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <h2 className="text-base font-bold text-lab-primary break-anywhere">
                      {recipe.name}
                    </h2>
                    <div className="flex flex-wrap items-center gap-2 mt-1">
                      <span className="inline-flex items-center gap-1 text-xs font-mono px-2 py-0.5 rounded lab-elevated text-accent-amber">
                        <Star className="w-3 h-3 fill-current" />
                        {recipe.stars}
                      </span>
                      <span className="font-mono text-xs text-lab-secondary">
                        {recipe.proxy_path}
                      </span>
                    </div>
                  </div>
                  <div className="shrink-0">{renderFitBadge(recipe.vram_fit)}</div>
                </div>

                <p className="text-xs text-lab-secondary leading-relaxed">
                  {lang === 'zh' ? recipe.description_zh : recipe.description_en}
                </p>

                <div className="lab-elevated rounded-lg p-2.5 space-y-1.5 text-xs">
                  <div className="flex items-center justify-between font-mono tabular-nums">
                    <span className="text-lab-secondary">
                      {t.toolMinVram}: <strong>{recipe.min_vram_gb} GB</strong> · {t.toolRecVram}:{' '}
                      <strong>{recipe.recommended_vram_gb} GB</strong>
                    </span>
                    <span className="text-lab-muted">~{recipe.install_eta_s}s</span>
                  </div>
                  <div className="text-[11px] text-lab-secondary">
                    {lang === 'zh' ? recipe.vram_reason_zh : recipe.vram_reason_en}
                  </div>
                </div>

                {(isDeploying || recipe.stage_message || recipe.error) && (
                  <div className="space-y-1 text-xs">
                    {isDeploying && (
                      <div className="h-1.5 w-full rounded-full lab-elevated overflow-hidden">
                        <div
                          className="h-full transition-all"
                          style={{
                            width: `${Math.max(8, recipe.progress_pct)}%`,
                            backgroundColor: 'var(--chart-cyan)',
                          }}
                        />
                      </div>
                    )}
                    {recipe.stage_message && (
                      <div className="font-mono text-[11px] text-lab-secondary break-anywhere">
                        [{recipe.stage}] {recipe.stage_message}
                      </div>
                    )}
                    {recipe.error && (
                      <div className="font-mono text-[11px] text-accent-rose break-anywhere">
                        {recipe.error}
                      </div>
                    )}
                  </div>
                )}
              </div>

              <div className="space-y-2.5 pt-1 border-t">
                <div className="flex items-center justify-between text-xs">
                  <span className="inline-flex items-center gap-1.5 font-medium">
                    <span
                      className={`w-2 h-2 rounded-full ${
                        isReady
                          ? 'bg-[#10B981]'
                          : isError
                            ? 'bg-[#E11D48]'
                            : isDeploying
                              ? 'bg-[#D97706]'
                              : 'bg-[#64748B]'
                      }`}
                    />
                    <span className="text-lab-secondary">
                      {isReady
                        ? t.toolStatusReady
                        : isError
                          ? t.toolStatusError
                          : isDeploying
                            ? `${t.toolStatusDeploying} (${recipe.progress_pct}%)`
                            : t.toolStatusStopped}
                    </span>
                  </span>
                  <span className="font-mono tabular-nums text-xs text-lab-secondary">
                    {recipe.requires_gpu
                      ? `${previewGpuSpec.id} · ${formatCu(previewGpuSpec.rate_per_hour)} CU${t.perHour}`
                      : '0.00 CU'}
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    data-testid={`deploy-${recipe.id}`}
                    onClick={() => openDeployModal(recipe.id)}
                    className="btn-primary-cyan flex-1 min-h-11 px-3 rounded-lg text-xs inline-flex items-center justify-center gap-1.5"
                  >
                    <Rocket className="w-3.5 h-3.5" />
                    <span>{t.toolDeployBtn}</span>
                  </button>

                  {isReady ? (
                    <a
                      href={recipe.proxy_path}
                      target="_blank"
                      rel="noopener noreferrer"
                      data-testid={`open-${recipe.id}`}
                      className="btn-surface min-h-11 px-3 rounded-lg text-xs font-semibold inline-flex items-center justify-center gap-1.5"
                    >
                      <ExternalLink className="w-3.5 h-3.5 text-accent-cyan" />
                      <span>{t.toolOpenBtn}</span>
                    </a>
                  ) : (
                    <button
                      type="button"
                      disabled
                      data-testid={`open-${recipe.id}`}
                      className="btn-surface min-h-11 px-3 rounded-lg text-xs font-semibold inline-flex items-center justify-center gap-1.5 opacity-50"
                    >
                      <ExternalLink className="w-3.5 h-3.5" />
                      <span>{t.toolOpenBtn}</span>
                    </button>
                  )}

                  <button
                    type="button"
                    onClick={() => handleOpenLogs(recipe)}
                    aria-label={`${t.toolLogsBtn} ${recipe.name}`}
                    data-testid={`logs-${recipe.id}`}
                    className="btn-surface min-h-11 min-w-11 px-2.5 rounded-lg text-xs inline-flex items-center justify-center"
                  >
                    <FileText className="w-4 h-4 text-lab-secondary" />
                  </button>
                </div>
              </div>
            </article>
          );
        })}
      </div>

      {/* One-Click Deploy Modal (bound strictly to single frozen RUNNING session_id & retains failed dialog on ok:false) */}
      <Modal
        open={deployTarget !== null}
        onClose={() => {
          if (!submittingDeploy) {
            closeDeployModal();
          }
        }}
        title={t.deployModalTitle}
        subtitle={deployTarget ? `${deployTarget.name} (${deployTarget.proxy_path})` : ''}
        closeLabel={t.closeDialogLabel}
        testId="deploy-tool-modal"
        footer={
          <>
            <button
              type="button"
              data-autofocus="true"
              disabled={submittingDeploy}
              onClick={closeDeployModal}
              className="btn-surface min-h-11 px-4 rounded-lg text-xs font-semibold"
            >
              {t.modalCancelBtn}
            </button>
            {requiresGpuButNoRunning ? (
              <button
                type="button"
                onClick={() => {
                  const reqMinVram = deployTarget?.min_vram_gb;
                  closeDeployModal();
                  onRequestStartGpu(
                    targetGpu,
                    reqMinVram && reqMinVram > 0 ? { minVramGb: reqMinVram } : undefined
                  );
                }}
                className="btn-primary-cyan min-h-11 px-4 rounded-lg text-xs inline-flex items-center gap-2"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                <span>{t.deployGoStartGpuBtn}</span>
              </button>
            ) : (
              <button
                type="button"
                disabled={
                  submittingDeploy ||
                  deployTarget?.status === 'deploying' ||
                  sessionChangedDuringConfirm
                }
                onClick={handleConfirmDeploy}
                data-testid="confirm-deploy-btn"
                className="btn-primary-cyan min-h-11 px-4 rounded-lg text-xs inline-flex items-center gap-2"
              >
                {submittingDeploy || deployTarget?.status === 'deploying' ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <Rocket className="w-4 h-4" />
                )}
                <span>
                  {submittingDeploy || deployTarget?.status === 'deploying'
                    ? t.deployRunningBtn
                    : deployError
                      ? t.deployRetryBtn
                      : t.deployConfirmBtn}
                </span>
              </button>
            )}
          </>
        }
      >
        {deployTarget && (
          <div className="space-y-4 text-xs">
            <div className="lab-elevated rounded-xl p-3.5 space-y-2 font-mono tabular-nums">
              <div className="flex items-center justify-between gap-2">
                <span className="text-lab-secondary">{t.deployActualGpuLabel}</span>
                <span className="font-bold text-lab-primary break-anywhere">
                  {deployTarget.requires_gpu
                    ? modalSession
                      ? `${modalSession.accelerator} (${boundGpuSpec.vram_gb} GB · ${modalSession.name})`
                      : t.activeGpuNone
                    : 'Local Loopback (0.00 CU)'}
                </span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-lab-secondary">{t.startModalHourlyRate}</span>
                <span className="font-bold text-accent-cyan">
                  {deployTarget.requires_gpu
                    ? modalSession
                      ? `${formatCu(boundRate)} CU${t.perHour}`
                      : '—'
                    : '0.00 CU'}
                </span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-lab-secondary">{t.deployPreflightLabel}</span>
                {renderFitBadge(
                  deployTarget.requires_gpu
                    ? modalSession
                      ? boundFit
                      : 'unknown'
                    : 'fits'
                )}
              </div>
            </div>

            {sessionChangedDuringConfirm && (
              <div role="alert" className="badge-rose rounded-xl p-3 flex items-start gap-2 leading-relaxed">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{t.deploySessionChangedErr}</span>
              </div>
            )}

            {previewDiffersFromBound && (
              <div className="badge-amber rounded-xl p-3 flex items-start gap-2 leading-relaxed">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{t.deployPreviewMismatchWarn}</span>
              </div>
            )}

            {requiresGpuButNoRunning && (
              <div className="badge-rose rounded-xl p-3 flex items-start gap-2 leading-relaxed">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{t.deployNoActiveGpuWarn}</span>
              </div>
            )}

            {(deployError || deployTarget.error) && (
              <div
                role="alert"
                data-testid="deploy-modal-error"
                className="badge-rose rounded-xl p-3 flex items-start gap-2 leading-relaxed break-anywhere"
              >
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{deployError || deployTarget.error}</span>
              </div>
            )}

            <div className="space-y-2">
              <div className="flex items-center justify-between font-semibold text-lab-primary">
                <span>{t.deployModalStagesTitle}</span>
                <span className="font-mono tabular-nums text-lab-secondary">
                  {deployTarget.progress_pct}%
                </span>
              </div>
              {[t.deployStage1, t.deployStage2, t.deployStage3, t.deployStage4].map((stg, idx) => {
                const done = completedStagesFor(deployTarget) >= idx + 1;
                return (
                  <div
                    key={stg}
                    className={`rounded-lg px-3 py-2 flex items-center gap-2.5 border ${
                      done ? 'badge-emerald' : 'lab-elevated text-lab-secondary'
                    }`}
                  >
                    <CheckCircle2
                      className={`w-4 h-4 shrink-0 ${
                        done ? 'text-accent-emerald' : 'text-lab-muted opacity-50'
                      }`}
                    />
                    <span>{stg}</span>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </Modal>

      <Modal
        open={logModalRecipe !== null}
        onClose={() => setLogModalRecipe(null)}
        title={logModalRecipe ? `${logModalRecipe.name} · ${t.toolLogsBtn}` : t.toolLogsBtn}
        closeLabel={t.closeDialogLabel}
        maxWidthClass="max-w-2xl"
        testId="tool-logs-modal"
      >
        <pre className="lab-canvas rounded-xl p-4 font-mono text-xs text-lab-primary overflow-x-auto whitespace-pre-wrap break-anywhere max-h-96">
          {logLoading ? '...' : logContent}
        </pre>
      </Modal>
    </div>
  );
};
