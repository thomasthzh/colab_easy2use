import React, { useMemo, useState } from 'react';
import {
  ExternalLink,
  MoreHorizontal,
  OctagonAlert,
  Play,
  RefreshCw,
  Search,
  Wrench,
} from 'lucide-react';
import { ApiClientError } from '../api';
import { launchRecipe } from '../api/recipes';
import { LabEmptyState } from '../components/LabEmptyState';
import { formatCuDisplay } from '../components/MetricNumber';
import { Modal } from '../components/Modal';
import { experimentDraftStore, overviewCoordinator, toastStore, useStore } from '../stores';
import type { AcceleratorId, Lang, OverviewState, RecipeItem, SessionRecord } from '../types';

interface ToolsViewProps {
  overview: OverviewState;
  lang: Lang;
  selectedGpu: AcceleratorId;
  onSelectGpu: (gpu: AcceleratorId) => void;
  onRequestStartGpu: (gpu: AcceleratorId) => void;
  onRequestStopSession: (session: SessionRecord) => void;
  onRefreshState: (force?: boolean) => Promise<void>;
}

/**
 * Workspace Tools View (Blueprint Section 5.5):
 * - 36px live telemetry + quick-stop top bar when a GPU is active.
 * - Primary button flips to "Open UI" once status is ready/running; Redeploy moves into overflow menu.
 * - Stores pendingToolId in experimentDraftStore when no RUNNING GPU exists so launch flows straight back.
 */
export const ToolsView: React.FC<ToolsViewProps> = ({
  overview,
  lang,
  selectedGpu,
  onRequestStartGpu,
  onRequestStopSession,
  onRefreshState,
}) => {
  const isZh = lang === 'zh';
  const draft = useStore(experimentDraftStore);
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState('all');
  const [openMenuId, setOpenMenuId] = useState<string | null>(null);
  const [deployTarget, setDeployTarget] = useState<RecipeItem | null>(null);
  const [deploySnap, setDeploySnap] = useState<{
    recipeId: string;
    sessionId: string | null;
    instanceId: string | null;
    authEpoch: number;
  } | null>(null);
  const [deploying, setDeploying] = useState(false);
  const [deployError, setDeployError] = useState<string | null>(null);

  const activeSession = overview.active_session;
  const isRunning = activeSession?.status.toUpperCase() === 'RUNNING';
  const activeGpuSpec = activeSession
    ? overview.accelerators.find((g) => g.id === activeSession.accelerator)
    : null;
  const activeUsableGib = activeGpuSpec?.usable_vram_gib ?? activeGpuSpec?.vram_gb ?? null;

  const filteredRecipes = useMemo(() => {
    const q = query.trim().toLowerCase();
    return overview.recipes.filter((r) => {
      if (category !== 'all') {
        if (category === 'ops') {
          if (r.category !== 'ops' && r.category !== 'notebook') return false;
        } else if (r.category !== category) {
          return false;
        }
      }
      if (!q) return true;
      return (
        r.name.toLowerCase().includes(q) ||
        r.description_zh.toLowerCase().includes(q) ||
        r.description_en.toLowerCase().includes(q) ||
        r.proxy_path.toLowerCase().includes(q)
      );
    });
  }, [overview.recipes, category, query]);

  const handleDeployClick = (recipe: RecipeItem) => {
    setOpenMenuId(null);
    if (recipe.requires_gpu && !isRunning) {
      experimentDraftStore.setPendingTool(recipe.id);
      onRequestStartGpu(selectedGpu);
      return;
    }
    setDeployTarget(recipe);
    setDeploySnap({
      recipeId: recipe.id,
      sessionId: recipe.requires_gpu ? (activeSession?.id ?? null) : null,
      instanceId: overview.instance_id,
      authEpoch: overviewCoordinator.getSnapshot().authEpoch,
    });
    setDeployError(null);
  };

  const confirmDeploy = async () => {
    if (!deployTarget || !deploySnap) return;
    if (deployTarget.requires_gpu && !activeSession) return;
    const curEpoch = overviewCoordinator.getSnapshot().authEpoch;
    if (
      curEpoch !== deploySnap.authEpoch ||
      overview.instance_id !== deploySnap.instanceId ||
      (deployTarget.requires_gpu && activeSession?.id !== deploySnap.sessionId)
    ) {
      setDeployError(
        isZh ? '会话或认证状态已变化，请关闭后重新确认。' : 'Session or auth changed; close and retry.'
      );
      return;
    }
    setDeploying(true);
    setDeployError(null);
    try {
      const res = await launchRecipe(
        deployTarget.id,
        deployTarget.requires_gpu ? activeSession?.name : undefined,
        deployTarget.requires_gpu ? activeSession?.id : undefined
      );
      if (res.ok === false || res.error) {
        setDeployError(res.error || (isZh ? '本地服务未响应' : 'Local service not responding'));
        return;
      }
      if (draft.pendingToolId === deployTarget.id) {
        experimentDraftStore.setPendingTool(null);
      }
      setDeployTarget(null);
      toastStore.push({
        level: 'success',
        title: isZh ? `已触发部署 ${deployTarget.name}` : `Deployment started: ${deployTarget.name}`,
        detail: res.status,
      });
      await onRefreshState(true);
    } catch (err) {
      setDeployError(
        err instanceof ApiClientError
          ? err.message
          : isZh
            ? '工具部署请求失败'
            : 'Tool deployment failed'
      );
    } finally {
      setDeploying(false);
    }
  };

  const categories = [
    { id: 'all', label: isZh ? '全部' : 'All' },
    { id: 'finetune', label: isZh ? '微调' : 'Fine-Tune' },
    { id: 'inference', label: isZh ? '推理' : 'Inference' },
    { id: 'media', label: isZh ? '图像与视频' : 'Media' },
    { id: 'ops', label: isZh ? '实验与文件' : 'Notebooks & Ops' },
  ];

  return (
    <div className="space-y-4">
      {/* 36px Embedded Telemetry + Stop Bar when GPU Active */}
      {activeSession &&
        ['STARTING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING'].includes(
          activeSession.status.toUpperCase()
        ) && (
          <div
            data-testid="tools-telemetry-bar"
            style={{
              minHeight: 'var(--telemetry-bar-h, 36px)',
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-default)',
              borderRadius: 'var(--radius-control)',
            }}
            className="px-3 py-1 flex flex-wrap items-center justify-between gap-2 text-xs"
          >
            <div className="flex items-center gap-3 tabular-nums">
              <span className={`lab-dot ${overview.mock_mode ? 'lab-dot-sim' : 'lab-dot-active'}`} />
              <span className="font-semibold text-lab-primary">
                {activeSession.accelerator} · {activeSession.status}
              </span>
              <span className="text-lab-secondary">
                {formatCuDisplay(activeSession.rate_per_hour)} CU/h
              </span>
              {activeSession.vram_used_mb !== null && activeSession.vram_total_mb !== null && (
                <span className="text-lab-muted">
                  VRAM {(activeSession.vram_used_mb / 1024).toFixed(1)} /{' '}
                  {(activeSession.vram_total_mb / 1024).toFixed(1)} GiB
                </span>
              )}
            </div>
            <button
              type="button"
              onClick={() => onRequestStopSession(activeSession)}
              className="lab-btn lab-btn-danger min-h-7 px-2.5 text-xs"
            >
              <OctagonAlert className="w-3.5 h-3.5" />
              <span>{isZh ? '停止实例' : 'Stop GPU'}</span>
            </button>
          </div>
        )}

      {draft.compiled && (
        <div
          data-testid="tools-staged-spec-banner"
          className="lab-panel lab-rail-notice p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs"
        >
          <div className="space-y-0.5 min-w-0">
            <div className="font-semibold text-lab-primary">
              {isZh ? '已编译实验配置 (0 CU)' : 'Compiled ExperimentSpec Ready (0 CU)'}
            </div>
            <div className="lab-mono text-lab-secondary truncate">
              {draft.compiled.spec.model_id} · {draft.compiled.spec.task_type}
              {draft.compiled.marimo_query ? ' · Marimo URL Ready' : ''}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {draft.compiled.llama_factory_yaml && (
              <button
                type="button"
                onClick={() => {
                  void navigator.clipboard
                    ?.writeText(draft.compiled?.llama_factory_yaml ?? '')
                    .then(() =>
                      toastStore.push({
                        level: 'success',
                        title: isZh ? '已复制 LLaMA-Factory YAML' : 'Copied LLaMA-Factory YAML',
                      })
                    )
                    .catch(() =>
                      toastStore.push({
                        level: 'warn',
                        title: isZh ? '剪贴板不可用' : 'Clipboard unavailable',
                      })
                    );
                }}
                className="lab-btn lab-btn-secondary lab-btn-sm"
              >
                {isZh ? '复制 YAML' : 'Copy YAML'}
              </button>
            )}
            {draft.compiled.comfy_preset && (
              <button
                type="button"
                onClick={() => {
                  void navigator.clipboard
                    ?.writeText(JSON.stringify(draft.compiled?.comfy_preset ?? {}, null, 2))
                    .then(() =>
                      toastStore.push({
                        level: 'success',
                        title: isZh ? '已复制 ComfyUI 预设 JSON' : 'Copied ComfyUI preset JSON',
                      })
                    )
                    .catch(() =>
                      toastStore.push({
                        level: 'warn',
                        title: isZh ? '剪贴板不可用' : 'Clipboard unavailable',
                      })
                    );
                }}
                className="lab-btn lab-btn-secondary lab-btn-sm"
              >
                {isZh ? '复制 Preset' : 'Copy Preset'}
              </button>
            )}
            <button
              type="button"
              onClick={() => experimentDraftStore.clearDraft()}
              className="lab-btn lab-btn-ghost lab-btn-sm"
            >
              {isZh ? '清除' : 'Dismiss'}
            </button>
          </div>
        </div>
      )}

      {draft.pendingToolId && (
        <div className="lab-alert lab-alert-notice flex items-center justify-between gap-2 text-xs">
          <span>
            {isZh
              ? `已记住待部署工具：${draft.pendingToolId}。${
                  isRunning ? '当前 GPU 已就绪，可立即部署。' : '启动 GPU 后将自动衔接部署。'
                }`
              : `Pending tool saved: ${draft.pendingToolId}. ${
                  isRunning ? 'GPU is RUNNING; ready to deploy.' : 'Will proceed once GPU starts.'
                }`}
          </span>
          <button
            type="button"
            onClick={() => experimentDraftStore.setPendingTool(null)}
            className="lab-btn lab-btn-ghost lab-btn-sm"
          >
            {isZh ? '清除' : 'Dismiss'}
          </button>
        </div>
      )}

      {/* Header & Search */}
      <div className="lab-panel p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <Wrench className="w-4 h-4 text-lab-secondary" />
          <div>
            <h1 className="text-base font-semibold text-lab-primary">
              {isZh ? '开源 AI 工具工作区' : 'Open-Source AI Workspace Tools'}
            </h1>
            <p className="text-xs text-lab-muted">
              {isZh
                ? '同源隔离反向代理直连；已就绪工具一键打开，重部署收敛至更多菜单'
                : 'Same-origin isolated reverse proxy; ready tools open directly, redeploy lives in overflow menu'}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-lab-muted absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={isZh ? '搜索工具或代理路径...' : 'Search tools or proxy path...'}
              className="lab-input pl-8 min-h-9 py-1 text-xs w-52"
            />
          </div>
          <div className="flex items-center gap-1 flex-wrap">
            {categories.map((c) => (
              <button
                key={c.id}
                type="button"
                onClick={() => setCategory(c.id)}
                className={`lab-btn lab-btn-sm ${
                  category === c.id ? 'lab-btn-primary' : 'lab-btn-secondary'
                }`}
              >
                {c.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Tool Grid */}
      {filteredRecipes.length === 0 ? (
        <div className="lab-panel">
          <LabEmptyState
            icon={<Wrench className="w-5 h-5" />}
            title={isZh ? '没有匹配的工作区工具' : 'No matching workspace tools'}
            description={isZh ? '请调整筛选分类或清空搜索关键词。' : 'Adjust category filters or clear search query.'}
          />
        </div>
      ) : (
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
        {filteredRecipes.map((recipe) => {
          const isReady = recipe.status === 'ready' || recipe.status === 'running';
          const isDeploying = recipe.status === 'deploying' || recipe.status === 'starting';
          const isSimulated = recipe.simulated === true || (overview.mock_mode === true && recipe.requires_gpu);
          const isMarimo = recipe.id === 'marimo';
          const marimoQuery = draft.compiled?.marimo_query ?? '';
          const marimoQueryStr = marimoQuery.includes('?') ? marimoQuery.slice(marimoQuery.indexOf('?')) : '';
          const loraHref = `/marimo/lora/${marimoQueryStr}`;
          const diffHref = `/marimo/diffusion/${marimoQueryStr}`;
          const fitBadge =
            recipe.vram_fit === 'fits'
              ? 'lab-badge-live'
              : recipe.vram_fit === 'tight'
                ? 'lab-badge-warn'
                : recipe.vram_fit === 'insufficient'
                  ? 'lab-badge-danger'
                  : 'lab-badge-neutral';

          return (
            <article
              key={recipe.id}
              data-testid={`tool-card-${recipe.id}`}
              className="lab-panel p-4 flex flex-col justify-between gap-3"
            >
              <div className="space-y-2">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <h2 className="text-sm font-semibold text-lab-primary">{recipe.name}</h2>
                      {isSimulated && (
                        <span
                          data-testid={`tool-simulated-${recipe.id}`}
                          className="lab-badge lab-badge-sim"
                        >
                          {isZh ? '模拟' : 'Simulated'}
                        </span>
                      )}
                    </div>
                    <div className="lab-mono text-xs text-lab-muted">
                      {isMarimo ? '/marimo/{lora,diffusion}/' : recipe.proxy_path}
                    </div>
                  </div>
                  <span className={`lab-badge ${fitBadge}`}>
                    {isZh ? recipe.vram_reason_zh : recipe.vram_reason_en}
                  </span>
                </div>

                <p className="text-xs text-lab-secondary">
                  {isZh ? recipe.description_zh : recipe.description_en}
                </p>

                <div className="flex items-center gap-3 text-xs text-lab-muted tabular-nums">
                  <span>
                    {isZh ? '最低' : 'Min'} {recipe.min_vram_gb} GiB
                  </span>
                  <span>
                    {isZh ? '推荐' : 'Rec'} {recipe.recommended_vram_gb} GiB
                  </span>
                  <span>~{recipe.install_eta_s}s</span>
                </div>

                {recipe.error && (
                  <div className="lab-alert lab-alert-danger text-xs">{recipe.error}</div>
                )}
              </div>

              <div
                className="pt-3 flex items-center justify-between gap-2 relative"
                style={{ borderTop: '1px solid var(--border-subtle)' }}
              >
                {isReady ? (
                  <>
                    {isMarimo ? (
                      <div className="flex flex-1 gap-1.5 min-w-0">
                        <a
                          href={loraHref}
                          target="_blank"
                          rel="noopener noreferrer"
                          data-testid="tool-open-marimo-lora"
                          className="lab-btn lab-btn-primary lab-btn-sm flex-1 min-w-0"
                        >
                          <ExternalLink className="w-3.5 h-3.5 shrink-0" />
                          <span className="truncate">{isZh ? 'LoRA 实验' : 'LoRA Lab'}</span>
                        </a>
                        <a
                          href={diffHref}
                          target="_blank"
                          rel="noopener noreferrer"
                          data-testid="tool-open-marimo-diffusion"
                          className="lab-btn lab-btn-secondary lab-btn-sm flex-1 min-w-0"
                        >
                          <ExternalLink className="w-3.5 h-3.5 shrink-0" />
                          <span className="truncate">{isZh ? '扩散/量化' : 'Diffusion'}</span>
                        </a>
                      </div>
                    ) : (
                      <a
                        href={recipe.proxy_path}
                        target="_blank"
                        rel="noopener noreferrer"
                        data-testid={`tool-open-${recipe.id}`}
                        className="lab-btn lab-btn-primary flex-1"
                      >
                        <ExternalLink className="w-4 h-4" />
                        <span>{isZh ? '打开界面' : 'Open UI'}</span>
                      </a>
                    )}
                    <div className="relative">
                      <button
                        type="button"
                        aria-label={isZh ? '更多工具操作' : 'More tool actions'}
                        onClick={() =>
                          setOpenMenuId((cur) => (cur === recipe.id ? null : recipe.id))
                        }
                        data-testid={`tool-more-${recipe.id}`}
                        className="lab-btn lab-btn-secondary min-w-11 p-0"
                      >
                        <MoreHorizontal className="w-4 h-4" />
                      </button>
                      {openMenuId === recipe.id && (
                        <div
                          className="lab-panel absolute right-0 bottom-12 w-40 p-1.5 z-20"
                          role="menu"
                        >
                          <button
                            type="button"
                            role="menuitem"
                            onClick={() => handleDeployClick(recipe)}
                            className="lab-btn lab-btn-ghost lab-btn-sm w-full justify-start"
                          >
                            <RefreshCw className="w-3.5 h-3.5" />
                            <span>{isZh ? '重新部署' : 'Redeploy'}</span>
                          </button>
                        </div>
                      )}
                    </div>
                  </>
                ) : (
                  <button
                    type="button"
                    disabled={isDeploying}
                    onClick={() => handleDeployClick(recipe)}
                    data-testid={`tool-deploy-${recipe.id}`}
                    className="lab-btn lab-btn-secondary w-full"
                  >
                    <Play className="w-4 h-4" />
                    <span>
                      {isDeploying
                        ? isZh
                          ? `正在部署 (${recipe.progress_pct}%)...`
                          : `Deploying (${recipe.progress_pct}%)...`
                        : !recipe.requires_gpu
                          ? isZh
                            ? '0-CU 本地启动'
                            : 'Launch Local (0 CU)'
                          : isRunning
                            ? isZh
                              ? '一键部署'
                              : 'Deploy Tool'
                            : isZh
                              ? '先启动 GPU 再部署'
                              : 'Start GPU to Deploy'}
                    </span>
                  </button>
                )}
              </div>
            </article>
          );
        })}
      </div>
      )}

      {/* Deploy Confirmation Modal */}
      <Modal
        open={Boolean(deployTarget)}
        onClose={() => !deploying && setDeployTarget(null)}
        title={
          deployTarget
            ? isZh
              ? `部署 ${deployTarget.name}`
              : `Deploy ${deployTarget.name}`
            : ''
        }
        testId="deploy-tool-modal"
        footer={
          <>
            <button
              type="button"
              data-cancel-focus="true"
              onClick={() => setDeployTarget(null)}
              disabled={deploying}
              className="lab-btn lab-btn-secondary"
            >
              {isZh ? '取消' : 'Cancel'}
            </button>
            <button
              type="button"
              disabled={deploying || (Boolean(deployTarget?.requires_gpu) && !isRunning)}
              onClick={confirmDeploy}
              data-testid="deploy-tool-confirm"
              className="lab-btn lab-btn-primary"
            >
              {deploying
                ? isZh
                  ? '正在部署...'
                  : 'Deploying...'
                : isZh
                  ? '确认部署'
                  : 'Confirm Deploy'}
            </button>
          </>
        }
      >
        {deployTarget && (
          <div className="space-y-3 text-xs">
            {deployTarget.requires_gpu && activeSession ? (
              <div className="lab-elevated p-3 space-y-1">
                <div className="text-lab-secondary">
                  {isZh ? '绑定运行中会话' : 'Bound RUNNING Session'}
                </div>
                <div className="font-semibold text-lab-primary">
                  {activeSession.accelerator} · {activeSession.name} (
                  {formatCuDisplay(activeSession.rate_per_hour)} CU/h)
                </div>
              </div>
            ) : (
              <div className="lab-alert lab-alert-sim">
                {isZh ? '本地 0-CU 进程，不消耗算力单位。' : 'Local 0-CU process; zero GPU billing.'}
              </div>
            )}
            {deployTarget.requires_gpu &&
              activeUsableGib !== null &&
              deployTarget.min_vram_gb > activeUsableGib && (
                <div className="lab-alert lab-alert-warn" role="alert">
                  {isZh
                    ? `显存风险提示：该工具最低要求 ${deployTarget.min_vram_gb} GiB，当前 ${activeSession?.accelerator} 可用约 ${activeUsableGib} GiB，可能触发 OOM。`
                    : `VRAM Warning: requires ${deployTarget.min_vram_gb} GiB, but ${activeSession?.accelerator} has ~${activeUsableGib} GiB usable.`}
                </div>
              )}
            <p className="text-lab-secondary">
              {isZh ? deployTarget.description_zh : deployTarget.description_en}
            </p>
            {deployError && (
              <div role="alert" className="lab-alert lab-alert-danger">
                {deployError}
              </div>
            )}
          </div>
        )}
      </Modal>
    </div>
  );
};

export default ToolsView;
