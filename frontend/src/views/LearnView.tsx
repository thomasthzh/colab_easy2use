import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Cpu, Database, Film, Layers } from 'lucide-react';
import { api } from '../api';
import { experimentDraftStore, overviewCoordinator } from '../stores';
import type { ExperimentSpec, Lang, RoutePath } from '../types';
import { DatasetLabTab } from './learn/DatasetLabTab';
import { DiffusionLabTab } from './learn/DiffusionLabTab';
import { LabBadge, LabBtn, tx, type LearnCfg } from './learn/labUi';
import { LoraLabTab } from './learn/LoraLabTab';
import { VramLabTab } from './learn/VramLabTab';

export type LearnTabId = 'lora' | 'vram' | 'diffusion' | 'dataset';

export interface LearnViewProps {
  lang?: Lang;
  t?: Record<string, string>;
  onToastSuccess?: (msg: string) => void;
  onToastError?: (title: string, detail?: string) => void;
  onDirtyStateChange?: (dirty: boolean) => void;
  onNavigate?: (route: RoutePath) => void;
  onExperimentCompiled?: (spec: ExperimentSpec, target: 'queue' | 'tools') => void;
}

const TAB_IDS: readonly LearnTabId[] = ['lora', 'vram', 'diffusion', 'dataset'];
const INIT_CFG: LearnCfg = {
  modelId: 'Qwen/Qwen2.5-7B-Instruct', rank: 16, alpha: 32, rsLora: false,
  mods: ['q_proj', 'k_proj', 'v_proj', 'o_proj'], quant: 'nf4', mode: 'lora', seqLen: 2048, batchSize: 2,
};

function readInit(): { tab: LearnTabId; cfg: LearnCfg } {
  const p = typeof window !== 'undefined' && window.location.search ? new URLSearchParams(window.location.search) : null;
  const q = p?.get('lab') as LearnTabId | null;
  const r = Number(p?.get('r'));
  return {
    tab: q && TAB_IDS.includes(q) ? q : 'lora',
    cfg: !experimentDraftStore.getSnapshot().spec && Number.isInteger(r) && r >= 1 && r <= 512 ? { ...INIT_CFG, rank: r, alpha: Math.min(256, r * 2) } : INIT_CFG,
  };
}

export const LearnView: React.FC<LearnViewProps> = ({
  lang = 'zh', t, onToastSuccess, onToastError, onDirtyStateChange, onNavigate, onExperimentCompiled,
}) => {
  const zh = lang === 'zh';
  const init = useRef(readInit()).current;
  const [tab, setTab] = useState<LearnTabId>(init.tab);
  const [cfg, setCfg] = useState<LearnCfg>(init.cfg);
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const aliveRef = useRef(true);
  useEffect(() => () => { aliveRef.current = false; }, []);
  const patch = useCallback((p: Partial<LearnCfg>) => setCfg((c) => ({ ...c, ...p })), []);

  const handleEmit = useCallback(
    (partial: Partial<ExperimentSpec>, target: 'queue' | 'tools') => {
      const taskType = partial.task_type ?? 'lora_finetune';
      const rawQ = partial.quant ?? cfg.quant;
      const spec: ExperimentSpec = {
        model_id: cfg.modelId, task_type: taskType, lora_rank: cfg.rank, lora_alpha: cfg.alpha,
        rs_lora: cfg.rsLora, target_modules: [...cfg.mods], seq_len: cfg.seqLen, batch_size: cfg.batchSize,
        duration_minutes: 15, ...partial, quant: taskType === 'lora_finetune' && rawQ === 'q4_k_m' ? 'nf4' : rawQ,
      };
      experimentDraftStore.setDraft(spec);
      const tk = experimentDraftStore.beginCompile(overviewCoordinator.getSnapshot().authEpoch);
      void api.compileRecipe(spec, { target: target === 'tools' ? 'all' : 'queue_job' }).then(
        (c) => {
          if (target === 'queue' && c.queue_eligible === false) {
            if (!experimentDraftStore.commitCompileError(tk, c.blocking_reason ?? 'Blocked')) return;
            experimentDraftStore.clearDraftIfRevisionMatches(tk.draftRevision);
            if (aliveRef.current) onToastError?.(tx(zh, '不可入队', 'Blocked'), c.blocking_reason ?? undefined);
            return;
          }
          if (!experimentDraftStore.commitCompileSuccess(tk, c) || !aliveRef.current) return;
          onToastSuccess?.(tx(zh, '已编译 (0 CU)', 'Compiled (0 CU)'));
          if (onExperimentCompiled) onExperimentCompiled(c.spec ?? spec, target);
          else onNavigate?.(target === 'tools' ? '/tools' : '/queue');
        },
        (e: unknown) => {
          const m = e instanceof Error ? e.message : 'Compile failed';
          if (experimentDraftStore.commitCompileError(tk, m) && aliveRef.current) onToastError?.(tx(zh, '编译失败', 'Compile failed'), m);
        }
      );
    },
    [cfg, zh, onToastSuccess, onToastError, onExperimentCompiled, onNavigate]
  );

  const tabs: [LearnTabId, string, React.ReactNode][] = [
    ['lora', 'LoRA', <Layers className="h-4 w-4" />],
    ['vram', tx(zh, '显存', 'VRAM'), <Cpu className="h-4 w-4" />],
    ['diffusion', tx(zh, '扩散', 'Diffusion'), <Film className="h-4 w-4" />],
    ['dataset', tx(zh, '数据集', 'Dataset'), <Database className="h-4 w-4" />],
  ];

  const onKey = (e: React.KeyboardEvent, i: number) => {
    const n = e.key === 'ArrowRight' ? (i + 1) % 4 : e.key === 'ArrowLeft' ? (i + 3) % 4 : e.key === 'Home' ? 0 : e.key === 'End' ? 3 : -1;
    if (n < 0) return;
    e.preventDefault();
    setTab(TAB_IDS[n]!);
    tabRefs.current[n]?.focus();
  };

  return (
    <section className="space-y-4" data-testid="learn-view">
      <div className="lab-panel p-4 flex flex-wrap items-center justify-between gap-3">
        <LabBadge tone="sim" mono>{t?.['lab.zeroCuAnchor'] ?? '0-CU Local Simulation'}</LabBadge>
        <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="0-CU Learning Labs">
          {tabs.map(([id, label, icon], i) => (
            <LabBtn
              key={id}
              ref={(el) => { tabRefs.current[i] = el; }}
              id={`learn-tab-${id}`}
              role="tab"
              aria-selected={tab === id}
              aria-controls={`learn-panel-${id}`}
              tabIndex={tab === id ? 0 : -1}
              active={tab === id}
              onKeyDown={(e) => onKey(e, i)}
              onClick={() => setTab(id)}
            >
              {icon}<span>{label}</span>
            </LabBtn>
          ))}
        </div>
      </div>

      <div id={`learn-panel-${tab}`} role="tabpanel" aria-labelledby={`learn-tab-${tab}`}>
        {tab === 'lora' && <LoraLabTab lang={lang} cfg={cfg} patch={patch} onEmitSpec={handleEmit} />}
        {tab === 'vram' && <VramLabTab lang={lang} cfg={cfg} patch={patch} onEmitSpec={handleEmit} />}
        {tab === 'diffusion' && <DiffusionLabTab lang={lang} onEmitSpec={handleEmit} />}
        {tab === 'dataset' && (
          <DatasetLabTab
            lang={lang} seqLenLimit={cfg.seqLen}
            onToastSuccess={onToastSuccess} onToastError={onToastError}
            onDirtyStateChange={onDirtyStateChange} onEmitSpec={handleEmit}
          />
        )}
      </div>
    </section>
  );
};

export default LearnView;
