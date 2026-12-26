import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { RefreshCw, Trash2 } from 'lucide-react';
import { api, triggerBlobDownload } from '../../api';
import { appendJsonlRecord, deleteSingleJsonlLine, scanRawLines, spliceLineAt } from '../../jsonl';
import { datasetSyncStore, useStore } from '../../stores';
import type { DatasetQualityReport } from '../../sim/datasetQuality';
import type { DatasetWorkerRequest, DatasetWorkerResponse } from '../../sim/datasetWorker';
import type { DatasetFormat, DatasetItem, ExperimentSpec, Lang } from '../../types';
import { DatasetHistogramSvg } from '../../viz/DatasetHistogramSvg';
import { KpiTile, LabBadge, LabBtn, LabHandoffBar, LabPanelHead, LabRow, tx } from './labUi';

export interface DatasetLabTabProps {
  lang: Lang;
  seqLenLimit: number;
  onToastSuccess?: (msg: string) => void;
  onToastError?: (title: string, detail?: string) => void;
  onDirtyStateChange?: (dirty: boolean) => void;
  onEmitSpec: (partial: Partial<ExperimentSpec>, target: 'queue' | 'tools') => void;
}

type FilterMode = 'all' | 'bucket' | 'longest10' | 'errors' | 'dups' | 'dup_keys' | 'low_loss' | 'truncated';

const E: number[] = [];
const EMPTY_HIST = { n: 0, q1: 0, q3: 0, iqr: 0, bin_width: 0, bin_count: 0, fallback_used: true, has_nan: false, bins: [] };
const FMTS: readonly DatasetFormat[] = ['alpaca', 'sharegpt', 'jsonl'];
const SAMPLE: [string, string, string][] = [
  ['QLoRA 4-bit NF4', '7B', 'Freeze NF4 weights; train low-rank A/B adapters.'],
  ['KV Cache', '', 'Training sets use_cache=False (KV=0 GiB).'],
  ['Idle Guard', '', 'Auto-stop idle sessions to prevent CU burn.'],
];

const mkRec = (fmt: DatasetFormat, i: string, inp: string, out: string, idx: number) =>
  fmt === 'sharegpt'
    ? { conversations: [{ from: 'human', value: inp ? `${i}\n${inp}` : i }, { from: 'gpt', value: out }] }
    : fmt === 'jsonl' ? { id: idx + 1, prompt: i, completion: out } : { instruction: i, input: inp, output: out };

const makeStarter = (fmt: DatasetFormat) =>
  SAMPLE.map(([i, inp, out], idx) => JSON.stringify(mkRec(fmt, i, inp, out, idx))).join('\n');

const sha256Hex = async (t: string): Promise<string | null> => {
  try {
    return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(t))), (b) =>
      b.toString(16).padStart(2, '0')
    ).join('');
  } catch { return null; }
};

export const DatasetLabTab: React.FC<DatasetLabTabProps> = ({
  lang, seqLenLimit, onToastSuccess, onToastError, onDirtyStateChange, onEmitSpec,
}) => {
  const zh = lang === 'zh';
  const dsSnap = useStore(datasetSyncStore);
  const initDraft = useMemo(() => {
    const s = makeStarter('alpaca');
    return { contentText: s, cleanText: s, format: 'alpaca' as DatasetFormat, name: 'alpaca-qlora-starter', editId: null, revision: 1, serverSha: null, inputRevision: 1 };
  }, []);
  useEffect(() => { if (!datasetSyncStore.getSnapshot().editorDraft) datasetSyncStore.setEditorDraft(initDraft); }, [initDraft]);

  const { format: fmt, name, editId, revision: rev, contentText: text, cleanText: clean, serverSha, inputRevision } = dsSnap.editorDraft ?? initDraft;
  const pd = datasetSyncStore.patchEditorDraft;
  const setText = (next: string | ((prev: string) => string)) =>
    pd({ contentText: typeof next === 'function' ? next(datasetSyncStore.getSnapshot().editorDraft?.contentText ?? '') : next }, true);

  const [sha, setSha] = useState<string | null>(null);
  const [saved, setSaved] = useState<DatasetItem[]>([]);
  const [busy, setBusy] = useState(false);
  const [flt, setFlt] = useState<{ m: FilterMode; k: string | null; ids: number[] | null }>({ m: 'all', k: null, ids: null });
  const [page, setPage] = useState(0);
  const [editLine, setEditLine] = useState<number | null>(null);
  const [draft, setDraft] = useState('');
  const [rep, setRep] = useState<DatasetQualityReport | null>(null);
  const [repRev, setRepRev] = useState(0);
  const [wBusy, setWBusy] = useState(false);
  const wRef = useRef<Worker | null>(null);
  const reqRef = useRef(0);
  const hasRepRef = useRef(false);

  useEffect(() => { onDirtyStateChange?.(text !== clean); }, [text, clean, onDirtyStateChange]);
  useEffect(() => { let ok = true; void sha256Hex(text).then((h) => ok && setSha(h)); return () => { ok = false; }; }, [text]);

  useEffect(() => {
    if (typeof Worker === 'undefined') return;
    const revSnap = inputRevision;
    const timer = window.setTimeout(() => {
      const reqId = ++reqRef.current;
      try {
        const w = (wRef.current ??= new Worker(new URL('../../sim/datasetWorker.ts', import.meta.url), { type: 'module' }));
        setWBusy(true);
        w.onerror = () => setWBusy(false);
        w.onmessage = ({ data }: MessageEvent<DatasetWorkerResponse>) => {
          if (data.reqId === reqRef.current && data.inputRevision === (datasetSyncStore.getSnapshot().editorDraft?.inputRevision ?? revSnap)) {
            if (data.report) { setRep(data.report); setRepRev(data.inputRevision); hasRepRef.current = true; }
            setWBusy(false);
          }
        };
        w.postMessage({ reqId, inputRevision: revSnap, contentText: text, format: fmt, seqLenLimit } satisfies DatasetWorkerRequest);
      } catch { setWBusy(false); }
    }, hasRepRef.current ? 180 : 0);
    return () => window.clearTimeout(timer);
  }, [text, fmt, seqLenLimit, inputRevision]);

  useEffect(() => () => { wRef.current?.terminate(); wRef.current = null; }, []);

  const refresh = useCallback(async () => {
    try { setSaved(await api.getDatasets()); } catch { /* 0-CU */ }
  }, []);
  useEffect(() => { void refresh(); }, [refresh]);

  const spans = useMemo(() => scanRawLines(text), [text]);
  const validCnt = rep?.valid_count ?? 0, errCnt = rep?.error_bucket_count ?? 0, dupIds = rep?.duplicate_source_line_ids ?? E;
  const schemaOk = validCnt > 0 && errCnt === 0;

  const filtered = useMemo(() => {
    const rows = rep?.rows ?? [];
    if (flt.m === 'all') return rows;
    const ids = flt.m === 'bucket' && flt.ids ? new Set(flt.ids) : flt.m === 'longest10' ? new Set(rep?.longest_10pct_line_ids ?? E) : null;
    return rows.filter((r) =>
      ids ? ids.has(r.source_line_id)
      : flt.m === 'errors' ? r.status !== 'valid'
      : flt.m === 'dups' ? r.is_exact_duplicate
      : flt.m === 'dup_keys' ? r.has_duplicate_keys
      : flt.m === 'low_loss' ? r.low_loss_mask_warning
      : r.truncation_warning
    );
  }, [rep, flt]);

  const pageCnt = Math.max(1, Math.ceil(filtered.length / 40));
  const safeP = Math.min(page, pageCnt - 1);
  const pageRows = filtered.slice(safeP * 40, (safeP + 1) * 40);
  const setFilter = (m: FilterMode, k: string | null = null, ids: number[] | null = null) => { setFlt({ m, k, ids }); setPage(0); };

  const dedup = () => {
    if (!dupIds.length) return;
    const ds = new Set(dupIds);
    setText(spans.filter((s) => !ds.has(s.sourceLineId)).map((s) => s.rawLine + s.breakText).join('').replace(/\r?\n$/, ''));
    onToastSuccess?.(`${tx(zh, '去重', 'Dedup')}: -${dupIds.length}`);
  };

  const saveSnap = async (): Promise<DatasetItem | null> => {
    if (busy) return null;
    const expectedRev = inputRevision, textSnap = text;
    setBusy(true);
    try {
      const n = name.trim() || 'dataset';
      const s = editId
        ? await api.updateDataset(editId, { name: n, format: fmt, content_text: textSnap, expected_sha256: serverSha ?? undefined, expected_revision: rev })
        : await api.createDataset({ name: n, format: fmt, content_text: textSnap });
      const ok = datasetSyncStore.commitEditorSaveIfRevisionMatches(expectedRev, { id: s.id, revision: s.revision ?? rev + 1, sha256: s.sha256 ?? sha, savedText: textSnap });
      void refresh();
      if (!ok) { onToastError?.(tx(zh, '内容已变更，请重试', 'Edited; retry')); return null; }
      onToastSuccess?.(`${tx(zh, '已保存', 'Saved')} ${s.name}`);
      return s;
    } catch (e) { onToastError?.(tx(zh, '保存失败', 'Save failed'), e instanceof Error ? e.message : undefined); return null; }
    finally { setBusy(false); }
  };

  const delSaved = async (ds: DatasetItem) => {
    if (busy || ds.revision == null) return;
    setBusy(true);
    try {
      await api.deleteDataset(ds.id, ds.revision);
      if (editId === ds.id) pd({ editId: null, serverSha: null });
      void refresh();
      onToastSuccess?.(`${tx(zh, '已删', 'Deleted')} ${ds.name}`);
    } catch (e) { onToastError?.(tx(zh, '删除失败', 'Delete failed'), e instanceof Error ? e.message : undefined); }
    finally { setBusy(false); }
  };

  const pills: [FilterMode, string][] = [
    ['all', `${tx(zh, '全', 'All')}(${rep?.total_lines ?? 0})`],
    ['longest10', 'Top10%'],
    ['errors', `${tx(zh, '坏', 'Bad')}(${errCnt})`],
    ['dups', `Dup(${dupIds.length})`],
    ['dup_keys', `DupK(${rep?.duplicate_key_count ?? 0})`],
    ['low_loss', `LowL(${rep?.low_loss_mask_count ?? 0})`],
    ['truncated', `>${seqLenLimit}(${rep?.truncation_count ?? 0})`],
  ];

  const kpis: [string, React.ReactNode, string?][] = [
    [tx(zh, '有效', 'Valid'), `${validCnt}/${rep?.total_lines ?? 0}`],
    [tx(zh, '错误', 'Err'), errCnt, errCnt ? 'text-sig-danger' : 'text-sig-live'],
    ['Dup', dupIds.length],
    ['DupK', rep?.duplicate_key_count ?? 0, rep?.duplicate_key_count ? 'text-sig-warn' : undefined],
    ['LowL', rep?.low_loss_mask_count ?? 0],
    [`>${seqLenLimit}`, rep?.truncation_count ?? 0, rep?.truncation_count ? 'text-sig-warn' : undefined],
  ];

  return (
    <div className="space-y-4" data-testid="dataset-lab-tab">
      <div className="lab-panel p-4 space-y-4">
        <LabPanelHead
          title={tx(zh, 'JSONL 质检与快照', 'JSONL Dataset Studio')}
          sub="heuristic · NFKC · dup-key · CRLF"
          right={<div className="flex gap-2"><LabBadge tone="warn">heuristic</LabBadge>{wBusy && <LabBadge tone="sim">Worker</LabBadge>}</div>}
        />

        <div className="grid gap-3 md:grid-cols-[1fr_auto_auto] items-end">
          <div>
            <label htmlFor="ds-name-input" className="block text-xs mb-1 text-lab-secondary">{tx(zh, '名称', 'Name')}</label>
            <input id="ds-name-input" type="text" className="lab-input" value={name} onChange={(e) => pd({ name: e.target.value })} />
          </div>
          <div className="flex flex-wrap gap-1.5">
            {FMTS.map((f) => <LabBtn key={f} active={fmt === f} mono onClick={() => pd({ format: f }, true)}>{f}</LabBtn>)}
          </div>
          <div className="flex flex-wrap gap-2">
            <LabBtn onClick={() => { const s = makeStarter(fmt); pd({ editId: null, serverSha: null, name: `${fmt}-starter`, contentText: s, cleanText: s }, true); }}>{tx(zh, '示例', 'Starter')}</LabBtn>
            <LabBtn onClick={() => triggerBlobDownload(new Blob([text], { type: 'application/x-ndjson;charset=utf-8' }), `${name || 'dataset'}.jsonl`)}>JSONL</LabBtn>
            <LabBtn v="p" disabled={busy} onClick={() => void saveSnap()}>{busy ? '...' : tx(zh, '保存', 'Save')}</LabBtn>
          </div>
        </div>

        <div className="grid gap-3 grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 border-t pt-3">
          {kpis.map(([l, v, c]) => <KpiTile key={l} label={l} value={v} valCls={c} />)}
        </div>

        {sha && (
          <LabRow className="text-xs lab-mono text-lab-muted">
            <span>SHA-256: {sha.slice(0, 24)}…</span>
            <span>{(rep?.total_estimated_tokens ?? 0).toLocaleString('en-US')} tok ({(rep?.avg_tokens_per_valid_row ?? 0).toFixed(1)}/r)</span>
          </LabRow>
        )}

        <div className="border-t pt-3">
          <DatasetHistogramSvg
            lang={lang} histogram={rep?.histogram ?? EMPTY_HIST} errorLineIds={rep?.error_source_line_ids ?? E} seqLenLimit={seqLenLimit} selectedBucketKey={flt.k}
            onSelectBucket={(k, ids) => setFilter(k ? 'bucket' : 'all', k, ids)}
          />
        </div>

        <LabRow className="pt-2">
          <div className="flex flex-wrap gap-1.5">
            {pills.map(([id, l]) => <LabBtn key={id} active={flt.m === id} onClick={() => setFilter(id)}>{l}</LabBtn>)}
          </div>
          <div className="flex gap-2">
            <LabBtn onClick={() => setText((p) => appendJsonlRecord(p, mkRec(fmt, 'NF4', '', '64-weight block scale.', spans.length)))}>+ {tx(zh, '追加', 'Add')}</LabBtn>
            <LabBtn disabled={repRev !== inputRevision || !dupIds.length} onClick={dedup}>{tx(zh, '去重', 'Dedup')}</LabBtn>
          </div>
        </LabRow>
      </div>

      <div className="grid gap-4 lg:grid-cols-[1.2fr_1fr]">
        <div className="lab-panel p-4 space-y-3">
          <LabRow className="text-xs">
            <span className="font-semibold text-lab-primary">{tx(zh, '逐行', 'Lines')} ({pageRows.length}/{filtered.length})</span>
            {pageCnt > 1 && (
              <div className="flex items-center gap-2 lab-mono">
                <LabBtn disabled={safeP === 0} onClick={() => setPage((p) => Math.max(0, p - 1))}>‹</LabBtn>
                <span>{safeP + 1}/{pageCnt}</span>
                <LabBtn disabled={safeP >= pageCnt - 1} onClick={() => setPage((p) => Math.min(pageCnt - 1, p + 1))}>›</LabBtn>
              </div>
            )}
          </LabRow>

          <div className="space-y-2 max-h-[380px] overflow-y-auto pr-1">
            {pageRows.map((r) => {
              const raw = spans[r.line_index]?.rawLine ?? '';
              const ed = editLine === r.source_line_id;
              return (
                <div key={r.source_line_id} className={`lab-elevated p-2.5 space-y-1.5 lab-rail-${r.status !== 'valid' ? 'danger' : r.has_duplicate_keys || r.truncation_warning || r.low_loss_mask_warning ? 'warn' : 'live'}`}>
                  <LabRow className="text-xs">
                    <div className="flex flex-wrap items-center gap-1.5 lab-mono">
                      <span className="font-semibold text-lab-primary">L{r.source_line_id}</span>
                      {r.status === 'valid'
                        ? <><LabBadge>~{r.total_tokens}t</LabBadge><LabBadge>ρ{(r.rho_loss * 100).toFixed(0)}%</LabBadge></>
                        : <LabBadge tone="danger">{r.status}</LabBadge>}
                      {r.has_duplicate_keys && <LabBadge tone="warn">DupK</LabBadge>}
                      {r.is_exact_duplicate && <LabBadge tone="notice">Dup L{r.duplicate_of_line_id}</LabBadge>}
                      {r.truncation_warning && <LabBadge tone="warn">Trunc</LabBadge>}
                    </div>
                    <div className="flex gap-1">
                      <LabBtn v="g" onClick={() => { if (ed) setEditLine(null); else { setEditLine(r.source_line_id); setDraft(raw); } }}>
                        {ed ? '×' : tx(zh, '编辑', 'Edit')}
                      </LabBtn>
                      <LabBtn v="g" aria-label={`Delete L${r.source_line_id}`} onClick={() => { setText((p) => deleteSingleJsonlLine(p, r.line_index)); setEditLine(null); }}>
                        <Trash2 className="h-3.5 w-3.5" />
                      </LabBtn>
                    </div>
                  </LabRow>
                  {ed ? (
                    <div className="space-y-2">
                      <textarea className="lab-textarea lab-mono text-xs" rows={3} value={draft} onChange={(e) => setDraft(e.target.value)} />
                      <LabBtn v="p" onClick={() => { setText(spliceLineAt(text, r.line_index, () => draft)); setEditLine(null); }}>{tx(zh, '应用', 'Apply')}</LabBtn>
                    </div>
                  ) : <div className="lab-mono text-xs truncate text-lab-secondary" title={raw}>{raw || '<blank>'}</div>}
                </div>
              );
            })}
          </div>
        </div>

        <div className="space-y-4">
          <div className="lab-panel p-4 space-y-2">
            <LabRow className="text-xs">
              <label htmlFor="raw-jsonl-textarea" className="font-semibold text-lab-primary">Raw JSONL (CRLF)</label>
              <LabBadge tone={schemaOk ? 'live' : 'warn'}>{schemaOk ? 'OK' : `${errCnt} err`}</LabBadge>
            </LabRow>
            <textarea id="raw-jsonl-textarea" className="lab-textarea lab-mono text-xs" rows={9} spellCheck={false} value={text} onChange={(e) => setText(e.target.value)} />
            {errCnt > 0 && <div className="lab-alert lab-alert-warn text-xs">{errCnt} {tx(zh, '行错误', 'errors')}</div>}
          </div>

          <div className="lab-panel p-4 space-y-2">
            <LabRow className="text-xs">
              <span className="font-semibold text-lab-primary">{tx(zh, '快照', 'Snapshots')} ({saved.length})</span>
              <LabBtn v="g" onClick={() => void refresh()}><RefreshCw className="h-3.5 w-3.5" /></LabBtn>
            </LabRow>
            {!saved.length ? (
              <p className="text-xs text-lab-muted">{tx(zh, '暂无', 'None')}</p>
            ) : (
              <div className="space-y-1.5 max-h-[150px] overflow-y-auto">
                {saved.map((ds) => (
                  <div key={ds.id} className="lab-elevated px-2.5 py-1.5 flex items-center justify-between gap-2 text-xs">
                    <button
                      type="button"
                      className="text-left flex-1 truncate text-lab-primary cursor-pointer bg-transparent border-0"
                      onClick={() => { const t = ds.content_text ?? ''; pd({ editId: ds.id, revision: ds.revision ?? 1, serverSha: ds.sha256, name: ds.name, format: ds.format, contentText: t, cleanText: t }, true); setFilter('all'); }}
                    >
                      <span className="font-medium">{ds.name}</span> <span className="lab-mono text-lab-muted">({ds.format}·{ds.row_count}r)</span>
                    </button>
                    <LabBtn v="g" aria-label={`Delete ${ds.name}`} onClick={() => void delSaved(ds)}><Trash2 className="h-3.5 w-3.5" /></LabBtn>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      <LabHandoffBar
        zh={zh}
        disabled={busy}
        summary={tx(zh, '绑定快照至队列 (0 CU)', 'Bind snapshot (0 CU)')}
        queueLabel={tx(zh, '发送快照 (0 CU)', 'Compile (0 CU)')}
        onEmit={(t) => {
          void (async () => {
            let id = editId, h = serverSha ?? sha;
            if (!id || text !== clean) {
              if (errCnt > 0) { onToastError?.(tx(zh, '先修复错误', 'Fix errors')); return; }
              const s = await saveSnap();
              if (!s) return;
              id = s.id; h = s.sha256;
            }
            onEmitSpec({ task_type: 'lora_finetune', dataset_id: id, dataset_sha256: h, seq_len: seqLenLimit }, t);
          })();
        }}
      />
    </div>
  );
};
