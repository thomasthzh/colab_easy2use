import { scanRawLines } from '../jsonl';
import type { DatasetFormat, EvidenceLevel } from '../types';

export interface HeuristicTokenResult {
  n_cjk: number; n_word: number; n_sym: number; n_other: number; raw_score: number; estimated_tokens: number; evidence_level: EvidenceLevel;
}

const CJK_RE = /[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]/g;
const WORD_RE = /[A-Za-z0-9_]+/g;
const SYM_RE = /[!-/:-@[-`{-~]/g;

export function estimateHeuristicTokens(text: string): HeuristicTokenResult {
  const n_cjk = text ? (text.match(CJK_RE) ?? []).length : 0;
  const n_word = text ? (text.match(WORD_RE) ?? []).length : 0;
  const n_sym = text ? (text.match(SYM_RE) ?? []).length : 0;
  const n_other = text ? (text.replace(CJK_RE, '').replace(WORD_RE, '').replace(SYM_RE, '').match(/\S/gu) ?? []).length : 0;
  const raw_score = 1.15 * n_cjk + 1.32 * n_word + 0.45 * n_sym + 1.6 * n_other;
  return { n_cjk, n_word, n_sym, n_other, raw_score, estimated_tokens: Math.ceil(raw_score), evidence_level: 'heuristic' };
}

export function percentileLinear(sortedVals: readonly number[], p: number): number {
  if (!sortedVals.length) return 0;
  const idx = (sortedVals.length - 1) * p, lo = Math.floor(idx), hi = Math.ceil(idx), a = sortedVals[lo] ?? 0;
  return lo === hi ? a : a + ((sortedVals[hi] ?? 0) - a) * (idx - lo);
}

export interface HistogramBin { min: number; max: number; count: number; source_line_ids: number[]; }
export interface HistogramResult {
  n: number; q1: number; q3: number; iqr: number; bin_width: number; bin_count: number; fallback_used: boolean; has_nan: boolean; bins: HistogramBin[];
}

export function computeFreedmanDiaconisHistogram(samples: readonly { length: number; source_line_id: number }[]): HistogramResult {
  const n = samples.length;
  const sorted = samples.map((s) => s.length).sort((a, b) => a - b);
  const minV = sorted[0] ?? 0, maxV = sorted[n - 1] ?? 0;
  const q1 = percentileLinear(sorted, 0.25), q3 = percentileLinear(sorted, 0.75), iqr = q3 - q1;
  const fb = n < 4 || iqr <= 0 || maxV <= minV;
  let bw = n ? 1 : 0, bc = n ? 1 : 0;
  if (n) {
    if (fb) {
      if (maxV > minV) {
        bc = Math.max(1, Math.min(new Set(sorted).size, Math.ceil(Math.log2(n) + 1), 16));
        bw = (maxV - minV) / bc;
      }
    } else {
      bw = 2 * iqr * Math.pow(n, -1 / 3);
      bc = Math.max(1, Math.min(64, Math.ceil((maxV - minV) / bw)));
    }
  }
  const bins: HistogramBin[] = Array.from({ length: bc }, (_, b) => {
    const lo = minV + b * bw;
    return { min: lo, max: b === bc - 1 ? Math.max(maxV, lo + bw) : minV + (b + 1) * bw, count: 0, source_line_ids: [] };
  });
  for (const s of samples) {
    let i = bc === 1 ? 0 : Math.floor((s.length - minV) / bw);
    if (!Number.isFinite(i) || i < 0) i = 0;
    else if (i >= bc) i = bc - 1;
    bins[i]!.count++;
    bins[i]!.source_line_ids.push(s.source_line_id);
  }
  return { n, q1, q3, iqr, bin_width: bw, bin_count: bc, fallback_used: fb, has_nan: !Number.isFinite(q1 + q3 + iqr + bw), bins };
}

export const normalizeNfkcKey = (s: string) => s.normalize('NFKC').trim().replace(/\s+/g, ' ').toLowerCase();

export interface RowQualityRecord {
  source_line_id: number; line_index: number; status: 'valid' | 'blank' | 'malformed'; error_reason?: string;
  has_duplicate_keys: boolean; prompt_tokens: number; output_tokens: number; total_tokens: number; rho_loss: number;
  low_loss_mask_warning: boolean; truncation_warning: boolean; is_exact_duplicate: boolean; is_normalized_duplicate: boolean;
  duplicate_of_line_id: number | null; normalized_key: string | null;
}

export interface DatasetQualityReport {
  total_lines: number; valid_count: number; blank_count: number; malformed_count: number; error_bucket_count: number;
  duplicate_key_count: number; unique_count: number; exact_duplicate_count: number; normalized_duplicate_count: number;
  low_loss_mask_count: number; truncation_count: number; total_estimated_tokens: number; avg_tokens_per_valid_row: number;
  valid_source_line_ids: number[]; error_source_line_ids: number[]; blank_source_line_ids: number[];
  malformed_source_line_ids: number[]; duplicate_source_line_ids: number[]; exact_duplicate_line_ids: number[];
  normalized_duplicate_line_ids: number[]; kept_source_line_ids: number[];
  longest_10pct_line_ids: number[]; zero_length_in_valid_histogram: boolean; histogram: HistogramResult;
  rows: RowQualityRecord[]; evidence_level: EvidenceLevel;
}

function hasDupKeys(s: string): boolean {
  const stk: (Set<string> | null)[] = [];
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c === 34) {
      const st = i++;
      while (i < s.length && s.charCodeAt(i) !== 34) i += s.charCodeAt(i) === 92 ? 2 : 1;
      const top = stk[stk.length - 1];
      if (top) {
        let j = i + 1;
        while (j < s.length && s.charCodeAt(j) <= 32) j++;
        if (s.charCodeAt(j) === 58) {
          const k = JSON.parse(s.slice(st, i + 1)) as string;
          if (top.has(k)) return true;
          top.add(k);
        }
      }
    } else if (c === 123) stk.push(new Set());
    else if (c === 91) stk.push(null);
    else if (c === 125 || c === 93) stk.pop();
  }
  return false;
}

function schemaErr(o: Record<string, unknown>, fmt: DatasetFormat): string | null {
  if (fmt === 'jsonl') return Object.keys(o).length ? null : 'empty_object';
  if (fmt === 'alpaca') {
    if (typeof o.instruction !== 'string' || !o.instruction.trim()) return 'missing_instruction';
    if (typeof o.output !== 'string' || !o.output.trim()) return 'missing_output';
    if (o.input !== undefined && o.input !== null && typeof o.input !== 'string') return 'invalid_input';
    return null;
  }
  if (fmt === 'sharegpt') {
    const c = o.conversations;
    if (!Array.isArray(c) || c.length < 2) return 'sharegpt_min_2_turns';
    for (const t of c) {
      if (!t || typeof t !== 'object' || Array.isArray(t)) return 'invalid_turn';
      const r = 'from' in t ? (t as Record<string, unknown>).from : (t as Record<string, unknown>).role;
      const v = 'value' in t ? (t as Record<string, unknown>).value : (t as Record<string, unknown>).content;
      if (typeof r !== 'string' || !r.trim() || typeof v !== 'string' || !v.trim()) return 'invalid_turn_fields';
    }
    return null;
  }
  return 'unsupported_format';
}

function extractPO(o: Record<string, unknown>, fmt: DatasetFormat) {
  if (fmt === 'alpaca') {
    const i = typeof o.instruction === 'string' ? o.instruction : '';
    const x = typeof o.input === 'string' ? o.input : '';
    const out = typeof o.output === 'string' ? o.output : '';
    return { p: x ? `${i}\n${x}` : i, o: out, k: (x ? [i, x, out] : [i, out]).map(normalizeNfkcKey).join('\n') };
  }
  if (fmt === 'sharegpt' && Array.isArray(o.conversations)) {
    const ps: string[] = [], os: string[] = [];
    for (const u of o.conversations) {
      if (!u || typeof u !== 'object') continue;
      const t = u as Record<string, unknown>;
      const r = String('from' in t ? t.from : (t.role ?? '')).toLowerCase();
      (r === 'gpt' || r === 'assistant' || r === 'model' ? os : ps).push(String('value' in t ? t.value : (t.content ?? '')));
    }
    const p = ps.join('\n'), out = os.join('\n');
    return { p, o: out, k: `${normalizeNfkcKey(p)}\n${normalizeNfkcKey(out)}` };
  }
  const p = String(o.prompt ?? o.instruction ?? ''), out = String(o.completion ?? o.output ?? o.response ?? '');
  return { p: p || JSON.stringify(o), o: out, k: p || out ? `${normalizeNfkcKey(p)}\n${normalizeNfkcKey(out)}` : normalizeNfkcKey(JSON.stringify(o)) };
}

function mkRow(
  source_line_id: number, line_index: number, status: 'valid' | 'blank' | 'malformed',
  over?: Partial<RowQualityRecord>
): RowQualityRecord {
  return {
    source_line_id, line_index, status, has_duplicate_keys: false, prompt_tokens: 0, output_tokens: 0, total_tokens: 0,
    rho_loss: 0, low_loss_mask_warning: false, truncation_warning: false, is_exact_duplicate: false, is_normalized_duplicate: false,
    duplicate_of_line_id: null, normalized_key: null, ...over,
  };
}

export function analyzeDatasetQuality(contentText: string, format: DatasetFormat, seqLenLimit: number): DatasetQualityReport {
  const spans = scanRawLines(contentText);
  const last = spans[spans.length - 1];
  const eff = spans.length === 1 && !spans[0]!.rawLine && !spans[0]!.breakText
    ? []
    : spans.length > 1 && last && !last.rawLine && !last.breakText
      ? spans.slice(0, -1)
      : spans;
  const rows: RowQualityRecord[] = [];
  const validIds: number[] = [], errIds: number[] = [], blankIds: number[] = [], malIds: number[] = [];
  const dupIds: number[] = [], exactDupIds: number[] = [], normDupIds: number[] = [], keptIds: number[] = [];
  const samples: { length: number; source_line_id: number }[] = [];
  const seen = new Map<string, number>(), seenRaw = new Map<string, number>();
  let dkCnt = 0, lowCnt = 0, trCnt = 0, tokSum = 0;

  for (const e of eff) {
    const tr = e.rawLine.trim();
    if (!tr) {
      blankIds.push(e.sourceLineId); errIds.push(e.sourceLineId);
      rows.push(mkRow(e.sourceLineId, e.lineIndex, 'blank', { error_reason: 'blank_line' }));
      continue;
    }
    let parsed: unknown = null;
    try { parsed = JSON.parse(tr); } catch { /* malformed */ }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      malIds.push(e.sourceLineId); errIds.push(e.sourceLineId);
      rows.push(mkRow(e.sourceLineId, e.lineIndex, 'malformed', { error_reason: 'invalid_json_object' }));
      continue;
    }
    const obj = parsed as Record<string, unknown>;
    const se = schemaErr(obj, format);
    if (se) {
      malIds.push(e.sourceLineId); errIds.push(e.sourceLineId);
      rows.push(mkRow(e.sourceLineId, e.lineIndex, 'malformed', { error_reason: se }));
      continue;
    }
    const dk = hasDupKeys(tr);
    if (dk) dkCnt++;
    const { p, o, k } = extractPO(obj, format);
    const pt = estimateHeuristicTokens(p).estimated_tokens, ot = estimateHeuristicTokens(o).estimated_tokens;
    const tot = Math.max(1, pt + ot), rho = pt + ot > 0 ? ot / (pt + ot) : 0;
    const low = o.length > 0 ? rho < 0.15 : format !== 'jsonl', trunc = tot > seqLenLimit;
    if (low) lowCnt++;
    if (trunc) trCnt++;
    const rawK = `${p}\0${o}`, firstRaw = seenRaw.get(rawK), firstNorm = seen.get(k);
    const isExact = firstRaw !== undefined, isNormOnly = !isExact && firstNorm !== undefined;
    const isDup = isExact || isNormOnly;
    if (isExact) { dupIds.push(e.sourceLineId); exactDupIds.push(e.sourceLineId); }
    else if (isNormOnly) { dupIds.push(e.sourceLineId); normDupIds.push(e.sourceLineId); }
    else { seen.set(k, e.sourceLineId); seenRaw.set(rawK, e.sourceLineId); keptIds.push(e.sourceLineId); }
    validIds.push(e.sourceLineId);
    samples.push({ length: tot, source_line_id: e.sourceLineId });
    tokSum += tot;
    rows.push(mkRow(e.sourceLineId, e.lineIndex, 'valid', {
      has_duplicate_keys: dk, prompt_tokens: pt, output_tokens: ot, total_tokens: tot, rho_loss: rho,
      low_loss_mask_warning: low, truncation_warning: trunc, is_exact_duplicate: isDup, is_normalized_duplicate: isNormOnly,
      duplicate_of_line_id: (firstRaw ?? firstNorm) ?? null, normalized_key: k,
    }));
  }

  return {
    total_lines: eff.length, valid_count: validIds.length, blank_count: blankIds.length, malformed_count: malIds.length,
    error_bucket_count: errIds.length, duplicate_key_count: dkCnt, unique_count: keptIds.length,
    exact_duplicate_count: exactDupIds.length, normalized_duplicate_count: normDupIds.length,
    low_loss_mask_count: lowCnt, truncation_count: trCnt, total_estimated_tokens: tokSum,
    avg_tokens_per_valid_row: validIds.length ? tokSum / validIds.length : 0,
    valid_source_line_ids: validIds, error_source_line_ids: errIds, blank_source_line_ids: blankIds,
    malformed_source_line_ids: malIds, duplicate_source_line_ids: dupIds, exact_duplicate_line_ids: exactDupIds,
    normalized_duplicate_line_ids: normDupIds, kept_source_line_ids: keptIds,
    longest_10pct_line_ids: samples.length ? [...samples].sort((a, b) => b.length - a.length).slice(0, Math.max(1, Math.ceil(samples.length * 0.1))).map((s) => s.source_line_id) : [],
    zero_length_in_valid_histogram: samples.some((s) => s.length <= 0),
    histogram: computeFreedmanDiaconisHistogram(samples), rows, evidence_level: 'heuristic',
  };
}
