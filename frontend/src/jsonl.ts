/**
 * Token-span lossless JSONL scanner & patcher.
 * Modifies ONLY the targeted JSON value span via string slicing, preserving >53-bit integers,
 * scientific notation, key ordering, duplicate keys, CRLF breaks, and untouched turns byte-for-byte.
 */

export type JsonSpanKind = 'object' | 'array' | 'string' | 'number' | 'boolean' | 'null';

export interface JsonPropSpan {
  key: string;
  keyStart: number;
  keyEnd: number;
  value: JsonValueSpan;
}

export interface JsonValueSpan {
  kind: JsonSpanKind;
  start: number;
  end: number;
  rawToken: string;
  stringValue?: string;
  boolValue?: boolean;
  properties?: JsonPropSpan[];
  elements?: JsonValueSpan[];
}

const NUM_RE = /^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/;

export function isValidJsonNumberLiteral(raw: string): boolean {
  const s = raw.trim();
  if (!s) return false;
  const m = NUM_RE.exec(s);
  return Boolean(m && m[0].length === s.length);
}

const skipWs = (s: string, i: number): number => {
  while (i < s.length) {
    const c = s.charCodeAt(i);
    if (c === 32 || c === 9 || c === 10 || c === 13) i++;
    else break;
  }
  return i;
};

function scanStrEnd(s: string, i: number): number {
  if (s.charCodeAt(i) !== 34) return -1;
  for (let p = i + 1; p < s.length; p++) {
    const c = s.charCodeAt(p);
    if (c === 34) return p + 1;
    if (c === 92) { p++; continue; }
    if (c < 0x20) return -1;
  }
  return -1;
}

function parseJsonStr(raw: string): string | null {
  try { return JSON.parse(raw) as string; } catch { return null; }
}

function scanValue(src: string, idx: number): { span: JsonValueSpan; nextIdx: number } | null {
  const i = skipWs(src, idx);
  if (i >= src.length) return null;
  const ch = src[i];

  if (ch === '"') {
    const end = scanStrEnd(src, i);
    if (end < 0) return null;
    const rawToken = src.slice(i, end);
    const stringValue = parseJsonStr(rawToken);
    return stringValue === null ? null : { span: { kind: 'string', start: i, end, rawToken, stringValue }, nextIdx: end };
  }

  if (ch === '{' || ch === '[') {
    const isObj = ch === '{';
    const close = isObj ? '}' : ']';
    const props: JsonPropSpan[] = [];
    const elems: JsonValueSpan[] = [];
    let cur = skipWs(src, i + 1);
    if (src[cur] === close) {
      const end = cur + 1;
      return {
        span: isObj
          ? { kind: 'object', start: i, end, rawToken: src.slice(i, end), properties: props }
          : { kind: 'array', start: i, end, rawToken: src.slice(i, end), elements: elems },
        nextIdx: end,
      };
    }
    while (cur < src.length) {
      if (isObj) {
        cur = skipWs(src, cur);
        if (src[cur] !== '"') return null;
        const keyEnd = scanStrEnd(src, cur);
        if (keyEnd < 0) return null;
        const key = parseJsonStr(src.slice(cur, keyEnd));
        if (key === null) return null;
        const keyStart = cur;
        cur = skipWs(src, keyEnd);
        if (src[cur] !== ':') return null;
        const vr = scanValue(src, cur + 1);
        if (!vr) return null;
        props.push({ key, keyStart, keyEnd, value: vr.span });
        cur = skipWs(src, vr.nextIdx);
      } else {
        const er = scanValue(src, cur);
        if (!er) return null;
        elems.push(er.span);
        cur = skipWs(src, er.nextIdx);
      }
      if (src[cur] === ',') { cur++; continue; }
      if (src[cur] === close) {
        const end = cur + 1;
        return {
          span: isObj
            ? { kind: 'object', start: i, end, rawToken: src.slice(i, end), properties: props }
            : { kind: 'array', start: i, end, rawToken: src.slice(i, end), elements: elems },
          nextIdx: end,
        };
      }
      return null;
    }
    return null;
  }

  for (const [lit, kind, boolValue] of [
    ['true', 'boolean', true],
    ['false', 'boolean', false],
    ['null', 'null', undefined],
  ] as const) {
    if (src.startsWith(lit, i)) {
      const end = i + lit.length;
      return { span: { kind, start: i, end, rawToken: lit, ...(boolValue !== undefined ? { boolValue } : {}) }, nextIdx: end };
    }
  }

  const m = NUM_RE.exec(src.slice(i));
  if (m && m[0].length > 0) {
    const end = i + m[0].length;
    return { span: { kind: 'number', start: i, end, rawToken: m[0] }, nextIdx: end };
  }
  return null;
}

export function parseJsonObjectLine(rawLine: string): JsonValueSpan | null {
  const res = scanValue(rawLine, 0);
  if (!res || res.span.kind !== 'object') return null;
  return skipWs(rawLine, res.nextIdx) === rawLine.length ? res.span : null;
}

export function findPropSpan(objSpan: JsonValueSpan, key: string): JsonPropSpan | undefined {
  const props = objSpan.properties ?? [];
  for (let i = props.length - 1; i >= 0; i--) {
    if (props[i]!.key === key) return props[i];
  }
  return undefined;
}

export function hasDuplicateKeys(span: JsonValueSpan): boolean {
  if (span.kind === 'object') {
    const seen = new Set<string>();
    for (const p of span.properties ?? []) {
      if (seen.has(p.key) || hasDuplicateKeys(p.value)) return true;
      seen.add(p.key);
    }
  } else if (span.kind === 'array') {
    for (const el of span.elements ?? []) {
      if (hasDuplicateKeys(el)) return true;
    }
  }
  return false;
}

export function hasDuplicateKeysInRawLine(rawLine: string): boolean {
  const span = parseJsonObjectLine(rawLine);
  return span ? hasDuplicateKeys(span) : false;
}

export interface RawLineSpan {
  lineIndex: number;
  sourceLineId: number;
  start: number;
  end: number;
  nextLineStart: number;
  rawLine: string;
  breakText: string;
}

export function scanRawLines(doc: string): RawLineSpan[] {
  const spans: RawLineSpan[] = [];
  let i = 0, lineIndex = 0;
  while (i <= doc.length) {
    const start = i;
    while (i < doc.length && doc.charCodeAt(i) !== 10 && doc.charCodeAt(i) !== 13) i++;
    const end = i;
    let breakText = '';
    if (i < doc.length) {
      if (doc.charCodeAt(i) === 13 && doc.charCodeAt(i + 1) === 10) { breakText = '\r\n'; i += 2; }
      else { breakText = doc[i]!; i++; }
    }
    spans.push({ lineIndex, sourceLineId: lineIndex + 1, start, end, nextLineStart: i, rawLine: doc.slice(start, end), breakText });
    lineIndex++;
    if (!breakText) break;
  }
  return spans;
}

export function spliceLineAt(fullDoc: string, lineIndex: number, transformLine: (origLine: string) => string): string {
  const target = scanRawLines(fullDoc)[lineIndex];
  return target ? fullDoc.slice(0, target.start) + transformLine(target.rawLine) + fullDoc.slice(target.end) : fullDoc;
}

export function deleteSingleJsonlLine(raw: string, lineIndex: number): string {
  const entries = scanRawLines(raw);
  const target = entries[lineIndex];
  if (!target) return raw;
  if (target.breakText) return raw.slice(0, target.start) + raw.slice(target.nextLineStart);
  return lineIndex > 0 ? raw.slice(0, entries[lineIndex - 1]!.end) + raw.slice(target.end) : '';
}

export function appendJsonlRecord(raw: string, newObj: Record<string, unknown>): string {
  const s = JSON.stringify(newObj);
  if (!raw.trim()) return s;
  const eol = raw.includes('\r\n') ? '\r\n' : '\n';
  return raw.endsWith('\n') || raw.endsWith('\r') ? `${raw}${s}` : `${raw}${eol}${s}`;
}

function spliceObjectField(rawLine: string, obj: JsonValueSpan, key: string, rawVal: string): string {
  const existing = findPropSpan(obj, key);
  if (existing) return rawLine.slice(0, existing.value.start) + rawVal + rawLine.slice(existing.value.end);
  const props = obj.properties ?? [];
  const pair = `${JSON.stringify(key)}: ${rawVal}`;
  if (!props.length) {
    const closeIdx = rawLine.lastIndexOf('}', obj.end - 1);
    return closeIdx < 0 ? rawLine : rawLine.slice(0, closeIdx) + pair + rawLine.slice(closeIdx);
  }
  const last = props[props.length - 1]!;
  return rawLine.slice(0, last.value.end) + `, ${pair}` + rawLine.slice(last.value.end);
}

export function patchObjectPropertyByIndex(
  rawLine: string,
  propIndex: number,
  expectedKey: string,
  newRawValueToken: string
): string {
  const root = parseJsonObjectLine(rawLine);
  if (!root) return rawLine;
  const target = root.properties?.[propIndex];
  if (target && target.key === expectedKey) {
    return rawLine.slice(0, target.value.start) + newRawValueToken + rawLine.slice(target.value.end);
  }
  return spliceObjectField(rawLine, root, expectedKey, newRawValueToken);
}

export function patchObjectPropertyRawToken(rawLine: string, targetKey: string, newRawValueToken: string): string {
  const root = parseJsonObjectLine(rawLine);
  return root ? spliceObjectField(rawLine, root, targetKey, newRawValueToken) : rawLine;
}

export function patchShareGptTurnField(
  rawLine: string,
  turnIndex: number,
  fieldKey: string,
  newStringVal: string
): string {
  const root = parseJsonObjectLine(rawLine);
  const convProp = root ? findPropSpan(root, 'conversations') : undefined;
  const turnSpan = convProp?.value.kind === 'array' ? convProp.value.elements?.[turnIndex] : undefined;
  if (!turnSpan || turnSpan.kind !== 'object') return rawLine;
  return spliceObjectField(rawLine, turnSpan, fieldKey, JSON.stringify(newStringVal));
}

export function appendShareGptTurn(
  rawLine: string,
  roleKey: 'from' | 'role',
  valKey: 'value' | 'content',
  roleVal: string,
  textVal: string
): string {
  const root = parseJsonObjectLine(rawLine);
  const convProp = root ? findPropSpan(root, 'conversations') : undefined;
  if (!convProp || convProp.value.kind !== 'array') return rawLine;
  const turnJson = JSON.stringify({ [roleKey]: roleVal, [valKey]: textVal });
  const elems = convProp.value.elements ?? [];
  if (!elems.length) {
    const closeIdx = rawLine.lastIndexOf(']', convProp.value.end - 1);
    return closeIdx < 0 ? rawLine : rawLine.slice(0, closeIdx) + turnJson + rawLine.slice(closeIdx);
  }
  const last = elems[elems.length - 1]!;
  return rawLine.slice(0, last.end) + `, ${turnJson}` + rawLine.slice(last.end);
}
