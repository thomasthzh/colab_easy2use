/**
 * Token-span lossless JSONL scanner & patcher.
 *
 * Modifies ONLY the targeted JSON value span in a single JSONL line via string slicing,
 * preserving >53-bit integers (e.g. 9007199254740993), scientific notation, booleans,
 * nulls, key ordering, multiline escapes, and untouched conversation turns byte-for-byte.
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

const NUMBER_TOKEN_RE = /^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/;

export function isValidJsonNumberLiteral(raw: string): boolean {
  const trimmed = raw.trim();
  if (!trimmed) return false;
  const m = NUMBER_TOKEN_RE.exec(trimmed);
  return Boolean(m && m[0].length === trimmed.length);
}

function skipWs(src: string, idx: number): number {
  let i = idx;
  while (i < src.length) {
    const c = src.charCodeAt(i);
    if (c === 32 || c === 9 || c === 10 || c === 13) {
      i += 1;
    } else {
      break;
    }
  }
  return i;
}

function scanStringEnd(src: string, startQuoteIdx: number): number {
  if (src.charCodeAt(startQuoteIdx) !== 34) return -1;
  let i = startQuoteIdx + 1;
  while (i < src.length) {
    const ch = src.charCodeAt(i);
    if (ch === 34) {
      return i + 1;
    }
    if (ch === 92) {
      // Backslash escape
      i += 2;
      continue;
    }
    if (ch < 0x20) {
      return -1;
    }
    i += 1;
  }
  return -1;
}

function scanValue(src: string, startIdx: number): { span: JsonValueSpan; nextIdx: number } | null {
  const i = skipWs(src, startIdx);
  if (i >= src.length) return null;
  const ch = src[i];

  if (ch === '"') {
    const end = scanStringEnd(src, i);
    if (end === -1) return null;
    const rawToken = src.slice(i, end);
    let stringValue = '';
    try {
      stringValue = JSON.parse(rawToken) as string;
    } catch {
      return null;
    }
    return {
      span: { kind: 'string', start: i, end, rawToken, stringValue },
      nextIdx: end,
    };
  }

  if (ch === '{') {
    const properties: JsonPropSpan[] = [];
    let cur = skipWs(src, i + 1);
    if (cur < src.length && src[cur] === '}') {
      const end = cur + 1;
      return {
        span: { kind: 'object', start: i, end, rawToken: src.slice(i, end), properties },
        nextIdx: end,
      };
    }
    while (cur < src.length) {
      cur = skipWs(src, cur);
      if (src[cur] !== '"') return null;
      const keyEnd = scanStringEnd(src, cur);
      if (keyEnd === -1) return null;
      let decodedKey = '';
      try {
        decodedKey = JSON.parse(src.slice(cur, keyEnd)) as string;
      } catch {
        return null;
      }
      const keyStart = cur;
      cur = skipWs(src, keyEnd);
      if (src[cur] !== ':') return null;
      const valRes = scanValue(src, cur + 1);
      if (!valRes) return null;
      properties.push({
        key: decodedKey,
        keyStart,
        keyEnd,
        value: valRes.span,
      });
      cur = skipWs(src, valRes.nextIdx);
      if (src[cur] === ',') {
        cur += 1;
        continue;
      }
      if (src[cur] === '}') {
        const end = cur + 1;
        return {
          span: { kind: 'object', start: i, end, rawToken: src.slice(i, end), properties },
          nextIdx: end,
        };
      }
      return null;
    }
    return null;
  }

  if (ch === '[') {
    const elements: JsonValueSpan[] = [];
    let cur = skipWs(src, i + 1);
    if (cur < src.length && src[cur] === ']') {
      const end = cur + 1;
      return {
        span: { kind: 'array', start: i, end, rawToken: src.slice(i, end), elements },
        nextIdx: end,
      };
    }
    while (cur < src.length) {
      const elemRes = scanValue(src, cur);
      if (!elemRes) return null;
      elements.push(elemRes.span);
      cur = skipWs(src, elemRes.nextIdx);
      if (src[cur] === ',') {
        cur += 1;
        continue;
      }
      if (src[cur] === ']') {
        const end = cur + 1;
        return {
          span: { kind: 'array', start: i, end, rawToken: src.slice(i, end), elements },
          nextIdx: end,
        };
      }
      return null;
    }
    return null;
  }

  if (src.startsWith('true', i)) {
    const end = i + 4;
    return {
      span: { kind: 'boolean', start: i, end, rawToken: 'true', boolValue: true },
      nextIdx: end,
    };
  }

  if (src.startsWith('false', i)) {
    const end = i + 5;
    return {
      span: { kind: 'boolean', start: i, end, rawToken: 'false', boolValue: false },
      nextIdx: end,
    };
  }

  if (src.startsWith('null', i)) {
    const end = i + 4;
    return {
      span: { kind: 'null', start: i, end, rawToken: 'null' },
      nextIdx: end,
    };
  }

  const numMatch = NUMBER_TOKEN_RE.exec(src.slice(i));
  if (numMatch && numMatch[0].length > 0) {
    const rawToken = numMatch[0];
    const end = i + rawToken.length;
    return {
      span: { kind: 'number', start: i, end, rawToken },
      nextIdx: end,
    };
  }

  return null;
}

export function parseJsonObjectLine(rawLine: string): JsonValueSpan | null {
  const res = scanValue(rawLine, 0);
  if (!res || res.span.kind !== 'object') return null;
  const trailing = skipWs(rawLine, res.nextIdx);
  if (trailing !== rawLine.length) return null;
  return res.span;
}

export function findPropSpan(
  objSpan: JsonValueSpan,
  key: string
): JsonPropSpan | undefined {
  const props = objSpan.properties ?? [];
  for (let i = props.length - 1; i >= 0; i--) {
    if (props[i]!.key === key) {
      return props[i];
    }
  }
  return undefined;
}

export function hasDuplicateKeys(objSpan: JsonValueSpan): boolean {
  const props = objSpan.properties ?? [];
  const seen = new Set<string>();
  for (const p of props) {
    if (seen.has(p.key)) return true;
    seen.add(p.key);
  }
  return false;
}

/**
 * Splices ONLY the exact `propIndex` property value span inside `rawLine`.
 * Preserves duplicate keys (e.g. `{"output":true,"output":9007199254740993}`) without touching sibling occurrences!
 */
export function patchObjectPropertyByIndex(
  rawLine: string,
  propIndex: number,
  expectedKey: string,
  newRawValueToken: string
): string {
  const root = parseJsonObjectLine(rawLine);
  if (!root) return rawLine;
  const props = root.properties ?? [];
  const target = props[propIndex];
  if (target && target.key === expectedKey) {
    return (
      rawLine.slice(0, target.value.start) +
      newRawValueToken +
      rawLine.slice(target.value.end)
    );
  }
  return patchObjectPropertyRawToken(rawLine, expectedKey, newRawValueToken);
}

/**
 * Splices ONLY the raw JSON value token for `targetKey` inside `rawLine`.
 * Every untouched property (including >53-bit integers, booleans, nested metadata)
 * remains byte-for-byte identical.
 */
export function patchObjectPropertyRawToken(
  rawLine: string,
  targetKey: string,
  newRawValueToken: string
): string {
  const root = parseJsonObjectLine(rawLine);
  if (!root) return rawLine;

  const existing = findPropSpan(root, targetKey);
  if (existing) {
    return (
      rawLine.slice(0, existing.value.start) +
      newRawValueToken +
      rawLine.slice(existing.value.end)
    );
  }

  const props = root.properties ?? [];
  const encodedPair = `${JSON.stringify(targetKey)}: ${newRawValueToken}`;
  if (props.length === 0) {
    const closeBraceIdx = rawLine.lastIndexOf('}', root.end - 1);
    if (closeBraceIdx === -1) return rawLine;
    return rawLine.slice(0, closeBraceIdx) + encodedPair + rawLine.slice(closeBraceIdx);
  }

  const lastProp = props[props.length - 1]!;
  return (
    rawLine.slice(0, lastProp.value.end) +
    `, ${encodedPair}` +
    rawLine.slice(lastProp.value.end)
  );
}

export function patchShareGptTurnField(
  rawLine: string,
  turnIndex: number,
  fieldKey: string,
  newStringVal: string
): string {
  const root = parseJsonObjectLine(rawLine);
  if (!root) return rawLine;
  const convProp = findPropSpan(root, 'conversations');
  if (!convProp || convProp.value.kind !== 'array') return rawLine;
  const turnSpan = convProp.value.elements?.[turnIndex];
  if (!turnSpan || turnSpan.kind !== 'object') return rawLine;

  const targetField = findPropSpan(turnSpan, fieldKey);
  const encodedVal = JSON.stringify(newStringVal);
  if (targetField) {
    return (
      rawLine.slice(0, targetField.value.start) +
      encodedVal +
      rawLine.slice(targetField.value.end)
    );
  }

  const turnProps = turnSpan.properties ?? [];
  const encodedPair = `${JSON.stringify(fieldKey)}: ${encodedVal}`;
  if (turnProps.length === 0) {
    const closeIdx = rawLine.lastIndexOf('}', turnSpan.end - 1);
    if (closeIdx === -1) return rawLine;
    return rawLine.slice(0, closeIdx) + encodedPair + rawLine.slice(closeIdx);
  }
  const lastTurnProp = turnProps[turnProps.length - 1]!;
  return (
    rawLine.slice(0, lastTurnProp.value.end) +
    `, ${encodedPair}` +
    rawLine.slice(lastTurnProp.value.end)
  );
}

export function appendShareGptTurn(
  rawLine: string,
  roleKey: 'from' | 'role',
  valKey: 'value' | 'content',
  roleVal: string,
  textVal: string
): string {
  const root = parseJsonObjectLine(rawLine);
  if (!root) return rawLine;
  const convProp = findPropSpan(root, 'conversations');
  if (!convProp || convProp.value.kind !== 'array') return rawLine;

  const newTurnJson = JSON.stringify({ [roleKey]: roleVal, [valKey]: textVal });
  const elems = convProp.value.elements ?? [];
  if (elems.length === 0) {
    const closeBracket = rawLine.lastIndexOf(']', convProp.value.end - 1);
    if (closeBracket === -1) return rawLine;
    return rawLine.slice(0, closeBracket) + newTurnJson + rawLine.slice(closeBracket);
  }
  const lastElem = elems[elems.length - 1]!;
  return (
    rawLine.slice(0, lastElem.end) +
    `, ${newTurnJson}` +
    rawLine.slice(lastElem.end)
  );
}
