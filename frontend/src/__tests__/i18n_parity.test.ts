/// <reference types="vite/client" />
import { describe, expect, it } from 'vitest';

import { interpolateMessage } from '../i18n/contracts';

const REQUIRED_NAMESPACES = ['shell', 'cockpit', 'quota', 'admin', 'lab', 'err'] as const;

function extractPlaceholders(template: string): string[] {
  const matches = template.match(/\{([a-zA-Z0-9_]+)\}/g) ?? [];
  return Array.from(new Set(matches)).sort();
}

function flattenStringValues(obj: unknown, out: Record<string, string> = {}): Record<string, string> {
  if (!obj || typeof obj !== 'object') return out;
  for (const [k, v] of Object.entries(obj as Record<string, unknown>)) {
    if (typeof v === 'string') {
      out[k] = v;
    } else if (v && typeof v === 'object' && !Array.isArray(v)) {
      flattenStringValues(v, out);
    }
  }
  return out;
}

describe('i18n Contracts & ZH/EN Parity Gate (Blueprint Section 6.1 & G2)', () => {
  it('interpolates {param} placeholders cleanly and preserves unknown tokens', () => {
    expect(interpolateMessage('Used {used} / {cap} CU', { used: '1.20', cap: 10 })).toBe(
      'Used 1.20 / 10 CU'
    );
    expect(interpolateMessage('Plain text without params')).toBe('Plain text without params');
    expect(interpolateMessage('Keep {missing}', { other: 1 })).toBe('Keep {missing}');
  });

  it('enforces exact ZH/EN key and {param} parity across all 6 namespaces', () => {
    const zhModules = import.meta.glob<Record<string, unknown>>('../i18n/zh/*.ts', { eager: true });
    const enModules = import.meta.glob<Record<string, unknown>>('../i18n/en/*.ts', { eager: true });
    const zhPaths = Object.keys(zhModules)
      .map((p) => p.replace('../i18n/zh/', ''))
      .sort();
    const enPaths = Object.keys(enModules)
      .map((p) => p.replace('../i18n/en/', ''))
      .sort();

    if (zhPaths.length > 0 && enPaths.length > 0) {
      expect(zhPaths).toEqual(enPaths);

      const zhMap: Record<string, string> = {};
      const enMap: Record<string, string> = {};
      for (const mod of Object.values(zhModules)) {
        flattenStringValues(mod.default ?? mod, zhMap);
      }
      for (const mod of Object.values(enModules)) {
        flattenStringValues(mod.default ?? mod, enMap);
      }

      const zhKeys = Object.keys(zhMap).sort();
      const enKeys = Object.keys(enMap).sort();
      expect(zhKeys.length).toBeGreaterThan(0);
      expect(zhKeys).toEqual(enKeys);

      for (const ns of REQUIRED_NAMESPACES) {
        const hasNsKey = zhKeys.some((k) => k.startsWith(`${ns}.`));
        const hasNsFile = zhPaths.includes(`${ns}.ts`);
        expect(hasNsKey || hasNsFile, `Missing i18n namespace: ${ns}`).toBe(true);
      }

      for (const key of zhKeys) {
        const zhParams = extractPlaceholders(zhMap[key]!);
        const enParams = extractPlaceholders(enMap[key]!);
        expect(zhParams, `Placeholder mismatch for i18n key "${key}"`).toEqual(enParams);
        expect(zhMap[key]!.trim().length, `Empty ZH value for "${key}"`).toBeGreaterThan(0);
        expect(enMap[key]!.trim().length, `Empty EN value for "${key}"`).toBeGreaterThan(0);
      }
      return;
    }

    // Fallback while w3 Wave 1 split is in progress: verify legacy ../i18n.ts parity
    const legacyMods = import.meta.glob<{
      TRANSLATIONS?: Record<'zh' | 'en', Record<string, string>>;
    }>('../i18n.ts', { eager: true });
    const legacy = Object.values(legacyMods)[0];
    expect(legacy).toBeDefined();
    if (legacy?.TRANSLATIONS) {
      const zhKeys = Object.keys(legacy.TRANSLATIONS.zh).sort();
      const enKeys = Object.keys(legacy.TRANSLATIONS.en).sort();
      expect(zhKeys).toEqual(enKeys);
      for (const key of zhKeys) {
        expect(extractPlaceholders(legacy.TRANSLATIONS.zh[key]!)).toEqual(
          extractPlaceholders(legacy.TRANSLATIONS.en[key]!)
        );
      }
    }
  });
});
