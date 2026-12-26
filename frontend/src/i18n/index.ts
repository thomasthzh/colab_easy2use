/**
 * Lazy single-locale i18n loader (Blueprint Section 6.1).
 * Only the active locale chunk (`i18n-zh` or `i18n-en`) is dynamically imported,
 * keeping the inactive locale at strictly 0 B on initial `/` load.
 */

import { useEffect, useState } from 'react';
import type { Lang } from '../types';
import {
  interpolateMessage,
  type I18nCatalog,
  type I18nKey,
  type I18nNamespace,
  type I18nNamespaceMap,
} from './contracts';

export type { I18nCatalog, I18nKey, I18nNamespace, I18nNamespaceMap };
export type TranslationDict = I18nCatalog;
export { interpolateMessage };

const catalogCache: Partial<Record<Lang, I18nCatalog>> = {};
const inflightLoads: Partial<Record<Lang, Promise<I18nCatalog>>> = {};

export async function loadLocale(lang: Lang): Promise<I18nCatalog> {
  const cached = catalogCache[lang];
  if (cached) return cached;

  const existing = inflightLoads[lang];
  if (existing) return existing;

  const promise = (
    lang === 'en' ? import('./en/index') : import('./zh/index')
  ).then(
    (mod) => {
      catalogCache[lang] = mod.default;
      delete inflightLoads[lang];
      return mod.default;
    },
    (err) => {
      delete inflightLoads[lang];
      throw err;
    }
  );

  inflightLoads[lang] = promise;
  return promise;
}

export function getCachedCatalog(lang: Lang): I18nCatalog | null {
  return catalogCache[lang] ?? null;
}

export function translate(
  catalog: I18nCatalog | null,
  key: I18nKey,
  params?: Record<string, string | number>
): string {
  const raw = catalog?.[key] ?? key;
  return interpolateMessage(raw, params);
}

export function useI18n(lang: Lang): {
  catalog: I18nCatalog | null;
  ready: boolean;
  t: (key: I18nKey, params?: Record<string, string | number>) => string;
} {
  const [catalog, setCatalog] = useState<I18nCatalog | null>(() => getCachedCatalog(lang));

  useEffect(() => {
    let cancelled = false;
    const cached = getCachedCatalog(lang);
    if (cached) {
      setCatalog(cached);
      return;
    }
    void loadLocale(lang).then((loaded) => {
      if (!cancelled) {
        setCatalog(loaded);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [lang]);

  return {
    catalog,
    ready: catalog !== null,
    t: (key: I18nKey, params?: Record<string, string | number>) =>
      translate(catalog, key, params),
  };
}
