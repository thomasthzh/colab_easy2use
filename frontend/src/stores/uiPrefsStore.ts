import type { AcceleratorId, Lang, RoutePath, ThemeMode } from '../types';
import type { UiPrefsState, UiPrefsStoreContract, Unsubscribe } from './contracts';

const THEME_KEY = 'colab_theme';
const LANG_KEY = 'colab_lang';

function readCookieTheme(): ThemeMode | null {
  if (typeof document === 'undefined') return null;
  const match = document.cookie.match(/(?:^|;\s*)colab_theme=(dark|light)(?:;|$)/);
  return match?.[1] === 'dark' || match?.[1] === 'light' ? match[1] : null;
}

function readCookieLang(): Lang | null {
  if (typeof document === 'undefined') return null;
  const match = document.cookie.match(/(?:^|;\s*)colab_lang=(zh|en)(?:;|$)/);
  return match?.[1] === 'zh' || match?.[1] === 'en' ? match[1] : null;
}

function writeCookie(name: string, value: string): void {
  if (typeof document === 'undefined') return;
  const secure = typeof location !== 'undefined' && location.protocol === 'https:' ? '; Secure' : '';
  document.cookie = `${name}=${encodeURIComponent(value)}; Path=/; Max-Age=31536000; SameSite=Lax${secure}`;
}

export function resolveRoutePath(pathname: string, search = ''): RoutePath {
  const params = new URLSearchParams(search);
  if (params.get('tab') === 'fleet' || pathname === '/admin' || pathname.startsWith('/admin/')) {
    return '/admin';
  }
  if (pathname === '/tools' || pathname.startsWith('/tools/')) return '/tools';
  if (pathname === '/queue' || pathname.startsWith('/queue/')) return '/queue';
  if (pathname === '/learn' || pathname.startsWith('/learn/')) return '/learn';
  if (pathname === '/analytics' || pathname.startsWith('/analytics/')) return '/analytics';
  return '/';
}

/**
 * Precedence (CONTRACT-00 §3.1): Cookie > localStorage (isolated try/catch) > default light/zh.
 * Never allows prefers-color-scheme to override default.
 */
function readInitialTheme(): ThemeMode {
  const fromCookie = readCookieTheme();
  if (fromCookie) return fromCookie;
  try {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    // privacy mode must not block Cookie read
  }
  return 'light';
}

function readInitialLang(): Lang {
  const fromCookie = readCookieLang();
  if (fromCookie) return fromCookie;
  try {
    const saved = localStorage.getItem(LANG_KEY);
    if (saved === 'en' || saved === 'zh') return saved;
  } catch {
    // privacy mode must not block Cookie read
  }
  return 'zh';
}

function applyThemeToDom(theme: ThemeMode, persist: boolean): void {
  if (typeof document === 'undefined') return;
  const root = document.documentElement;
  root.classList.remove('dark', 'light');
  root.classList.add(theme);
  root.setAttribute('data-theme', theme);
  root.style.colorScheme = theme;
  const themeMeta = document.getElementById('lab-theme-color');
  if (themeMeta) {
    themeMeta.setAttribute('content', theme === 'dark' ? '#090A0B' : '#F5F5F3');
  }
  if (!persist) return;
  try {
    localStorage.setItem(THEME_KEY, theme);
  } catch {
    // ignore
  }
  writeCookie(THEME_KEY, theme);
}

function applyLangToDom(lang: Lang, persist: boolean): void {
  if (typeof document === 'undefined') return;
  document.documentElement.setAttribute('lang', lang === 'en' ? 'en' : 'zh-CN');
  if (!persist) return;
  try {
    localStorage.setItem(LANG_KEY, lang);
  } catch {
    // ignore
  }
  writeCookie(LANG_KEY, lang);
}

function createUiPrefsStore(): UiPrefsStoreContract {
  const initialTheme = readInitialTheme();
  const initialLang = readInitialLang();
  // Hydration applies DOM attributes WITHOUT overwriting Cookie/localStorage (CONTRACT-00 §3.1)
  applyThemeToDom(initialTheme, false);
  applyLangToDom(initialLang, false);

  let state: UiPrefsState = {
    theme: initialTheme,
    lang: initialLang,
    route:
      typeof window !== 'undefined'
        ? resolveRoutePath(window.location.pathname, window.location.search)
        : '/',
    sidebarCollapsed: false,
    terminalOpen: false,
    paletteOpen: false,
    selectedAccelerator: 'L4',
  };

  const listeners = new Set<() => void>();
  const emit = () => {
    for (const fn of listeners) fn();
  };

  const setState = (patch: Partial<UiPrefsState>) => {
    let changed = false;
    for (const key of Object.keys(patch) as (keyof UiPrefsState)[]) {
      if (state[key] !== patch[key]) {
        changed = true;
        break;
      }
    }
    if (!changed) return;
    state = { ...state, ...patch };
    emit();
  };

  const syncFromExternal = () => {
    const nextTheme = readInitialTheme();
    const nextLang = readInitialLang();
    if (nextTheme !== state.theme) applyThemeToDom(nextTheme, false);
    if (nextLang !== state.lang) applyLangToDom(nextLang, false);
    setState({ theme: nextTheme, lang: nextLang });
  };

  if (typeof window !== 'undefined') {
    window.addEventListener('popstate', () => {
      const next = resolveRoutePath(window.location.pathname, window.location.search);
      setState({ route: next });
    });
    window.addEventListener('storage', (ev) => {
      if (ev.key === THEME_KEY || ev.key === LANG_KEY) syncFromExternal();
    });
    window.addEventListener('pageshow', syncFromExternal);
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'visible') syncFromExternal();
      });
    }
  }

  return {
    getSnapshot: () => state,
    subscribe(listener: () => void): Unsubscribe {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    setTheme(theme: ThemeMode) {
      applyThemeToDom(theme, true);
      setState({ theme });
    },
    setLang(lang: Lang) {
      applyLangToDom(lang, true);
      setState({ lang });
    },
    setRoute(route: RoutePath) {
      if (typeof window !== 'undefined') {
        const targetUrl = route === '/admin' ? '/?tab=fleet' : route;
        const currentUrl = `${window.location.pathname}${window.location.search}`;
        if (currentUrl !== targetUrl) {
          window.history.pushState({}, '', targetUrl);
        }
      }
      setState({ route });
    },
    setSidebarCollapsed(sidebarCollapsed: boolean) {
      setState({ sidebarCollapsed });
    },
    setTerminalOpen(terminalOpen: boolean) {
      setState({ terminalOpen });
    },
    setPaletteOpen(paletteOpen: boolean) {
      setState({ paletteOpen });
    },
    setSelectedAccelerator(selectedAccelerator: AcceleratorId) {
      setState({ selectedAccelerator });
    },
  };
}

export const uiPrefsStore = createUiPrefsStore();
