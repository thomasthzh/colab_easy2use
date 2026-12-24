import React, { useState } from 'react';
import { ExternalLink, Eye, EyeOff, KeyRound, Languages, Moon, ShieldCheck, Sun } from 'lucide-react';
import { ApiClientError, api } from '../api';
import type { TranslationDict } from '../i18n';
import type { Lang, ThemeMode } from '../types';

interface TokenLoginViewProps {
  t: TranslationDict;
  theme: ThemeMode;
  lang: Lang;
  authMode?: string | null;
  externalLoginUrl?: string | null;
  onToggleTheme: () => void;
  onToggleLang: () => void;
  onAuthenticated: () => void;
}

export const TokenLoginView: React.FC<TokenLoginViewProps> = ({
  t,
  theme,
  lang,
  authMode = null,
  externalLoginUrl = null,
  onToggleTheme,
  onToggleLang,
  onAuthenticated,
}) => {
  const [tokenInput, setTokenInput] = useState('');
  const [reveal, setReveal] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const safeExternalUrl =
    externalLoginUrl &&
    (externalLoginUrl.startsWith('/') ||
      externalLoginUrl.startsWith('https://') ||
      externalLoginUrl.startsWith('http://'))
      ? externalLoginUrl
      : null;

  const isPluginExternalFlow = authMode === 'plugin' && Boolean(safeExternalUrl);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = tokenInput.trim();
    if (!trimmed) {
      setErrorMsg(t.authEmptyError);
      return;
    }
    setSubmitting(true);
    setErrorMsg(null);
    try {
      await api.loginWithToken(trimmed);
      onAuthenticated();
    } catch (err) {
      if (err instanceof ApiClientError) {
        setErrorMsg(err.message || t.authFailedError);
      } else {
        setErrorMsg(t.authFailedError);
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-dvh lab-canvas flex flex-col justify-between p-4">
      <header className="max-w-5xl w-full mx-auto flex items-center justify-between py-2">
        <div className="flex items-center gap-2.5">
          <div className="w-9 h-9 rounded-xl badge-cyan flex items-center justify-center font-mono font-bold">
            CU
          </div>
          <div>
            <div className="text-sm font-bold text-lab-primary">{t.appName}</div>
            <div className="text-xs text-lab-secondary">{t.appSubtitle}</div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onToggleLang}
            aria-label={t.toggleLangLabel}
            data-testid="login-lang-toggle"
            className="btn-surface min-h-11 min-w-11 px-3 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5"
          >
            <Languages className="w-4 h-4 text-accent-cyan" />
            <span>{lang === 'zh' ? 'EN' : '中文'}</span>
          </button>
          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={t.toggleThemeLabel}
            data-testid="login-theme-toggle"
            className="btn-surface min-h-11 min-w-11 inline-flex items-center justify-center rounded-lg"
          >
            {theme === 'dark' ? (
              <Sun className="w-4 h-4 text-accent-amber" />
            ) : (
              <Moon className="w-4 h-4 text-lab-primary" />
            )}
          </button>
        </div>
      </header>

      <main className="w-full max-w-md mx-auto my-8">
        <div className="lab-surface rounded-2xl p-6 sm:p-7 space-y-5" data-testid="token-login-card">
          <div className="flex items-center gap-3">
            <div className="w-11 h-11 rounded-xl badge-cyan flex items-center justify-center shrink-0">
              <KeyRound className="w-5 h-5 text-accent-cyan" />
            </div>
            <div>
              <h1 className="text-lg font-bold text-lab-primary">
                {isPluginExternalFlow ? t.authExternalSignInTitle : t.authSignInTitle}
              </h1>
              <p className="text-xs text-lab-secondary mt-0.5">
                {isPluginExternalFlow ? t.authExternalSignInDesc : t.authSignInSubtitle}
              </p>
            </div>
          </div>

          {isPluginExternalFlow && safeExternalUrl ? (
            <div className="space-y-4">
              <a
                href={safeExternalUrl}
                data-testid="external-plugin-login-link"
                className="btn-primary-cyan w-full min-h-11 rounded-lg text-sm inline-flex items-center justify-center gap-2"
              >
                <ExternalLink className="w-4 h-4" />
                <span>{t.authExternalSignInBtn}</span>
              </a>
            </div>
          ) : (
            <form onSubmit={handleSubmit} className="space-y-4" noValidate>
              <div className="space-y-1.5">
                <label
                  htmlFor="gateway-token-field"
                  className="block text-xs font-semibold text-lab-secondary"
                >
                  {t.authTokenInputLabel}
                </label>
                <div className="flex items-center gap-2">
                  <input
                    id="gateway-token-field"
                    type={reveal ? 'text' : 'password'}
                    autoComplete="off"
                    value={tokenInput}
                    onChange={(e) => {
                      setTokenInput(e.target.value);
                      if (errorMsg) setErrorMsg(null);
                    }}
                    placeholder={t.authTokenPlaceholder}
                    data-testid="token-login-input"
                    className="flex-1 min-w-0 min-h-11 px-3.5 rounded-lg lab-elevated text-sm font-mono text-lab-primary placeholder:text-lab-muted"
                  />
                  <button
                    type="button"
                    onClick={() => setReveal((r) => !r)}
                    aria-label={reveal ? t.authHideSecret : t.authShowSecret}
                    className="btn-surface min-h-11 min-w-11 px-3 rounded-lg text-xs inline-flex items-center justify-center gap-1"
                  >
                    {reveal ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                  </button>
                </div>
              </div>

              {errorMsg && (
                <div
                  role="alert"
                  data-testid="token-login-error"
                  className="badge-rose rounded-lg px-3.5 py-2.5 text-xs font-medium"
                >
                  {errorMsg}
                </div>
              )}

              <button
                type="submit"
                disabled={submitting}
                data-testid="token-login-submit"
                className="btn-primary-cyan w-full min-h-11 rounded-lg text-sm inline-flex items-center justify-center gap-2"
              >
                <ShieldCheck className="w-4 h-4" />
                <span>{submitting ? t.authSubmittingBtn : t.authSubmitBtn}</span>
              </button>
            </form>
          )}

          <div className="pt-2 border-t text-[11px] text-lab-muted text-center">
            {t.authLocalLoopbackNote}
          </div>
        </div>
      </main>

      <footer className="text-center text-xs text-lab-muted py-2 font-mono">
        colab_easy2use v1.0 · Zero-CDN Local SPA
      </footer>
    </div>
  );
};
