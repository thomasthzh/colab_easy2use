import React, { useState } from 'react';
import { ExternalLink, Eye, EyeOff, KeyRound, Languages, Moon, ShieldCheck, Sun } from 'lucide-react';
import { ApiClientError, api, isSafeRelativePath } from '../api';
import type { Lang, ThemeMode } from '../types';
import { BrandMark } from './BrandMark';

interface TokenLoginViewProps {
  theme: ThemeMode;
  lang: Lang;
  authMode?: string | null;
  externalLoginUrl?: string | null;
  onToggleTheme: () => void;
  onToggleLang: () => void;
  onAuthenticated: () => void;
}

export const TokenLoginView: React.FC<TokenLoginViewProps> = ({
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

  const isZh = lang === 'zh';
  const safeExternalUrl = isSafeRelativePath(externalLoginUrl) ? externalLoginUrl : null;
  const isPluginExternalFlow = authMode === 'plugin' && Boolean(safeExternalUrl);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = tokenInput.trim();
    if (!trimmed) {
      setErrorMsg(
        isZh ? '请输入非空访问凭据后再提交。' : 'Please enter a non-empty access token.'
      );
      return;
    }
    setSubmitting(true);
    setErrorMsg(null);
    try {
      await api.loginWithToken(trimmed);
      onAuthenticated();
    } catch (err) {
      if (err instanceof ApiClientError) {
        setErrorMsg(err.message);
      } else {
        setErrorMsg(
          isZh
            ? '凭据验证失败，请核对服务端认证配置。'
            : 'Token verification failed. Check server authentication settings.'
        );
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-dvh lab-canvas flex flex-col justify-between p-4">
      <header className="max-w-[960px] w-full mx-auto flex items-center justify-between py-2">
        <div className="flex items-center gap-2.5">
          <BrandMark size={32} signal="sim" className="text-lab-primary shrink-0" />
          <div>
            <div className="text-sm font-semibold text-lab-primary">colab_easy2use</div>
            <div className="text-xs text-lab-muted">
              {isZh ? '私有 GPU 算力工作台' : 'Private GPU Compute Workbench'}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onToggleLang}
            aria-label={isZh ? '切换中英文' : 'Switch language'}
            data-testid="login-lang-toggle"
            className="lab-btn lab-btn-secondary lab-btn-sm min-h-11"
          >
            <Languages className="w-4 h-4" />
            <span>{isZh ? 'EN' : '中文'}</span>
          </button>
          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={isZh ? '切换主题' : 'Toggle theme'}
            data-testid="login-theme-toggle"
            className="lab-btn lab-btn-secondary min-h-11 min-w-11 p-0"
          >
            {theme === 'dark' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>
        </div>
      </header>

      <main className="w-full max-w-md mx-auto my-8">
        <div className="lab-panel lab-panel-drafted lab-enter p-6 space-y-5" data-testid="token-login-card">
          <div className="lab-plate-stamp">PLATE 00 · GATEWAY AUTH</div>
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-md lab-elevated flex items-center justify-center shrink-0">
              <KeyRound className="w-5 h-5 text-lab-primary" />
            </div>
            <div>
              <h1 className="text-base font-semibold text-lab-primary">
                {isPluginExternalFlow
                  ? isZh
                    ? '外部身份认证登录'
                    : 'External Identity Sign-In'
                  : isZh
                    ? '网关访问令牌验证'
                    : 'Gateway Token Authentication'}
              </h1>
              <p className="text-xs text-lab-secondary mt-0.5">
                {isPluginExternalFlow
                  ? isZh
                    ? '当前会话需要通过外部身份认证入口完成登录。'
                    : 'Continue to the configured authentication portal to sign in.'
                  : isZh
                    ? '请输入服务端配置的本地访问凭据以进入控制台。'
                    : 'Enter the configured local access token to unlock the workbench.'}
              </p>
            </div>
          </div>

          <div className="lab-alert lab-alert-sim text-xs">
            {isZh
              ? '登录与页面浏览严格消耗 0.00 CU，绝不自动启动任何付费 GPU。'
              : 'Signing in and browsing consumes 0.00 CU and never auto-starts a GPU.'}
          </div>

          {isPluginExternalFlow && safeExternalUrl ? (
            <a
              href={safeExternalUrl}
              data-testid="external-plugin-login-link"
              className="lab-btn lab-btn-primary lab-btn-lg w-full"
            >
              <ExternalLink className="w-4 h-4" />
              <span>{isZh ? '前往认证入口' : 'Continue to Sign-In Portal'}</span>
            </a>
          ) : (
            <form onSubmit={handleSubmit} className="space-y-4" noValidate>
              <div className="space-y-1.5">
                <label
                  htmlFor="gateway-token-field"
                  className="block text-xs font-medium text-lab-secondary"
                >
                  {isZh ? '访问凭据 (Token)' : 'Access Token'}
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
                    placeholder={
                      isZh ? '粘贴本地配置的访问凭据...' : 'Enter configured access token...'
                    }
                    data-testid="token-login-input"
                    className="lab-input lab-mono flex-1 min-w-0"
                  />
                  <button
                    type="button"
                    onClick={() => setReveal((r) => !r)}
                    aria-label={
                      reveal
                        ? isZh
                          ? '隐藏'
                          : 'Hide'
                        : isZh
                          ? '显示'
                          : 'Show'
                    }
                    className="lab-btn lab-btn-secondary min-h-11 min-w-11 p-0 shrink-0"
                  >
                    {reveal ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                  </button>
                </div>
              </div>

              {errorMsg && (
                <div
                  role="alert"
                  data-testid="token-login-error"
                  className="lab-alert lab-alert-danger text-xs font-medium"
                >
                  {errorMsg}
                </div>
              )}

              <button
                type="submit"
                disabled={submitting}
                data-testid="token-login-submit"
                className="lab-btn lab-btn-primary lab-btn-lg w-full"
              >
                <ShieldCheck className="w-4 h-4" />
                <span>
                  {submitting
                    ? isZh
                      ? '正在校验凭据...'
                      : 'Verifying...'
                    : isZh
                      ? '验证并进入工作台'
                      : 'Sign In'}
                </span>
              </button>
            </form>
          )}

          <div
            className="pt-3 text-xs text-lab-muted text-center"
            style={{ borderTop: '1px solid var(--border-subtle)' }}
          >
            {isZh
              ? '零外部 CDN · 本地 HttpOnly 安全会话 Cookie'
              : 'Zero external CDN · Local HttpOnly session cookie'}
          </div>
        </div>
      </main>

      <footer className="text-center text-xs text-lab-muted py-2 lab-mono">
        colab_easy2use v{__APP_VERSION__} · Zero-CDN Local SPA
      </footer>
    </div>
  );
};

export default TokenLoginView;
