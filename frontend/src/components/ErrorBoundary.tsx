import React from 'react';
import type { Lang } from '../types';

export interface ErrorBoundaryProps {
  scope?: 'root' | 'route';
  lang?: Lang;
  resetKey?: string;
  children: React.ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

/**
 * Root & Route-scoped React ErrorBoundary with zero secret/stack leakage.
 * Route boundaries automatically clear when `resetKey` (e.g. route path) changes.
 */
export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false, errorMessage: '' };

  static getDerivedStateFromError(error: unknown): ErrorBoundaryState {
    const raw = error instanceof Error ? error.message : '';
    const sanitized = raw.slice(0, 180).replace(/[\r\n]+/g, ' ').trim();
    return {
      hasError: true,
      errorMessage: sanitized || 'Unexpected render error',
    };
  }

  override componentDidUpdate(prevProps: ErrorBoundaryProps): void {
    if (this.state.hasError && this.props.resetKey !== prevProps.resetKey) {
      this.setState({ hasError: false, errorMessage: '' });
    }
  }

  private handleReset = () => {
    if (this.props.scope === 'root' && typeof window !== 'undefined') {
      window.location.reload();
      return;
    }
    this.setState({ hasError: false, errorMessage: '' });
  };

  override render(): React.ReactNode {
    if (!this.state.hasError) {
      return this.props.children;
    }
    const docLang =
      typeof document !== 'undefined' && document.documentElement.lang.toLowerCase().startsWith('en')
        ? 'en'
        : 'zh';
    const isZh = (this.props.lang ?? docLang) === 'zh';
    const isRoot = this.props.scope === 'root';

    return (
      <div
        role="alert"
        data-testid={isRoot ? 'root-error-boundary' : 'route-error-boundary'}
        className={isRoot ? 'min-h-dvh lab-canvas flex items-center justify-center p-4' : 'py-6'}
      >
        <div className="lab-panel lab-rail-danger p-5 max-w-md w-full mx-auto space-y-3">
          <div className="text-sm font-semibold text-lab-primary">
            {isRoot ? (isZh ? '应用渲染异常' : 'App render error') : isZh ? '视图渲染失败' : 'View render error'}
          </div>
          <p className="text-xs text-lab-secondary break-anywhere">
            {isZh ? '未触发 GPU 计费，请重试或刷新。' : 'No GPU billing triggered. Retry or reload.'}
          </p>
          {this.state.errorMessage && (
            <div className="lab-elevated px-2.5 py-1.5 text-xs lab-mono text-lab-muted break-anywhere">
              {this.state.errorMessage}
            </div>
          )}
          <button
            type="button"
            onClick={this.handleReset}
            data-testid="error-boundary-retry"
            className="lab-btn lab-btn-primary lab-btn-sm"
          >
            {isRoot ? (isZh ? '刷新页面' : 'Reload') : isZh ? '重试' : 'Retry'}
          </button>
        </div>
      </div>
    );
  }
}
