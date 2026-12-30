import React, { useEffect, useMemo, useState } from 'react';
import { ExternalLink, RefreshCw, Terminal } from 'lucide-react';
import { ApiClientError } from '../api';
import { getSshInfo } from '../api/sessionOps';
import { toastStore } from '../stores';
import type { Lang, SessionRecord, SshInfo } from '../types';
import { Modal } from './Modal';

interface SshConnectModalProps {
  open: boolean;
  session: SessionRecord | null;
  lang: Lang;
  onClose: () => void;
}

const BASTION_HOST_RE = /^[A-Za-z0-9][A-Za-z0-9._@-]{0,127}$/;

function replaceBastionHost(text: string, origHost: string, nextHost: string): string {
  const trimmedOrig = origHost.trim();
  const trimmedNext = nextHost.trim();
  if (!trimmedOrig || !trimmedNext || trimmedOrig === trimmedNext) return text;
  if (!BASTION_HOST_RE.test(trimmedNext)) return text;
  const escapedOrig = trimmedOrig.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const re = new RegExp(
    `(ProxyCommand(?:=|\\s+)['"]?ssh\\s+-T\\s+-o\\s+BatchMode=yes\\s+)${escapedOrig}(?=\\s|'|"|$)`
  );
  return text.replace(re, (_match, prefix: string) => `${prefix}${trimmedNext}`);
}

export const SshConnectModal: React.FC<SshConnectModalProps> = ({
  open,
  session,
  lang,
  onClose,
}) => {
  const isZh = lang === 'zh';
  const [info, setInfo] = useState<SshInfo | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [retryTick, setRetryTick] = useState(0);
  const [bastion, setBastion] = useState('');
  const [copiedKey, setCopiedKey] = useState<'cmd' | 'cfg' | null>(null);

  useEffect(() => {
    if (!open || !session) return;
    const ctrl = new AbortController();
    setLoading(true);
    setError(null);
    setInfo(null);
    setCopiedKey(null);
    void getSshInfo(session.id, ctrl.signal)
      .then((res) => {
        setInfo(res);
        setBastion(res.bastion_host ?? res.proxy_host ?? '');
      })
      .catch((err: unknown) => {
        if (ctrl.signal.aborted) return;
        setError(
          err instanceof ApiClientError
            ? err.message
            : isZh
              ? '无法获取 SSH 连接信息'
              : 'Failed to load SSH connection details'
        );
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [open, session, retryTick, isZh]);

  const origBastion = info?.bastion_host ?? info?.proxy_host ?? '';
  const trimmedBastion = bastion.trim();
  const bastionInvalid = trimmedBastion.length > 0 && !BASTION_HOST_RE.test(trimmedBastion);

  const sshCommand = useMemo(() => {
    if (!info) return '';
    return origBastion && !bastionInvalid
      ? replaceBastionHost(info.ssh_command, origBastion, bastion)
      : info.ssh_command;
  }, [info, origBastion, bastion, bastionInvalid]);

  const sshConfig = useMemo(() => {
    if (!info) return '';
    return origBastion && !bastionInvalid
      ? replaceBastionHost(info.ssh_config, origBastion, bastion)
      : info.ssh_config;
  }, [info, origBastion, bastion, bastionInvalid]);

  const vscodeUri = useMemo(() => {
    if (!info) return null;
    const raw = info.vscode_uri
      ? info.vscode_uri
      : info.host_alias
        ? `vscode://vscode-remote/ssh-remote+${encodeURIComponent(info.host_alias)}/content`
        : null;
    return raw && raw.startsWith('vscode://vscode-remote/ssh-remote+') ? raw : null;
  }, [info]);

  const copyText = (text: string, key: 'cmd' | 'cfg') => {
    if (!text) return;
    void navigator.clipboard
      ?.writeText(text)
      .then(() => {
        setCopiedKey(key);
        toastStore.push({
          level: 'success',
          title: isZh ? '已复制到剪贴板' : 'Copied to clipboard',
        });
        window.setTimeout(() => setCopiedKey((c) => (c === key ? null : c)), 1800);
      })
      .catch(() => {
        toastStore.push({
          level: 'warn',
          title: isZh ? '剪贴板不可用' : 'Clipboard unavailable',
        });
      });
  };

  return (
    <Modal
      open={open && Boolean(session)}
      onClose={onClose}
      title={session ? `${isZh ? 'SSH / VS Code 直连' : 'SSH / VS Code Connect'} · ${session.accelerator} (${session.name})` : ''}
      subtitle={isZh ? '复制连接命令或 ~/.ssh/config 配置片段以接入 VS Code / Cursor Remote-SSH' : 'Copy SSH command or ~/.ssh/config snippet for VS Code / Cursor Remote-SSH'}
      maxWidthClass="max-w-2xl"
      testId="ssh-connect-modal"
      closeLabel={isZh ? '关闭对话框' : 'Close dialog'}
      footer={
        <>
          {vscodeUri && (
            <a
              href={vscodeUri}
              data-testid="ssh-vscode-deeplink"
              className="lab-btn lab-btn-primary lab-btn-sm"
            >
              <ExternalLink className="w-3.5 h-3.5" />
              <span>{isZh ? '在 VS Code 中打开' : 'Open in VS Code'}</span>
            </a>
          )}
          <button
            type="button"
            data-cancel-focus="true"
            onClick={onClose}
            className="lab-btn lab-btn-secondary lab-btn-sm"
          >
            {isZh ? '关闭' : 'Close'}
          </button>
        </>
      }
    >
      {loading && (
        <div className="py-6 text-center text-xs text-lab-muted">
          {isZh ? '正在读取 SSH 隧道信息…' : 'Loading SSH tunnel info…'}
        </div>
      )}

      {error && (
        <div role="alert" className="lab-alert lab-alert-danger text-xs flex items-center justify-between gap-2">
          <span>{error}</span>
          <button
            type="button"
            onClick={() => setRetryTick((n) => n + 1)}
            className="lab-btn lab-btn-secondary lab-btn-sm shrink-0"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>{isZh ? '重试' : 'Retry'}</span>
          </button>
        </div>
      )}

      {info && (
        <div className="space-y-4 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span className={`lab-badge ${info.tunnel_alive === false ? 'lab-badge-warn' : 'lab-badge-live'}`}>
              <span className={`lab-dot ${info.tunnel_alive === false ? 'lab-dot-warn' : 'lab-dot-live'}`} />
              {info.tunnel_alive === false
                ? isZh ? '隧道待连接' : 'Tunnel Offline'
                : isZh ? '隧道可用' : 'Tunnel Ready'}
            </span>
            {info.mock_mode && (
              <span className="lab-badge lab-badge-sim">
                {isZh ? '模拟示例配置' : 'Mock Preview'}
              </span>
            )}
            {info.host_alias && (
              <span className="lab-mono text-lab-muted">{info.host_alias}</span>
            )}
          </div>

          {info.note && <div className="lab-alert lab-alert-notice">{info.note}</div>}

          <label className="block space-y-1">
            <span className="text-lab-secondary font-medium">
              {isZh ? '跳板机别名 / 主机（可选，实时替换预览）' : 'Bastion Alias / Host (optional, live preview replace)'}
            </span>
            <input
              type="text"
              value={bastion}
              onChange={(e) => setBastion(e.target.value)}
              placeholder={origBastion || 'bastion-alias'}
              aria-invalid={bastionInvalid}
              data-testid="ssh-bastion-input"
              className="lab-input w-full lab-mono text-xs min-h-9"
            />
            {bastionInvalid && (
              <span
                role="alert"
                data-testid="ssh-bastion-error"
                className="block text-[11px]"
                style={{ color: 'var(--ink-danger)' }}
              >
                {isZh
                  ? '无效跳板机地址：仅允许字母、数字及 . _ @ -，且须以字母或数字开头（1-128 字符）。'
                  : 'Invalid bastion host: use 1-128 chars of letters, digits, . _ @ -, starting with a letter or digit.'}
              </span>
            )}
          </label>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="flex items-center gap-1.5 font-medium text-lab-secondary">
                <Terminal className="w-3.5 h-3.5" />
                {isZh ? 'SSH 连接命令' : 'SSH Command'}
              </span>
              <button
                type="button"
                onClick={() => copyText(sshCommand, 'cmd')}
                data-testid="ssh-copy-cmd-btn"
                className="lab-btn lab-btn-secondary lab-btn-sm"
              >
                <span>{copiedKey === 'cmd' ? (isZh ? '✓ 已复制' : '✓ Copied') : (isZh ? '复制命令' : 'Copy')}</span>
              </button>
            </div>
            <pre
              className="lab-elevated p-3 lab-mono text-xs overflow-x-auto whitespace-pre-wrap break-all"
              data-testid="ssh-command-preview"
            >
              {sshCommand}
            </pre>
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="font-medium text-lab-secondary">
                ~/.ssh/config
              </span>
              <button
                type="button"
                onClick={() => copyText(sshConfig, 'cfg')}
                data-testid="ssh-copy-config-btn"
                className="lab-btn lab-btn-secondary lab-btn-sm"
              >
                <span>{copiedKey === 'cfg' ? (isZh ? '✓ 已复制' : '✓ Copied') : (isZh ? '复制配置' : 'Copy Config')}</span>
              </button>
            </div>
            <pre
              className="lab-elevated p-3 lab-mono text-xs overflow-x-auto whitespace-pre"
              data-testid="ssh-config-preview"
            >
              {sshConfig}
            </pre>
          </div>
        </div>
      )}
    </Modal>
  );
};

export default SshConnectModal;
