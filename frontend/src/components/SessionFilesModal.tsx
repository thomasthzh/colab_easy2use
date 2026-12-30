import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ExternalLink, RefreshCw } from 'lucide-react';
import { ApiClientError } from '../api';
import {
  deleteSessionFile,
  downloadSessionFileUrl,
  listSessionFiles,
  uploadSessionFile,
} from '../api/sessionOps';
import { toastStore } from '../stores';
import type { Lang, RemoteFileItem, SessionRecord } from '../types';
import { Modal } from './Modal';

interface SessionFilesModalProps {
  open: boolean;
  session: SessionRecord | null;
  lang: Lang;
  onClose: () => void;
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
}

export const SessionFilesModal: React.FC<SessionFilesModalProps> = ({
  open,
  session,
  lang,
  onClose,
}) => {
  const isZh = lang === 'zh';
  const [cwd, setCwd] = useState('/content');
  const [parentPath, setParentPath] = useState<string | null>(null);
  const [items, setItems] = useState<RemoteFileItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [uploadState, setUploadState] = useState<{
    name: string;
    pct: number;
    error: string | null;
  } | null>(null);
  const [deletingPath, setDeletingPath] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadDir = useCallback(
    async (targetPath: string, signal?: AbortSignal) => {
      if (!session) return;
      setLoading(true);
      setError(null);
      try {
        const res = await listSessionFiles(session.id, targetPath, signal);
        setCwd(res.path);
        setParentPath(res.parent);
        setItems(res.items);
      } catch (err: unknown) {
        if (signal?.aborted) return;
        setError(
          err instanceof ApiClientError
            ? err.message
            : isZh
              ? '无法读取远端目录'
              : 'Failed to list remote directory'
        );
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [session, isZh]
  );

  useEffect(() => {
    if (!open || !session) return;
    const ctrl = new AbortController();
    setCwd('/content');
    setUploadState(null);
    void loadDir('/content', ctrl.signal);
    return () => ctrl.abort();
  }, [open, session, loadDir]);

  const handleFiles = async (fileList: FileList | File[]) => {
    if (!session) return;
    const files = Array.from(fileList);
    for (const file of files) {
      setUploadState({ name: file.name, pct: 0, error: null });
      try {
        await uploadSessionFile(session.id, cwd, file, (pct) => {
          setUploadState({ name: file.name, pct, error: null });
        });
        toastStore.push({
          level: 'success',
          title: isZh ? `已上传 ${file.name}` : `Uploaded ${file.name}`,
        });
      } catch (err: unknown) {
        const msg =
          err instanceof ApiClientError
            ? err.message
            : isZh
              ? '上传失败'
              : 'Upload failed';
        setUploadState({ name: file.name, pct: 0, error: msg });
        return;
      }
    }
    setUploadState(null);
    await loadDir(cwd);
  };

  const handleDelete = async (item: RemoteFileItem) => {
    if (!session || deletingPath) return;
    setDeletingPath(item.path);
    try {
      await deleteSessionFile(session.id, item.path);
      toastStore.push({
        level: 'success',
        title: isZh ? `已删除 ${item.name}` : `Deleted ${item.name}`,
      });
      await loadDir(cwd);
    } catch (err: unknown) {
      setError(
        err instanceof ApiClientError
          ? err.message
          : isZh
            ? '删除失败'
            : 'Delete failed'
      );
    } finally {
      setDeletingPath(null);
    }
  };

  const segments = cwd.split('/').filter(Boolean);
  const fullBrowserUrl = session
    ? `/files/?session_id=${encodeURIComponent(session.id)}`
    : '/files/';

  return (
    <Modal
      open={open && Boolean(session)}
      onClose={onClose}
      title={session ? `${isZh ? '实例文件管理' : 'Session Files'} · ${session.accelerator} (${session.name})` : ''}
      subtitle={isZh ? '浏览 /content，支持拖拽流式上传、下载与删除' : 'Browse /content with drag-and-drop streaming upload, download & delete'}
      maxWidthClass="max-w-3xl"
      testId="session-files-modal"
      closeLabel={isZh ? '关闭对话框' : 'Close dialog'}
      footer={
        <>
          <a
            href={fullBrowserUrl}
            target="_blank"
            rel="noopener noreferrer"
            data-testid="files-open-filebrowser-btn"
            className="lab-btn lab-btn-secondary lab-btn-sm"
          >
            <ExternalLink className="w-3.5 h-3.5" />
            <span>{isZh ? '打开完整 FileBrowser' : 'Open FileBrowser'}</span>
          </a>
          <button
            type="button"
            data-cancel-focus="true"
            onClick={onClose}
            className="lab-btn lab-btn-primary lab-btn-sm"
          >
            {isZh ? '完成' : 'Done'}
          </button>
        </>
      }
    >
      <div className="space-y-3 text-xs">
        {/* Breadcrumb toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1 lab-mono text-lab-secondary min-w-0">
            <button
              type="button"
              onClick={() => void loadDir('/content')}
              className="lab-btn lab-btn-ghost lab-btn-sm px-1.5"
            >
              /
            </button>
            {segments.map((seg, idx) => {
              const target = `/${segments.slice(0, idx + 1).join('/')}`;
              return (
                <React.Fragment key={target}>
                  <span className="text-lab-muted">/</span>
                  <button
                    type="button"
                    onClick={() => void loadDir(target)}
                    className="lab-btn lab-btn-ghost lab-btn-sm px-1.5 text-lab-primary"
                  >
                    {seg}
                  </button>
                </React.Fragment>
              );
            })}
          </div>
          <div className="flex items-center gap-1.5">
            {parentPath && (
              <button
                type="button"
                onClick={() => void loadDir(parentPath)}
                aria-label={isZh ? '上级目录' : 'Parent directory'}
                className="lab-btn lab-btn-secondary lab-btn-sm"
              >
                <span>↑</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => void loadDir(cwd)}
              disabled={loading}
              aria-label={isZh ? '刷新目录' : 'Refresh directory'}
              className="lab-btn lab-btn-secondary lab-btn-sm"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            </button>
          </div>
        </div>

        {/* Drag-and-drop Upload Zone */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            if (e.dataTransfer.files.length > 0) {
              void handleFiles(e.dataTransfer.files);
            }
          }}
          className="rounded-[8px] p-3 text-center flex flex-wrap items-center justify-between gap-2"
          style={{
            backgroundColor: dragActive ? 'var(--bg-elevated)' : 'var(--bg-canvas)',
            border: `1px dashed ${dragActive ? 'var(--accent-primary)' : 'var(--border-control)'}`,
          }}
        >
          <span className="text-lab-secondary">
            {isZh
              ? `拖拽文件到此处上传至 ${cwd}`
              : `Drop files here to stream-upload to ${cwd}`}
          </span>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            className="hidden"
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                void handleFiles(e.target.files);
                e.target.value = '';
              }
            }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            data-testid="files-upload-btn"
            className="lab-btn lab-btn-secondary lab-btn-sm"
          >
            <span>{isZh ? '↑ 选择文件上传' : '↑ Upload Files'}</span>
          </button>
        </div>

        {uploadState && (
          <div
            className={`lab-alert text-xs space-y-1 ${
              uploadState.error ? 'lab-alert-danger' : 'lab-alert-notice'
            }`}
          >
            <div className="flex justify-between gap-2">
              <span className="truncate lab-mono">{uploadState.name}</span>
              <span className="tabular-nums">
                {uploadState.error ? uploadState.error : `${uploadState.pct}%`}
              </span>
            </div>
            {!uploadState.error && (
              <div className="h-1.5 rounded-full overflow-hidden" style={{ backgroundColor: 'var(--border-subtle)' }}>
                <div
                  className="h-full"
                  style={{
                    width: `${uploadState.pct}%`,
                    backgroundColor: 'var(--accent-primary)',
                  }}
                />
              </div>
            )}
          </div>
        )}

        {error && (
          <div role="alert" className="lab-alert lab-alert-danger text-xs">
            {error}
          </div>
        )}

        {/* File list */}
        <div
          className="rounded-[8px] divide-y overflow-hidden max-h-[300px] overflow-y-auto"
          style={{ border: '1px solid var(--border-default)' }}
          data-testid="session-files-list"
        >
          {loading && items.length === 0 ? (
            <div className="p-6 text-center text-lab-muted">
              {isZh ? '正在加载目录…' : 'Loading directory…'}
            </div>
          ) : items.length === 0 ? (
            <div className="p-6 text-center text-lab-muted">
              {isZh ? '目录为空' : 'Directory is empty'}
            </div>
          ) : (
            items.map((item) => (
              <div
                key={item.path}
                className="px-3 py-2 flex items-center justify-between gap-2"
                style={{ borderTopColor: 'var(--border-subtle)' }}
              >
                <div className="flex items-center gap-2 min-w-0 flex-1">
                  <span aria-hidden="true" className="text-lab-muted shrink-0 lab-mono">
                    {item.is_dir ? '▸' : '·'}
                  </span>
                  {item.is_dir ? (
                    <button
                      type="button"
                      onClick={() => void loadDir(item.path)}
                      className="text-left font-medium text-lab-primary hover:underline truncate"
                    >
                      {item.name}
                    </button>
                  ) : (
                    <span className="truncate text-lab-primary">{item.name}</span>
                  )}
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  {!item.is_dir && (
                    <span className="lab-mono text-lab-muted tabular-nums">
                      {formatBytes(item.size)}
                    </span>
                  )}
                  {!item.is_dir && session && (
                    <a
                      href={downloadSessionFileUrl(session.id, item.path)}
                      download={item.name}
                      aria-label={`${isZh ? '下载' : 'Download'} ${item.name}`}
                      className="lab-btn lab-btn-ghost lab-btn-sm p-1.5 min-h-8"
                    >
                      <span>↓</span>
                    </a>
                  )}
                  <button
                    type="button"
                    disabled={deletingPath === item.path}
                    onClick={() => void handleDelete(item)}
                    aria-label={`${isZh ? '删除' : 'Delete'} ${item.name}`}
                    className="lab-btn lab-btn-ghost lab-btn-sm p-1.5 min-h-8"
                  >
                    <span>×</span>
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </Modal>
  );
};

export default SessionFilesModal;
