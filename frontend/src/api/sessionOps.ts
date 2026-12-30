import { apiRequest, ApiClientError } from '../api';
import type { RemoteFileItem, SshInfo } from '../types';

export interface ReconcileAbsentResult {
  ok: boolean;
  session_id: string;
  status?: string;
  message?: string;
}

export interface SessionFilesListResult {
  session_id: string;
  path: string;
  parent: string | null;
  items: RemoteFileItem[];
}

export interface UploadSessionFileResult {
  ok: boolean;
  path: string;
  filename: string;
  size: number;
}

function asNum(v: unknown, fb = 0): number {
  const n = typeof v === 'number' ? v : typeof v === 'string' && v.trim() ? Number(v) : NaN;
  return Number.isFinite(n) ? n : fb;
}

export async function reconcileAbsent(
  sessionId: string,
  confirmAbsent = true
): Promise<ReconcileAbsentResult> {
  const res = await apiRequest<Record<string, unknown>>(
    `/api/v1/sessions/${encodeURIComponent(sessionId)}/reconcile-absent`,
    {
      method: 'POST',
      body: JSON.stringify({ confirmed: confirmAbsent }),
    }
  );
  const sess =
    res.session && typeof res.session === 'object'
      ? (res.session as Record<string, unknown>)
      : null;
  return {
    ok: res.ok !== false,
    session_id: String(sess?.id ?? res.session_id ?? sessionId),
    status:
      typeof sess?.status === 'string'
        ? sess.status
        : typeof res.status === 'string'
          ? res.status
          : undefined,
    message: typeof res.message === 'string' ? res.message : undefined,
  };
}

export async function getSshInfo(sessionId: string, signal?: AbortSignal): Promise<SshInfo> {
  const r = await apiRequest<Record<string, unknown>>(
    `/api/v1/sessions/${encodeURIComponent(sessionId)}/ssh-info`,
    { signal, cache: 'no-store' }
  );
  const host = typeof r.host === 'string' ? r.host : undefined;
  const port = typeof r.port === 'number' ? r.port : undefined;
  const user = typeof r.user === 'string' ? r.user : undefined;
  const bastionHost =
    typeof r.bastion_host === 'string'
      ? r.bastion_host
      : typeof r.proxy_host === 'string'
        ? r.proxy_host
        : null;
  const hostAlias =
    typeof r.host_alias === 'string' && r.host_alias.trim()
      ? r.host_alias.trim()
      : `colab-${String(r.session_name ?? sessionId)}`;
  return {
    session_id: String(r.session_id ?? sessionId),
    session_name: typeof r.session_name === 'string' ? r.session_name : undefined,
    host,
    port,
    user,
    bastion_host: bastionHost,
    proxy_host: typeof r.proxy_host === 'string' ? r.proxy_host : bastionHost,
    host_alias: hostAlias,
    ssh_command: String(r.ssh_command ?? r.command ?? ''),
    ssh_config: String(r.ssh_config ?? r.ssh_config_snippet ?? r.config ?? ''),
    vscode_uri:
      typeof r.vscode_uri === 'string'
        ? r.vscode_uri
        : typeof r.vscode_url === 'string'
          ? r.vscode_url
          : null,
    tunnel_alive: typeof r.tunnel_alive === 'boolean' ? r.tunnel_alive : undefined,
    mock_mode: typeof r.mock_mode === 'boolean' ? r.mock_mode : undefined,
    note: typeof r.note === 'string' ? r.note : null,
  };
}

export async function listSessionFiles(
  sessionId: string,
  path = '/content',
  signal?: AbortSignal
): Promise<SessionFilesListResult> {
  const safePath = path && path.startsWith('/') ? path : '/content';
  const r = await apiRequest<Record<string, unknown>>(
    `/api/v1/sessions/${encodeURIComponent(sessionId)}/files?path=${encodeURIComponent(safePath)}`,
    { signal, cache: 'no-store' }
  );
  const rawItems = Array.isArray(r.items)
    ? r.items
    : Array.isArray(r.entries)
      ? r.entries
      : [];
  const items: RemoteFileItem[] = rawItems.map((entry) => {
    const e = (entry && typeof entry === 'object' ? entry : {}) as Record<string, unknown>;
    const name = String(e.name ?? '');
    const isDir = Boolean(e.is_dir ?? e.type === 'dir' ?? e.type === 'directory');
    const itemPath =
      typeof e.path === 'string' && e.path
        ? e.path
        : `${safePath.replace(/\/+$/, '')}/${name}`;
    return {
      name,
      path: itemPath,
      is_dir: isDir,
      size: asNum(e.size, 0),
      mtime: typeof e.mtime === 'number' ? e.mtime : null,
    };
  });
  const resolvedPath = typeof r.path === 'string' && r.path ? r.path : safePath;
  const parent =
    typeof r.parent === 'string'
      ? r.parent
      : resolvedPath === '/' || resolvedPath === '/content'
        ? null
        : resolvedPath.replace(/\/[^/]+$/, '') || '/';
  return {
    session_id: String(r.session_id ?? sessionId),
    path: resolvedPath,
    parent,
    items,
  };
}

export function uploadSessionFile(
  sessionId: string,
  dirPath: string,
  file: File,
  onProgress?: (pct: number) => void
): Promise<UploadSessionFileResult> {
  const safeDir = dirPath && dirPath.startsWith('/') ? dirPath : '/content';
  const url = `/api/v1/sessions/${encodeURIComponent(sessionId)}/files/upload?dir=${encodeURIComponent(safeDir)}`;

  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url, true);
    xhr.withCredentials = true;
    xhr.setRequestHeader('Accept', 'application/json');
    xhr.setRequestHeader('X-Filename', encodeURIComponent(file.name));
    if (file.type) {
      xhr.setRequestHeader('Content-Type', file.type);
    } else {
      xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    }

    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && ev.total > 0 && onProgress) {
        onProgress(Math.min(100, Math.round((ev.loaded / ev.total) * 100)));
      }
    };

    xhr.onerror = () => {
      reject(new ApiClientError(0, 'network_error', `Upload failed for ${file.name}`));
    };
    xhr.onabort = () => {
      reject(new ApiClientError(0, 'aborted', `Upload aborted for ${file.name}`));
    };
    xhr.onload = () => {
      let body: Record<string, unknown> = {};
      try {
        body = JSON.parse(xhr.responseText || '{}') as Record<string, unknown>;
      } catch {
        body = {};
      }
      if (xhr.status < 200 || xhr.status >= 300) {
        const errObj =
          body.error && typeof body.error === 'object'
            ? (body.error as Record<string, unknown>)
            : null;
        const msg = String(errObj?.message ?? body.detail ?? `Upload failed (HTTP ${xhr.status})`);
        reject(new ApiClientError(xhr.status, String(errObj?.code ?? `http_${xhr.status}`), msg));
        return;
      }
      onProgress?.(100);
      resolve({
        ok: body.ok !== false,
        path: String(body.path ?? `${safeDir.replace(/\/+$/, '')}/${file.name}`),
        filename: String(body.filename ?? file.name),
        size: asNum(body.size, file.size),
      });
    };

    xhr.send(file);
  });
}

export function downloadSessionFileUrl(sessionId: string, filePath: string): string {
  return `/api/v1/sessions/${encodeURIComponent(sessionId)}/files/download?path=${encodeURIComponent(filePath)}`;
}

export async function deleteSessionFile(sessionId: string, filePath: string): Promise<void> {
  await apiRequest(
    `/api/v1/sessions/${encodeURIComponent(sessionId)}/files?path=${encodeURIComponent(filePath)}`,
    { method: 'DELETE' }
  );
}

export function buildTerminalWsUrl(
  sessionId: string,
  cols?: number,
  rows?: number
): string {
  const proto =
    typeof window !== 'undefined' && window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const host = typeof window !== 'undefined' ? window.location.host : '127.0.0.1:8000';
  const params = new URLSearchParams();
  if (typeof cols === 'number' && cols > 0) params.set('cols', String(Math.floor(cols)));
  if (typeof rows === 'number' && rows > 0) params.set('rows', String(Math.floor(rows)));
  const qs = params.toString();
  return `${proto}//${host}/api/v1/sessions/${encodeURIComponent(sessionId)}/terminal/ws${qs ? `?${qs}` : ''}`;
}
