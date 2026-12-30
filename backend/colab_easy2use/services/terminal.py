"""Interactive Web Terminal session abstraction (POSIX PTY over `colab ssh` + realistic mock shell)."""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import errno
import os
import posixpath
import shlex
import signal
import struct
import tempfile
import uuid
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from ..config import GPU_BY_ID

MAX_TERMINALS_PER_SESSION: int = 3
MAX_INPUT_BYTES: int = 65_536

MIN_COLS: int = 20
MAX_COLS: int = 300
MIN_ROWS: int = 8
MAX_ROWS: int = 120

_PTY_READ_CHUNK: int = 4096
_OUTPUT_QUEUE_MAXSIZE: int = 256
_OUTPUT_QUEUE_RESUME_WATERMARK: int = 128

_SAFE_TERMINAL_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "USER",
    "USERNAME",
    "USERPROFILE",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_RUNTIME_DIR",
    "TMP",
    "TEMP",
    "TMPDIR",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "http_proxy",
    "https_proxy",
    "NO_PROXY",
    "no_proxy",
    "PYTHON_KEYRING_BACKEND",
    "COLAB_CLI_PUBLIC_API",
    "COLAB_CLI_REQUEST_TIMEOUT",
    "COLAB_CONFIG_DIR",
)


class TerminalLimitError(RuntimeError):
    """Raised when a session already has MAX_TERMINALS_PER_SESSION active terminals."""


def clamp_terminal_size(cols: Any, rows: Any) -> tuple[int, int]:
    """Clamp requested terminal dimensions to safe bounds (20..300 x 8..120)."""
    try:
        c = int(cols)
    except (TypeError, ValueError):
        c = 120
    try:
        r = int(rows)
    except (TypeError, ValueError):
        r = 32
    return (max(MIN_COLS, min(MAX_COLS, c)), max(MIN_ROWS, min(MAX_ROWS, r)))


def _build_safe_pty_env(provider: Any) -> dict[str, str]:
    """Build allowlisted subprocess environment for interactive SSH PTY (strips control-plane secrets)."""
    env_builder = getattr(provider, "_build_env", None)
    if callable(env_builder):
        raw_env = env_builder()
        env = dict(raw_env) if isinstance(raw_env, dict) else {}
    else:
        env = {}
        for key in _SAFE_TERMINAL_ENV_KEYS:
            val = os.environ.get(key)
            if val is not None:
                env[key] = val
    # Never leak gateway SSH agent or DBus session bus into multi-tenant terminal subprocesses.
    env.pop("SSH_AUTH_SOCK", None)
    env.pop("DBUS_SESSION_BUS_ADDRESS", None)
    env["TERM"] = "xterm-256color"
    env["COLORTERM"] = "truecolor"
    return env


def _set_pty_winsize(fd: int, cols: int, rows: int) -> None:
    """Apply TIOCSWINSZ ioctl on POSIX PTY master fd."""
    if os.name != "posix":
        return
    import fcntl  # type: ignore[import-not-found]
    import termios  # type: ignore[import-not-found]

    c, r = clamp_terminal_size(cols, rows)
    winsz = struct.pack("HHHH", r, c, 0, 0)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, winsz)


def _format_mock_nvidia_smi(accelerator: str) -> str:
    acc = (accelerator or "L4").strip().upper()
    spec = GPU_BY_ID.get(acc)
    gpu_name = spec.name if spec is not None else acc
    vram_mb = int((spec.vram_gb if spec is not None else 24) * 1024)
    max_tdp = {"T4": 70, "L4": 72, "A100": 400, "G4": 300, "H100": 700}.get(acc, 150)
    used_mb = min(1420, max(256, vram_mb // 12))
    draw_w = max(18, int(max_tdp * 0.24))
    lines = [
        "+-----------------------------------------------------------------------------------------+",
        "| NVIDIA-SMI 550.90.07              Driver Version: 550.90.07      CUDA Version: 12.4     |",
        "|-----------------------------------------+------------------------+----------------------+",
        "| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |",
        "| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |",
        "|=========================================+========================+======================|",
        f"|   0  {gpu_name:<28}  Off  |   00000000:00:04.0 Off |                    0 |",
        f"| N/A   44C    P0             {draw_w:>3}W / {max_tdp:>3}W |  {used_mb:>6}MiB / {vram_mb:>6}MiB |      4%      Default |",
        "+-----------------------------------------+------------------------+----------------------+",
        "| Processes:                                                                              |",
        "|  GPU   GI   CI        PID   Type   Process name                              GPU Memory |",
        "|=========================================================================================|",
        "|  No running processes found                                                             |",
        "+-----------------------------------------------------------------------------------------+",
    ]
    return "\r\n".join(lines) + "\r\n"


class TerminalSession(ABC):
    """Abstract interactive terminal bound to a single running GPU session."""

    def __init__(
        self,
        *,
        session_id: str,
        session_name: str,
        is_mock: bool,
        cwd: str = "/content",
    ) -> None:
        self.terminal_id: str = uuid.uuid4().hex[:12]
        self.session_id: str = session_id
        self.session_name: str = session_name
        self.is_mock: bool = is_mock
        self.cwd: str = cwd
        self._closed: bool = False

    @property
    def closed(self) -> bool:
        return self._closed

    @abstractmethod
    async def write(self, data: str) -> None:
        """Write UTF-8 terminal input (capped at MAX_INPUT_BYTES)."""

    @abstractmethod
    async def resize(self, cols: int, rows: int) -> None:
        """Resize the terminal viewport."""

    @abstractmethod
    async def read_loop(self, on_output: Callable[[str], Awaitable[None]]) -> None:
        """Stream decoded UTF-8 terminal output until EOF or close()."""

    @abstractmethod
    async def close(self) -> None:
        """Idempotently close the terminal and release all underlying OS resources."""


class PosixPtyTerminalSession(TerminalSession):
    """Real POSIX PTY session attached to `colab ssh -s <name>` subprocess."""

    def __init__(
        self,
        *,
        session_id: str,
        session_name: str,
        provider_id: str,
        provider: Any,
        cols: int = 120,
        rows: int = 32,
    ) -> None:
        super().__init__(
            session_id=session_id,
            session_name=session_name,
            is_mock=False,
            cwd="/content",
        )
        self._provider_id = provider_id
        self._provider = provider
        self._cols, self._rows = clamp_terminal_size(cols, rows)
        self._master_fd: int | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._pgid: int | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._reader_registered: bool = False
        self._output_queue: asyncio.Queue[bytes | None] = asyncio.Queue(
            maxsize=_OUTPUT_QUEUE_MAXSIZE
        )
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._close_lock = asyncio.Lock()

    async def start(self) -> None:
        if os.name != "posix":
            raise RuntimeError("PosixPtyTerminalSession is only supported on POSIX platforms")
        import pty  # type: ignore[import-not-found]

        build_argv = getattr(self._provider, "build_interactive_ssh_argv", None)
        if not callable(build_argv):
            raise RuntimeError("Active provider does not support interactive SSH terminals")

        # Prefer session_name for `colab ssh -s <name>` (google-colab-cli 0.8.1 grammar)
        target = self.session_name or self._provider_id
        argv = build_argv(target)
        if not argv or not isinstance(argv, (list, tuple)):
            raise RuntimeError("Interactive SSH command is unavailable on this host")

        env = _build_safe_pty_env(self._provider)
        master_fd, slave_fd = pty.openpty()
        spawned = False
        try:
            _set_pty_winsize(master_fd, self._cols, self._rows)
            os.set_blocking(master_fd, False)
            self._proc = await asyncio.create_subprocess_exec(
                *[str(a) for a in argv],
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                env=env,
                start_new_session=True,
                close_fds=True,
            )
            spawned = True
            self._pgid = self._proc.pid
            self._master_fd = master_fd
        finally:
            # Always close slave_fd in parent immediately after spawn (or on spawn error)
            with contextlib.suppress(OSError):
                os.close(slave_fd)
            if not spawned:
                with contextlib.suppress(OSError):
                    os.close(master_fd)

        self._loop = asyncio.get_running_loop()
        self._add_reader()

    def _add_reader(self) -> None:
        if not self._reader_registered and not self._closed and self._loop is not None and self._master_fd is not None:
            self._loop.add_reader(self._master_fd, self._on_master_readable)
            self._reader_registered = True

    def _remove_reader(self) -> None:
        if self._reader_registered and self._loop is not None and self._master_fd is not None:
            with contextlib.suppress(Exception):
                self._loop.remove_reader(self._master_fd)
        self._reader_registered = False

    def _enqueue_sentinel(self) -> None:
        try:
            self._output_queue.put_nowait(None)
        except asyncio.QueueFull:
            with contextlib.suppress(asyncio.QueueEmpty):
                self._output_queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                self._output_queue.put_nowait(None)

    def _on_master_readable(self) -> None:
        fd = self._master_fd
        if fd is None or self._closed:
            self._remove_reader()
            self._enqueue_sentinel()
            return
        if self._output_queue.full():
            self._remove_reader()
            return
        try:
            data = os.read(fd, _PTY_READ_CHUNK)
        except BlockingIOError:
            return
        except OSError as exc:
            if exc.errno in (errno.EIO, errno.EBADF):
                self._remove_reader()
                self._enqueue_sentinel()
                return
            self._remove_reader()
            self._enqueue_sentinel()
            return
        if not data:
            self._remove_reader()
            self._enqueue_sentinel()
            return
        try:
            self._output_queue.put_nowait(data)
        except asyncio.QueueFull:
            self._remove_reader()
        else:
            if self._output_queue.full():
                self._remove_reader()

    async def write(self, data: str) -> None:
        if self._closed or self._master_fd is None or not data:
            return
        raw = data.encode("utf-8", errors="replace")
        if len(raw) > MAX_INPUT_BYTES:
            raw = raw[:MAX_INPUT_BYTES]
        view = memoryview(raw)
        written = 0
        attempts = 0
        while written < len(view) and not self._closed:
            fd = self._master_fd
            if fd is None:
                return
            try:
                n = os.write(fd, view[written:])
                if n <= 0:
                    break
                written += n
                attempts = 0
            except BlockingIOError:
                attempts += 1
                if attempts > 100:
                    break
                await asyncio.sleep(0.01)
            except OSError as exc:
                if exc.errno in (errno.EIO, errno.EBADF, errno.EPIPE):
                    break
                raise

    async def resize(self, cols: int, rows: int) -> None:
        c, r = clamp_terminal_size(cols, rows)
        self._cols, self._rows = c, r
        if self._closed or self._master_fd is None:
            return
        with contextlib.suppress(OSError):
            _set_pty_winsize(self._master_fd, c, r)

    async def read_loop(self, on_output: Callable[[str], Awaitable[None]]) -> None:
        try:
            while True:
                chunk = await self._output_queue.get()
                if (
                    not self._closed
                    and not self._reader_registered
                    and self._output_queue.qsize() <= _OUTPUT_QUEUE_RESUME_WATERMARK
                ):
                    self._add_reader()
                if chunk is None:
                    break
                text = self._decoder.decode(chunk, final=False)
                if text:
                    await on_output(text)
            tail = self._decoder.decode(b"", final=True)
            if tail:
                await on_output(tail)
        except asyncio.CancelledError:
            raise
        finally:
            await self.close()

    async def close(self) -> None:
        async with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._remove_reader()

            proc = self._proc
            self._proc = None
            pgid = self._pgid if self._pgid is not None else (proc.pid if proc is not None else None)
            self._pgid = None
            if pgid is not None:
                group_alive = True
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except ProcessLookupError:
                    group_alive = False
                except (PermissionError, OSError):
                    group_alive = False

                if proc is not None and proc.returncode is None:
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=0.4)
                    except (asyncio.TimeoutError, Exception):
                        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                            os.killpg(pgid, signal.SIGKILL)
                        with contextlib.suppress(asyncio.TimeoutError, Exception):
                            await asyncio.wait_for(proc.wait(), timeout=0.5)
                    else:
                        # Ensure descendant processes (e.g. ProxyCommand) in the same pgid are reaped.
                        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                            os.killpg(pgid, signal.SIGKILL)
                else:
                    if group_alive:
                        await asyncio.sleep(0.05)
                        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                            os.killpg(pgid, signal.SIGKILL)
                    if proc is not None:
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(proc.wait(), timeout=0.2)

            fd = self._master_fd
            self._master_fd = None
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)

            self._enqueue_sentinel()


class MockTerminalSession(TerminalSession):
    """Realistic interactive mock shell used when provider.is_mock or on non-POSIX hosts."""

    def __init__(
        self,
        *,
        session_id: str,
        session_name: str,
        provider_id: str,
        accelerator: str,
        provider: Any,
        cols: int = 120,
        rows: int = 32,
    ) -> None:
        super().__init__(
            session_id=session_id,
            session_name=session_name,
            is_mock=True,
            cwd="/content",
        )
        self._provider_id = provider_id
        self._accelerator = (accelerator or "L4").strip().upper()
        self._provider = provider
        self._cols, self._rows = clamp_terminal_size(cols, rows)
        self._line_buf: str = ""
        self._last_was_cr: bool = False
        self._esc_state: int = 0  # 0=normal, 1=seen ESC, 2=inside CSI
        self._output_queue: asyncio.Queue[str | None] = asyncio.Queue(
            maxsize=_OUTPUT_QUEUE_MAXSIZE
        )
        self._mock_dirs: set[str] = {"/content", "/content/sample_data"}
        self._mock_files: dict[str, str] = {
            "/content/README.txt": (
                "colab_easy2use mock runtime filesystem (/content)\n"
                "0 CU spent — commands execute in an isolated local simulator.\n"
            ),
            "/content/sample_data/hello.py": "print('hello from colab mock runtime')\n",
        }
        self._close_lock = asyncio.Lock()

        banner = (
            f"Connected to mock runtime '{session_name}' ({self._accelerator}) — 0 CU spent\r\n"
            "Type 'help' for available commands.\r\n"
        )
        self._put_output_drop_oldest(banner + self._prompt())

    def _put_output_drop_oldest(self, item: str | None) -> None:
        try:
            self._output_queue.put_nowait(item)
        except asyncio.QueueFull:
            with contextlib.suppress(asyncio.QueueEmpty):
                self._output_queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                self._output_queue.put_nowait(item)

    def _prompt(self) -> str:
        return f"root@colab-mock:{self.cwd}# "

    def _emit(self, text: str) -> None:
        if not self._closed and text:
            self._put_output_drop_oldest(text)

    def _resolve_path(self, raw: str) -> str:
        if not raw or raw == "~":
            return "/content"
        joined = raw if raw.startswith("/") else posixpath.join(self.cwd, raw)
        norm = posixpath.normpath(joined)
        if not norm.startswith("/"):
            norm = "/" + norm
        return norm

    async def write(self, data: str) -> None:
        if self._closed or not data:
            return
        if len(data.encode("utf-8", errors="replace")) > MAX_INPUT_BYTES:
            data = data[: MAX_INPUT_BYTES // 4]

        for ch in data:
            if self._closed:
                return

            # Gracefully skip ANSI CSI escape sequences (e.g. arrow keys)
            if self._esc_state == 1:
                if ch == "[":
                    self._esc_state = 2
                else:
                    self._esc_state = 0
                continue
            if self._esc_state == 2:
                if "@" <= ch <= "~":
                    self._esc_state = 0
                continue

            if ch == "\x1b":
                self._esc_state = 1
                continue

            # Deduplicate CRLF
            if ch == "\n" and self._last_was_cr:
                self._last_was_cr = False
                continue
            self._last_was_cr = ch == "\r"

            if ch == "\x03":  # Ctrl+C
                self._line_buf = ""
                self._emit("^C\r\n" + self._prompt())
                continue
            if ch == "\x04":  # Ctrl+D
                if not self._line_buf:
                    self._emit("logout\r\n")
                    await self.close()
                    return
                continue
            if ch in ("\x7f", "\x08"):  # Backspace / DEL
                if self._line_buf:
                    self._line_buf = self._line_buf[:-1]
                    self._emit("\b \b")
                continue
            if ch in ("\r", "\n"):
                cmd_line = self._line_buf
                self._line_buf = ""
                self._emit("\r\n")
                await self._execute_line(cmd_line)
                if not self._closed:
                    self._emit(self._prompt())
                continue
            if ch == "\t":
                self._line_buf += "  "
                self._emit("  ")
                continue
            if ord(ch) >= 32:
                self._line_buf += ch
                self._emit(ch)

    async def _list_dir_entries(self, target_dir: str) -> list[dict[str, Any]]:
        list_fn = getattr(self._provider, "list_files", None)
        if callable(list_fn):
            with contextlib.suppress(Exception):
                res = await list_fn(self._provider_id, target_dir, name=self.session_name)
                if isinstance(res, list):
                    return res

        # Built-in mock tree fallback
        prefix = target_dir.rstrip("/") + "/"
        items: dict[str, dict[str, Any]] = {}
        for d in sorted(self._mock_dirs):
            if d.startswith(prefix) and d != target_dir:
                rest = d[len(prefix) :]
                name = rest.split("/", 1)[0]
                if name and name not in items:
                    items[name] = {"name": name, "type": "dir", "size": 4096}
        for fpath, content in sorted(self._mock_files.items()):
            if fpath.startswith(prefix):
                rest = fpath[len(prefix) :]
                if "/" in rest:
                    dname = rest.split("/", 1)[0]
                    if dname and dname not in items:
                        items[dname] = {"name": dname, "type": "dir", "size": 4096}
                elif rest:
                    items[rest] = {
                        "name": rest,
                        "type": "file",
                        "size": len(content.encode("utf-8")),
                    }
        return [items[k] for k in sorted(items)]

    async def _read_mock_file(self, file_path: str) -> str | None:
        if file_path in self._mock_files:
            return self._mock_files[file_path]
        dl_fn = getattr(self._provider, "download_file", None)
        if callable(dl_fn):
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(delete=False) as tf:
                    tmp_path = Path(tf.name)
                os.chmod(tmp_path, 0o600)
                data = await dl_fn(self._provider_id, file_path, tmp_path, name=self.session_name)
                if isinstance(data, (bytes, bytearray)):
                    return data.decode("utf-8", errors="replace")
                if tmp_path.is_file() and tmp_path.stat().st_size > 0:
                    return tmp_path.read_bytes().decode("utf-8", errors="replace")
            except Exception:
                return None
            finally:
                if tmp_path is not None:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink(missing_ok=True)
        return None

    async def _execute_line(self, raw_line: str) -> None:
        stripped = raw_line.strip()
        if not stripped:
            return
        try:
            tokens = shlex.split(stripped)
        except ValueError as exc:
            self._emit(f"bash: syntax error: {exc}\r\n")
            return
        if not tokens:
            return

        cmd, args = tokens[0], tokens[1:]
        if cmd == "pwd":
            self._emit(f"{self.cwd}\r\n")
        elif cmd == "whoami":
            self._emit("root\r\n")
        elif cmd == "uname":
            if "-a" in args:
                self._emit(
                    "Linux colab-mock 6.1.85+ #1 SMP PREEMPT_DYNAMIC x86_64 x86_64 x86_64 GNU/Linux\r\n"
                )
            else:
                self._emit("Linux\r\n")
        elif cmd == "echo":
            self._emit(" ".join(args) + "\r\n")
        elif cmd == "clear":
            self._emit("\x1b[2J\x1b[H")
        elif cmd in ("exit", "logout"):
            self._emit("logout\r\n")
            await self.close()
        elif cmd == "help":
            self._emit(
                "Mock Colab Shell commands:\r\n"
                "  pwd, ls [-la] [path], cd [dir], cat <file>, mkdir [-p] <dir>,\r\n"
                "  echo <text>, whoami, uname -a, nvidia-smi, clear, help, exit\r\n"
            )
        elif cmd == "nvidia-smi":
            self._emit(_format_mock_nvidia_smi(self._accelerator))
        elif cmd == "cd":
            target = self._resolve_path(args[0]) if args else "/content"
            if target == "/" or target == "/content" or target.startswith("/content/"):
                if target in self._mock_dirs or target in ("/", "/content"):
                    self.cwd = target
                    return
                entries = await self._list_dir_entries(target)
                if entries:
                    self.cwd = target
                    return
            self._emit(f"bash: cd: {args[0] if args else target}: No such file or directory\r\n")
        elif cmd == "ls":
            long_fmt = False
            show_all = False
            path_arg: str | None = None
            for arg in args:
                if arg.startswith("-") and len(arg) > 1:
                    if "l" in arg:
                        long_fmt = True
                    if "a" in arg:
                        show_all = True
                elif path_arg is None:
                    path_arg = arg
            target_dir = self._resolve_path(path_arg) if path_arg else self.cwd
            entries = await self._list_dir_entries(target_dir)
            if show_all:
                entries = [
                    {"name": ".", "type": "dir", "size": 4096},
                    {"name": "..", "type": "dir", "size": 4096},
                    *entries,
                ]
            if not entries:
                return
            if long_fmt:
                lines = [f"total {len(entries) * 4}"]
                for ent in entries:
                    ename = str(ent.get("name") or "")
                    etype = str(ent.get("type") or "file").lower()
                    is_dir = bool(ent.get("is_dir")) or etype in ("dir", "directory")
                    mode = "drwxr-xr-x" if is_dir else "-rw-r--r--"
                    size = int(ent.get("size") or (4096 if is_dir else 0))
                    lines.append(f"{mode} 1 root root {size:>8} Jan 01 00:00 {ename}")
                self._emit("\r\n".join(lines) + "\r\n")
            else:
                names = [str(ent.get("name") or "") for ent in entries if ent.get("name")]
                self._emit("  ".join(names) + "\r\n")
        elif cmd == "mkdir":
            dirs = [a for a in args if not a.startswith("-")]
            if not dirs:
                self._emit("mkdir: missing operand\r\n")
                return
            for d in dirs:
                resolved = self._resolve_path(d)
                if resolved == "/content" or resolved.startswith("/content/"):
                    self._mock_dirs.add(resolved)
                else:
                    self._emit(f"mkdir: cannot create directory '{d}': Read-only mock root\r\n")
        elif cmd == "cat":
            if not args:
                self._emit("cat: missing file operand\r\n")
                return
            for arg in args:
                target = self._resolve_path(arg)
                content = await self._read_mock_file(target)
                if content is None:
                    self._emit(f"cat: {arg}: No such file or directory\r\n")
                else:
                    normalized = content.replace("\r\n", "\n").replace("\n", "\r\n")
                    if normalized and not normalized.endswith("\r\n"):
                        normalized += "\r\n"
                    self._emit(normalized)
        else:
            self._emit(
                f"bash: {cmd}: command not implemented in mock shell (try 'help')\r\n"
            )

    async def resize(self, cols: int, rows: int) -> None:
        self._cols, self._rows = clamp_terminal_size(cols, rows)

    async def read_loop(self, on_output: Callable[[str], Awaitable[None]]) -> None:
        try:
            while True:
                chunk = await self._output_queue.get()
                if chunk is None:
                    break
                await on_output(chunk)
        except asyncio.CancelledError:
            raise
        finally:
            await self.close()

    async def close(self) -> None:
        async with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._put_output_drop_oldest(None)


class TerminalSessionManager:
    """Tracks active interactive terminals per session and enforces MAX_TERMINALS_PER_SESSION."""

    def __init__(self, *, max_per_session: int = MAX_TERMINALS_PER_SESSION) -> None:
        self.max_per_session: int = max(1, int(max_per_session))
        self._by_session: dict[str, dict[str, TerminalSession]] = {}

    def active_count(self, session_id: str | None = None) -> int:
        if session_id is not None:
            return len(self._by_session.get(session_id, ()))
        return sum(len(bucket) for bucket in self._by_session.values())

    async def open(
        self,
        session: dict[str, Any],
        provider: Any,
        *,
        cols: int = 120,
        rows: int = 32,
    ) -> TerminalSession:
        session_id = str(session["id"])
        session_name = str(session.get("name") or session.get("provider_id") or session_id)
        provider_id = str(session.get("provider_id") or session_id)
        accelerator = str(session.get("accelerator") or "L4")

        bucket = self._by_session.setdefault(session_id, {})
        if len(bucket) >= self.max_per_session:
            raise TerminalLimitError(
                f"Maximum concurrent terminals ({self.max_per_session}) reached for session '{session_name}'"
            )

        c, r = clamp_terminal_size(cols, rows)
        use_mock = bool(getattr(provider, "is_mock", False)) or os.name != "posix"
        if use_mock:
            term: TerminalSession = MockTerminalSession(
                session_id=session_id,
                session_name=session_name,
                provider_id=provider_id,
                accelerator=accelerator,
                provider=provider,
                cols=c,
                rows=r,
            )
        else:
            pty_term = PosixPtyTerminalSession(
                session_id=session_id,
                session_name=session_name,
                provider_id=provider_id,
                provider=provider,
                cols=c,
                rows=r,
            )
            bucket[pty_term.terminal_id] = pty_term
            try:
                await pty_term.start()
            except BaseException:
                bucket.pop(pty_term.terminal_id, None)
                if not bucket:
                    self._by_session.pop(session_id, None)
                await pty_term.close()
                raise
            return pty_term

        bucket[term.terminal_id] = term
        return term

    def release(self, session_id: str, terminal_id: str) -> None:
        bucket = self._by_session.get(session_id)
        if bucket is None:
            return
        bucket.pop(terminal_id, None)
        if not bucket:
            self._by_session.pop(session_id, None)

    async def close_for_session(self, session_id: str) -> int:
        bucket = self._by_session.pop(session_id, None)
        if not bucket:
            return 0
        terms = list(bucket.values())
        await asyncio.gather(*(t.close() for t in terms), return_exceptions=True)
        return len(terms)

    async def close_all(self) -> int:
        all_terms: list[TerminalSession] = []
        for bucket in list(self._by_session.values()):
            all_terms.extend(bucket.values())
        self._by_session.clear()
        if not all_terms:
            return 0
        await asyncio.gather(*(t.close() for t in all_terms), return_exceptions=True)
        return len(all_terms)
