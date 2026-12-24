"""SSH multi-port tunnel supervisor with owner tracking, stderr drain, env allowlist & process-tree cleanup."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import subprocess
from typing import Any

from ..config import Settings
from ..providers.base import ColabProvider
from .events import EventBus

logger = logging.getLogger(__name__)

_SAFE_SSH_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "USER",
    "USERNAME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_RUNTIME_DIR",
    "TMP",
    "TEMP",
    "TMPDIR",
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
    "LANG",
    "LC_ALL",
    "SSH_AUTH_SOCK",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "NO_PROXY",
    "no_proxy",
)


class TunnelService:
    """Supervises local loopback SSH port forwards to the active Colab VM."""

    def __init__(
        self,
        settings: Settings,
        provider: ColabProvider,
        events: EventBus,
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.events = events

        self._lock = asyncio.Lock()
        self._proc: asyncio.subprocess.Process | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._alive: bool = False
        self._generation: int = 0
        self._session_id: str | None = None
        self._session_name: str | None = None
        self._provider_id: str | None = None
        self._owner: str | None = None
        self._tool_ready: dict[str, bool] = {
            "marimo": bool(provider.is_mock),
            "llama": False,
            "comfy": False,
            "webui": False,
            "files": False,
            "tb": False,
        }

    def _build_ssh_env(self) -> dict[str, str]:
        env: dict[str, str] = {}
        for key in _SAFE_SSH_ENV_KEYS:
            val = os.environ.get(key)
            if val is not None:
                env[key] = val
        if self.settings.http_proxy:
            env["HTTP_PROXY"] = self.settings.http_proxy
            env["http_proxy"] = self.settings.http_proxy
        if self.settings.https_proxy:
            env["HTTPS_PROXY"] = self.settings.https_proxy
            env["https_proxy"] = self.settings.https_proxy
        if self.settings.keyring_backend:
            env["PYTHON_KEYRING_BACKEND"] = self.settings.keyring_backend
        if self.settings.colab_config_dir is not None:
            env["COLAB_CONFIG_DIR"] = str(self.settings.colab_config_dir)
        return env

    @property
    def active_session_id(self) -> str | None:
        return self._session_id if self._alive else None

    @property
    def active_session_name(self) -> str | None:
        return self._session_name if self._alive else None

    @property
    def active_owner(self) -> str | None:
        return self._owner if self._alive else None

    @property
    def generation(self) -> int:
        return self._generation

    def get_binding_snapshot(self) -> dict[str, Any]:
        """Atomic immutable tunnel binding snapshot for race-free proxy authorization + dial (P0-11)."""
        st = self.get_status()
        return {
            "alive": bool(st["alive"]),
            "session_id": st["session_id"],
            "owner": st["owner"],
            "generation": int(st["generation"]),
            "ports": dict(st["ports"]),
        }

    def get_status(self) -> dict[str, Any]:
        """Instant non-blocking tunnel status snapshot for GET /api/v1/state."""
        alive = self._alive
        if self._proc is not None and self._proc.returncode is not None:
            alive = False
            self._alive = False
            self._generation += 1
            for key in ("llama", "comfy", "webui", "files", "tb"):
                self._tool_ready[key] = False
        return {
            "alive": alive,
            "session": self._session_name if alive else None,
            "session_id": self._session_id if alive else None,
            "owner": self._owner if alive else None,
            "generation": self._generation,
            "simulated": bool(self.provider.is_mock),
            "ports": dict(self._tool_ready),
        }

    def mark_tool_ready(self, tool_key: str, ready: bool = True) -> None:
        if tool_key in self._tool_ready:
            self._tool_ready[tool_key] = bool(ready)

    async def probe_local_ports(self, timeout_s: float = 0.25) -> dict[str, bool]:
        """Non-blocking loopback HTTP/TCP health probe for local tool ports."""
        if self.provider.is_mock:
            return dict(self._tool_ready)

        results: dict[str, bool] = {}
        for key, local_port in self.settings.proxy_ports.items():
            ok = await self._http_or_tcp_probe(key, local_port, timeout_s=timeout_s)
            results[key] = ok
            self._tool_ready[key] = ok
        return results

    async def probe_tool_port(self, tool_key: str, timeout_s: float = 0.35) -> bool:
        """Probe a single loopback tool port requiring an application-level healthy HTTP status."""
        if self.provider.is_mock:
            return bool(self._tool_ready.get(tool_key, False))
        port = self.settings.proxy_ports.get(tool_key)
        if port is None:
            return False
        ok = await self._http_or_tcp_probe(tool_key, port, timeout_s=timeout_s)
        self._tool_ready[tool_key] = ok
        return ok

    @staticmethod
    async def _http_or_tcp_probe(tool_key: str, port: int, timeout_s: float = 0.3) -> bool:
        """Require a real non-404/non-5xx HTTP response on the loopback proxy target."""
        path_map = {
            "marimo": "/",
            "llama": "/",
            "comfy": "/system_stats",
            "webui": "/health",
            "files": "/files/health",
            "tb": "/tb/",
        }
        req_path = path_map.get(tool_key, "/")
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection("127.0.0.1", port), timeout=timeout_s
            )
            try:
                req = (
                    f"GET {req_path} HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{port}\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("ascii")
                writer.write(req)
                await asyncio.wait_for(writer.drain(), timeout=timeout_s)
                status_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
                parts = status_line.decode("ascii", errors="replace").split()
                if len(parts) >= 2 and parts[1].isdigit():
                    code = int(parts[1])
                    return 200 <= code < 400
                return False
            finally:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()
        except Exception:
            return False

    @staticmethod
    async def _drain_stderr(proc: asyncio.subprocess.Process, session_name: str) -> None:
        """Continuously drain SSH stderr so pipe buffers never stall long-lived tunnels."""
        if proc.stderr is None:
            return
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    logger.debug("SSH tunnel [%s] stderr: %s", session_name, text[:300])
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    async def start(
        self,
        *,
        session_name: str,
        provider_id: str,
        session_id: str | None = None,
        owner: str | None = None,
    ) -> dict[str, Any]:
        """Start (or simulate in mock mode) SSH multi-port forwarding for a running session."""
        async with self._lock:
            await self._teardown_locked()
            self._session_id = session_id
            self._session_name = session_name
            self._provider_id = provider_id
            self._owner = owner or "local"

            port_forwards = {
                local_port: remote_port
                for local_port, remote_port in self.settings.tunnel_port_map.values()
            }

            if self.provider.is_mock:
                self._generation += 1
                self._alive = True
                self._tool_ready["marimo"] = True
                await self.events.publish(
                    level="info",
                    event_type="tunnel.started",
                    entity_id=session_id or session_name,
                    owner=self._owner,
                    message=f"Simulated SSH multi-port tunnel connected for session '{session_name}'",
                    payload={"ports": port_forwards, "mock": True},
                )
                return self.get_status()

            argv = self.provider.build_ssh_tunnel_command(
                provider_id, port_forwards, name=session_name
            )
            if not argv:
                self._alive = False
                await self.events.publish(
                    level="warn",
                    event_type="tunnel.unavailable",
                    entity_id=session_id or session_name,
                    owner=self._owner,
                    message="SSH tunnel command unavailable; check ssh and google-colab-cli installation",
                )
                return self.get_status()

            spawn_kwargs: dict[str, Any] = {
                "stdout": asyncio.subprocess.DEVNULL,
                "stderr": asyncio.subprocess.PIPE,
                "env": self._build_ssh_env(),
            }
            if os.name == "posix":
                spawn_kwargs["start_new_session"] = True
            elif hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
                spawn_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

            try:
                self._proc = await asyncio.create_subprocess_exec(*argv, **spawn_kwargs)
                self._stderr_task = asyncio.create_task(
                    self._drain_stderr(self._proc, session_name),
                    name=f"tunnel-stderr-{session_name}",
                )
                await asyncio.sleep(0.15)
                if self._proc.returncode is not None:
                    await self._teardown_locked()
                    logger.warning("SSH tunnel exited immediately for session '%s'", session_name)
                    await self.events.publish(
                        level="error",
                        event_type="tunnel.error",
                        entity_id=session_id or session_name,
                        owner=owner or "local",
                        message=f"SSH tunnel failed to bind local ports for session '{session_name}'",
                    )
                    return self.get_status()

                self._generation += 1
                self._alive = True
                await self.events.publish(
                    level="success",
                    event_type="tunnel.started",
                    entity_id=session_id or session_name,
                    owner=self._owner,
                    message=f"SSH multi-port tunnel established for session '{session_name}'",
                    payload={"ports": port_forwards},
                )
            except asyncio.CancelledError:
                # Guarantee serialized teardown completes BEFORE releasing self._lock even under repeated CancelledError (P1-07!)
                await self._run_teardown_uninterruptible()
                raise
            except Exception as exc:
                await self._run_teardown_uninterruptible()
                logger.warning("Failed to start SSH tunnel: %s", exc)
                await self.events.publish(
                    level="error",
                    event_type="tunnel.error",
                    entity_id=session_id or session_name,
                    owner=owner or "local",
                    message=f"SSH tunnel start failed for session '{session_name}'",
                )
            return self.get_status()

    async def stop(
        self,
        *,
        session_name: str | None = None,
        session_id: str | None = None,
        owner: str | None = None,
    ) -> dict[str, Any]:
        """Safely tear down SSH tunnel process tree and reset remote tool port states."""
        async with self._lock:
            if session_id is not None and self._session_id not in (None, session_id):
                return self.get_status()
            if session_name is not None and self._session_name not in (None, session_name):
                return self.get_status()
            prev_session = self._session_name
            prev_sid = self._session_id
            prev_owner = owner or self._owner
            await self._teardown_locked()
            if prev_session:
                await self.events.publish(
                    level="info",
                    event_type="tunnel.stopped",
                    entity_id=prev_sid or prev_session,
                    owner=prev_owner,
                    message=f"SSH tunnel closed for session '{prev_session}'",
                )
            return self.get_status()

    async def restart(
        self,
        *,
        session_name: str,
        provider_id: str,
        session_id: str | None = None,
        owner: str | None = None,
    ) -> dict[str, Any]:
        await self.stop(session_name=session_name, session_id=session_id, owner=owner)
        return await self.start(
            session_name=session_name,
            provider_id=provider_id,
            session_id=session_id,
            owner=owner,
        )

    @staticmethod
    async def _kill_process_tree(proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        if os.name == "posix" and proc.pid:
            with contextlib.suppress(Exception):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
                return
            except asyncio.TimeoutError:
                with contextlib.suppress(Exception):
                    os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                return

        if os.name == "nt" and proc.pid:
            # Kill entire Windows descendant process tree (ssh + ProxyCommand colab child!)
            with contextlib.suppress(Exception):
                tk = await asyncio.create_subprocess_exec(
                    "taskkill",
                    "/F",
                    "/T",
                    "/PID",
                    str(proc.pid),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                await asyncio.wait_for(tk.wait(), timeout=4.0)
        with contextlib.suppress(Exception):
            if proc.returncode is None:
                proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            with contextlib.suppress(Exception):
                proc.kill()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(proc.wait(), timeout=2.0)

    async def _run_teardown_uninterruptible(self) -> None:
        """Await _teardown_locked() to completion BEFORE releasing self._lock, surviving repeated CancelledError."""
        task = asyncio.ensure_future(self._teardown_locked())
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break

    async def _teardown_locked(self) -> None:
        """Detach and clear tunnel bindings synchronously, then reap subprocess tree uninterruptibly."""
        proc = self._proc
        self._proc = None
        stderr_task = self._stderr_task
        self._stderr_task = None

        # Clear bindings synchronously BEFORE any await so no concurrent/replacement tunnel
        # can ever have its state invalidated after a process-reap await (P1-07!).
        self._alive = False
        self._generation += 1
        self._session_id = None
        self._session_name = None
        self._provider_id = None
        self._owner = None
        for key in ("llama", "comfy", "webui", "files", "tb"):
            self._tool_ready[key] = False
        if self.provider.is_mock:
            self._tool_ready["marimo"] = True

        if proc is not None and proc.returncode is None:
            kill_task = asyncio.ensure_future(self._kill_process_tree(proc))
            while not kill_task.done():
                try:
                    await asyncio.shield(kill_task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break

        if stderr_task is not None and not stderr_task.done():
            stderr_task.cancel()
            while not stderr_task.done():
                try:
                    await asyncio.shield(stderr_task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
