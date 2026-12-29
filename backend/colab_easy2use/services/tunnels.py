"""Multi-slot per-session SSH tunnel registry (20000-29999 dynamic loopback pool), immutable TunnelBinding & TunnelService adapter."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import random
import signal
import socket
import subprocess
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

from .. import __version__
from ..config import REMOTE_TOOL_PORTS, Settings
from ..providers.base import ColabProvider
from .events import EventBus

logger = logging.getLogger(__name__)

TUNNEL_LOOPBACK_HOST: str = "127.0.0.1"
TUNNEL_PORT_POOL_START: int = 20000
TUNNEL_PORT_POOL_END: int = 29999
TUNNEL_TCP_READY_TIMEOUT_S: float = 5.0
TUNNEL_RECONNECT_BACKOFF_S: tuple[float, ...] = (1.0, 3.0, 8.0)
TUNNEL_STABILITY_WINDOW_S: float = 60.0
MARIMO_HEALTHZ_PATH: str = "/marimo/healthz"
MARIMO_HEALTHZ_TIMEOUT_S: float = 1.0
MARIMO_EXPECTED_VERSION: str = __version__

SSH_TUNNEL_HARDENED_OPTIONS: tuple[str, ...] = (
    "-o",
    "ExitOnForwardFailure=yes",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=3",
    "-o",
    "ConnectTimeout=10",
)

TunnelState = Literal["STARTING", "READY", "RECONNECTING", "DEGRADED", "CLOSED"]
TunnelTeardownHook = Callable[["TunnelBinding"], Awaitable[None] | None]


@dataclass(frozen=True)
class TunnelBinding:
    """Immutable per-session tunnel identity and dynamic loopback port binding (P1-10)."""

    session_id: str
    owner: str
    generation: int
    tool_ports: Mapping[str, int]
    transport_key: str
    state: TunnelState = "READY"
    session_name: str | None = None
    provider_id: str | None = None

    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError("TunnelBinding.session_id must be non-empty")
        if not self.owner:
            raise ValueError("TunnelBinding.owner must be non-empty")
        if self.generation < 0:
            raise ValueError("TunnelBinding.generation must be >= 0")
        if not self.transport_key:
            raise ValueError("TunnelBinding.transport_key must be non-empty")
        normalized_ports: dict[str, int] = {}
        for tool_key, port in self.tool_ports.items():
            port_int = int(port)
            if not (1 <= port_int <= 65535):
                raise ValueError(f"Invalid loopback port {port_int} for tool {tool_key!r}")
            normalized_ports[str(tool_key)] = port_int
        object.__setattr__(self, "tool_ports", MappingProxyType(normalized_ports))

    @staticmethod
    def make_transport_key(session_id: str, generation: int) -> str:
        return f"{session_id}:{generation}"

    def port_for(self, tool_key: str) -> int | None:
        return self.tool_ports.get(tool_key)

    def matches(self, *, session_id: str, owner: str, generation: int) -> bool:
        return (
            self.session_id == session_id
            and self.owner == owner
            and self.generation == generation
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "owner": self.owner,
            "generation": self.generation,
            "tool_ports": dict(self.tool_ports),
            "transport_key": self.transport_key,
            "state": self.state,
            "session_name": self.session_name,
            "provider_id": self.provider_id,
        }


@runtime_checkable
class TunnelRegistry(Protocol):
    """Frozen multi-slot per-session loopback tunnel pool contract (20000-29999)."""

    port_pool_start: int
    port_pool_end: int

    async def open_tunnel(
        self,
        *,
        session_id: str,
        owner: str,
        session_name: str,
        provider_id: str,
        remote_tool_ports: Mapping[str, int] | None = None,
    ) -> TunnelBinding: ...

    async def close_tunnel(self, session_id: str, *, reason: str = "stopped") -> None: ...

    async def close_for_owner(self, owner: str, *, reason: str = "revoked") -> list[str]: ...

    async def close_all(self, *, reason: str = "shutdown") -> None: ...

    def get_binding(self, session_id: str) -> TunnelBinding | None: ...

    def resolve_binding(
        self,
        *,
        session_id: str | None = None,
        owner: str | None = None,
        is_admin: bool = False,
    ) -> TunnelBinding | None: ...

    def verify_binding(self, binding: TunnelBinding) -> bool: ...

    def list_bindings(self, *, owner: str | None = None) -> tuple[TunnelBinding, ...]: ...

    def get_status(self, *, session_id: str | None = None) -> dict[str, Any]: ...

    def mark_tool_ready(
        self,
        tool_key: str,
        ready: bool = True,
        *,
        session_id: str | None = None,
    ) -> None: ...

    async def probe_tool_port(
        self,
        tool_key: str,
        *,
        session_id: str | None = None,
        timeout_s: float = 0.35,
    ) -> bool: ...

    def register_teardown_hook(self, hook: TunnelTeardownHook) -> None: ...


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


def _is_loopback_port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((TUNNEL_LOOPBACK_HOST, port))
            return True
        except OSError:
            return False


def _inject_ssh_hardened_options(argv: list[str]) -> list[str]:
    """Ensure ExitOnForwardFailure=yes, ServerAliveInterval=15, ServerAliveCountMax=3, ConnectTimeout=10 are set."""
    if not argv:
        return argv
    joined = " ".join(argv)
    to_add: list[str] = []
    for idx in range(0, len(SSH_TUNNEL_HARDENED_OPTIONS), 2):
        opt_flag = SSH_TUNNEL_HARDENED_OPTIONS[idx]
        opt_val = SSH_TUNNEL_HARDENED_OPTIONS[idx + 1]
        key = opt_val.split("=", 1)[0]
        if key not in joined:
            to_add.extend([opt_flag, opt_val])
    if not to_add:
        return list(argv)
    # Insert right after executable name (`ssh`) when executable ends with ssh
    head = os.path.basename(argv[0]).lower()
    if "ssh" in head:
        return [argv[0], *to_add, *argv[1:]]
    return list(argv)


@dataclass
class _TunnelSlot:
    session_id: str
    owner: str
    session_name: str
    provider_id: str
    generation: int
    tool_ports: dict[str, int]
    remote_ports: dict[str, int]
    state: TunnelState = "STARTING"
    proc: asyncio.subprocess.Process | None = None
    stderr_task: asyncio.Task[None] | None = None
    monitor_task: asyncio.Task[None] | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    tool_ready: dict[str, bool] = field(default_factory=dict)
    tool_ready_meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    forward_ready: bool = False
    connected_at_mono: float = 0.0
    reconnect_attempts: int = 0

    @property
    def process_alive(self) -> bool:
        if self.proc is not None:
            return self.proc.returncode is None
        return self.state == "READY"

    def to_binding(self) -> TunnelBinding:
        return TunnelBinding(
            session_id=self.session_id,
            owner=self.owner,
            generation=self.generation,
            tool_ports=self.tool_ports,
            transport_key=TunnelBinding.make_transport_key(self.session_id, self.generation),
            state=self.state,
            session_name=self.session_name,
            provider_id=self.provider_id,
        )


class MultiSlotTunnelRegistry:
    """Per-session multi-slot SSH tunnel registry backed by dynamic 20000-29999 loopback pool."""

    def __init__(
        self,
        settings: Settings,
        provider: ColabProvider,
        events: EventBus,
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.events = events
        self.port_pool_start: int = int(
            getattr(settings, "tunnel_port_pool_start", TUNNEL_PORT_POOL_START)
        )
        self.port_pool_end: int = int(
            getattr(settings, "tunnel_port_pool_end", TUNNEL_PORT_POOL_END)
        )

        self._registry_lock = asyncio.Lock()
        self._slots: dict[str, _TunnelSlot] = {}
        self._allocated_ports: set[int] = set()
        self._next_port_cursor: int = self.port_pool_start
        self._generation_counter: int = 0
        self._primary_session_id: str | None = None
        self._teardown_hooks: list[TunnelTeardownHook] = []
        self._local_marimo_ready: bool = bool(provider.is_mock)
        self.last_marimo_error_code: str | None = None

    def register_teardown_hook(self, hook: TunnelTeardownHook) -> None:
        if hook not in self._teardown_hooks:
            self._teardown_hooks.append(hook)

    async def _fire_teardown_hooks(self, binding: TunnelBinding) -> None:
        for hook in tuple(self._teardown_hooks):
            with contextlib.suppress(Exception):
                res = hook(binding)
                if inspect.isawaitable(res):
                    await res

    def _allocate_loopback_ports(self, tool_keys: tuple[str, ...]) -> dict[str, int]:
        """Reserve disjoint free loopback ports inside [port_pool_start, port_pool_end]."""
        pool_size = (self.port_pool_end - self.port_pool_start) + 1
        assigned: dict[str, int] = {}
        try:
            for key in tool_keys:
                found: int | None = None
                for _ in range(pool_size):
                    cand = self._next_port_cursor
                    self._next_port_cursor += 1
                    if self._next_port_cursor > self.port_pool_end:
                        self._next_port_cursor = self.port_pool_start
                    if cand in self._allocated_ports:
                        continue
                    if self.provider.is_mock or _is_loopback_port_free(cand):
                        found = cand
                        break
                if found is None:
                    raise RuntimeError(
                        f"Exhausted loopback tunnel port pool {self.port_pool_start}-{self.port_pool_end}"
                    )
                self._allocated_ports.add(found)
                assigned[key] = found
        except BaseException:
            for port in assigned.values():
                self._allocated_ports.discard(port)
            raise
        return assigned

    def _release_loopback_ports(self, ports: Mapping[str, int]) -> None:
        for port in ports.values():
            self._allocated_ports.discard(int(port))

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

    @staticmethod
    async def _drain_stderr(proc: asyncio.subprocess.Process, session_name: str) -> None:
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

    @staticmethod
    async def _tcp_accept_ready(port: int, timeout_s: float = TUNNEL_TCP_READY_TIMEOUT_S) -> bool:
        deadline = asyncio.get_running_loop().time() + max(0.2, float(timeout_s))
        while asyncio.get_running_loop().time() < deadline:
            try:
                _reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(TUNNEL_LOOPBACK_HOST, port), timeout=0.35
                )
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()
                return True
            except Exception:
                await asyncio.sleep(0.1)
        return False

    @staticmethod
    async def _probe_marimo_healthz(
        port: int, timeout_s: float = MARIMO_HEALTHZ_TIMEOUT_S
    ) -> tuple[bool, str | None]:
        """Probe local Marimo dual-lab ASGI /marimo/healthz (1s timeout, no redirects, JSON + version check)."""
        eff_timeout = max(0.1, float(timeout_s))
        deadline = time.monotonic() + eff_timeout
        writer: asyncio.StreamWriter | None = None
        try:
            rem = max(0.05, deadline - time.monotonic())
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(TUNNEL_LOOPBACK_HOST, int(port)),
                timeout=rem,
            )
            req = (
                f"GET {MARIMO_HEALTHZ_PATH} HTTP/1.1\r\n"
                f"Host: {TUNNEL_LOOPBACK_HOST}:{int(port)}\r\n"
                "Accept: application/json\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(req)
            rem = max(0.05, deadline - time.monotonic())
            await asyncio.wait_for(writer.drain(), timeout=rem)

            raw_chunks = bytearray()
            while len(raw_chunks) < 65_536:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False, "MARIMO_TIMEOUT"
                chunk = await asyncio.wait_for(reader.read(8192), timeout=rem)
                if not chunk:
                    break
                raw_chunks.extend(chunk)
        except (asyncio.TimeoutError, TimeoutError):
            return False, "MARIMO_TIMEOUT"
        except Exception:
            return False, "MARIMO_OFFLINE"
        finally:
            if writer is not None:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()

        raw_bytes = bytes(raw_chunks)
        sep_idx = raw_bytes.find(b"\r\n\r\n")
        if sep_idx < 0:
            return False, "MARIMO_OFFLINE"
        header_block = raw_bytes[:sep_idx].decode("iso-8859-1", errors="replace")
        body_raw = raw_bytes[sep_idx + 4 :]
        lines = header_block.split("\r\n")
        if not lines:
            return False, "MARIMO_OFFLINE"
        parts = lines[0].split()
        if len(parts) < 2 or not parts[1].isdigit():
            return False, "MARIMO_OFFLINE"
        status_code = int(parts[1])

        # Explicitly reject 3xx redirects (zero redirect following).
        if 300 <= status_code < 400:
            return False, "MARIMO_OFFLINE"

        headers_lower: dict[str, str] = {}
        for hline in lines[1:]:
            if ":" in hline:
                hk, hv = hline.split(":", 1)
                headers_lower[hk.strip().lower()] = hv.strip()

        if "chunked" in headers_lower.get("transfer-encoding", "").lower():
            decoded = bytearray()
            pos = 0
            while pos < len(body_raw):
                crlf = body_raw.find(b"\r\n", pos)
                if crlf < 0:
                    break
                size_token = body_raw[pos:crlf].split(b";", 1)[0].strip()
                try:
                    chunk_len = int(size_token, 16)
                except ValueError:
                    break
                pos = crlf + 2
                if chunk_len <= 0:
                    break
                decoded.extend(body_raw[pos : pos + chunk_len])
                pos += chunk_len + 2
            body_bytes = bytes(decoded)
        else:
            body_bytes = body_raw

        payload: Any = None
        if body_bytes:
            with contextlib.suppress(Exception):
                payload = json.loads(body_bytes.decode("utf-8", errors="replace"))

        if status_code == 503 and isinstance(payload, dict):
            nbs = payload.get("notebooks")
            if isinstance(nbs, dict) and any(
                nbs.get(k) not in ("ready", True) for k in ("lora", "diffusion")
            ):
                return False, "MARIMO_NOTEBOOK_MISSING"
            return False, "MARIMO_OFFLINE"

        if status_code != 200 or not isinstance(payload, dict):
            return False, "MARIMO_OFFLINE"

        ver = payload.get("version")
        if ver is None or str(ver).strip() != MARIMO_EXPECTED_VERSION:
            return False, "MARIMO_VERSION_MISMATCH"

        notebooks = payload.get("notebooks")
        if not isinstance(notebooks, dict):
            return False, "MARIMO_NOTEBOOK_MISSING"
        for required_nb in ("lora", "diffusion"):
            if notebooks.get(required_nb) not in ("ready", True):
                return False, "MARIMO_NOTEBOOK_MISSING"

        if payload.get("ok") is False or str(payload.get("status", "ok")).lower() != "ok":
            return False, "MARIMO_NOTEBOOK_MISSING"
        return True, None

    @staticmethod
    async def _http_or_tcp_probe(tool_key: str, port: int, timeout_s: float = 0.3) -> bool:
        if tool_key == "marimo":
            ok, _err = await MultiSlotTunnelRegistry._probe_marimo_healthz(
                port, timeout_s=max(float(timeout_s), MARIMO_HEALTHZ_TIMEOUT_S)
            )
            return ok
        path_map = {
            "llama": "/",
            "comfy": "/system_stats",
            "webui": "/health",
            "files": "/files/health",
            "tb": "/tb/",
        }
        req_path = path_map.get(tool_key, "/")
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(TUNNEL_LOOPBACK_HOST, port), timeout=timeout_s
            )
            try:
                req = (
                    f"GET {req_path} HTTP/1.1\r\n"
                    f"Host: {TUNNEL_LOOPBACK_HOST}:{port}\r\n"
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

    async def _spawn_slot_process(self, slot: _TunnelSlot) -> bool:
        port_forwards = {
            slot.tool_ports[key]: remote_port
            for key, remote_port in slot.remote_ports.items()
            if key in slot.tool_ports
        }
        raw_argv = self.provider.build_ssh_tunnel_command(
            slot.provider_id, port_forwards, name=slot.session_name
        )
        if not raw_argv:
            slot.state = "DEGRADED"
            return False
        argv = _inject_ssh_hardened_options(list(raw_argv))
        spawn_kwargs: dict[str, Any] = {
            "stdout": asyncio.subprocess.DEVNULL,
            "stderr": asyncio.subprocess.PIPE,
            "env": self._build_ssh_env(),
        }
        if os.name == "posix":
            spawn_kwargs["start_new_session"] = True
        elif hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
            spawn_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        proc = await asyncio.create_subprocess_exec(*argv, **spawn_kwargs)
        slot.proc = proc
        slot.stderr_task = asyncio.create_task(
            self._drain_stderr(proc, slot.session_name),
            name=f"tunnel-stderr-{slot.session_id[:8]}",
        )
        await asyncio.sleep(0.15)
        if proc.returncode is not None:
            return False

        # Probe TCP readiness <= 5s on first forwarded port (active forward_ready probe).
        first_port = next(iter(port_forwards.keys()), None)
        if first_port is not None:
            slot.forward_ready = await self._tcp_accept_ready(
                first_port, timeout_s=TUNNEL_TCP_READY_TIMEOUT_S
            )
        else:
            slot.forward_ready = proc.returncode is None
        if proc.returncode is None:
            slot.connected_at_mono = time.monotonic()
        return proc.returncode is None

    async def _monitor_slot(self, slot: _TunnelSlot) -> None:
        """Bounded 3-step reconnect supervisor with 60s stability window & ±20% jitter (BE-08)."""
        try:
            while slot.state not in ("CLOSED", "DEGRADED"):
                proc = slot.proc
                if proc is None:
                    return
                await proc.wait()
                slot.forward_ready = False
                if slot.state == "CLOSED":
                    return
                # Reset reconnect counter ONLY if tunnel stayed stable >= 60s
                if slot.connected_at_mono > 0 and (time.monotonic() - slot.connected_at_mono) >= TUNNEL_STABILITY_WINDOW_S:
                    slot.reconnect_attempts = 0
                if slot.reconnect_attempts >= len(TUNNEL_RECONNECT_BACKOFF_S):
                    slot.state = "DEGRADED"
                    await self.events.publish(
                        level="error",
                        event_type="tunnel.degraded",
                        entity_id=slot.session_id,
                        owner=slot.owner,
                        message=f"SSH tunnel entered DEGRADED after {slot.reconnect_attempts} reconnect attempts",
                    )
                    return

                base_delay = TUNNEL_RECONNECT_BACKOFF_S[slot.reconnect_attempts]
                jittered_delay = base_delay * random.uniform(0.8, 1.2)
                slot.reconnect_attempts += 1
                slot.state = "RECONNECTING"
                await asyncio.sleep(jittered_delay)
                if slot.state == "CLOSED":
                    return

                async with slot.lock:
                    if slot.state == "CLOSED":
                        return
                    prev_binding = slot.to_binding()
                    await self._cleanup_slot_process(slot)
                    self._generation_counter += 1
                    slot.generation = self._generation_counter
                    await self._fire_teardown_hooks(prev_binding)
                    ok = await self._spawn_slot_process(slot)
                    if ok:
                        slot.state = "READY" if slot.forward_ready else "STARTING"
                    elif slot.reconnect_attempts >= len(TUNNEL_RECONNECT_BACKOFF_S):
                        slot.state = "DEGRADED"
                        return
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.warning("Tunnel monitor error for %s: %s", slot.session_id, exc)
            if slot.state != "CLOSED":
                slot.state = "DEGRADED"

    async def reconnect_slot(self, session_id: str) -> TunnelBinding | None:
        """Manually reconnect a DEGRADED or existing tunnel slot without stopping GPU billing (BE-08)."""
        slot = self._slots.get(session_id)
        if slot is None:
            return None
        async with slot.lock:
            if slot.state == "CLOSED":
                return None
            prev_binding = slot.to_binding()
            monitor = slot.monitor_task
            slot.monitor_task = None
            if monitor is not None and not monitor.done():
                monitor.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await monitor
            await self._cleanup_slot_process(slot)
            self._generation_counter += 1
            slot.generation = self._generation_counter
            slot.reconnect_attempts = 0
            slot.forward_ready = False
            await self._fire_teardown_hooks(prev_binding)
            if self.provider.is_mock:
                slot.forward_ready = True
                slot.state = "READY"
                slot.connected_at_mono = time.monotonic()
                return slot.to_binding()
            ok = await self._spawn_slot_process(slot)
            if ok:
                slot.state = "READY" if slot.forward_ready else "STARTING"
                slot.monitor_task = asyncio.create_task(
                    self._monitor_slot(slot),
                    name=f"tunnel-monitor-{session_id[:8]}",
                )
            else:
                slot.state = "DEGRADED"
            return slot.to_binding()

    async def _cleanup_slot_process(self, slot: _TunnelSlot) -> None:
        proc = slot.proc
        slot.proc = None
        stderr_task = slot.stderr_task
        slot.stderr_task = None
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

    async def _close_slot_locked(self, slot: _TunnelSlot) -> TunnelBinding:
        """Teardown slot internals while caller ALREADY holds `slot.lock` (cancellation-safe, no self-deadlock)."""
        prev_binding = slot.to_binding()
        slot.state = "CLOSED"
        monitor = slot.monitor_task
        slot.monitor_task = None
        if monitor is not None and not monitor.done():
            monitor.cancel()
            while not monitor.done():
                try:
                    await asyncio.shield(monitor)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
        await self._cleanup_slot_process(slot)
        self._generation_counter += 1
        for k in list(slot.tool_ready):
            if k != "marimo":
                slot.tool_ready[k] = False
        return prev_binding

    async def open_tunnel(
        self,
        *,
        session_id: str,
        owner: str,
        session_name: str,
        provider_id: str,
        remote_tool_ports: Mapping[str, int] | None = None,
    ) -> TunnelBinding:
        """Open a per-session tunnel bound to disjoint loopback ports in 20000-29999."""
        if session_id in self._slots:
            await self.close_tunnel(session_id, reason="reopened")

        remote_map = dict(remote_tool_ports or REMOTE_TOOL_PORTS)
        tool_keys = tuple(remote_map.keys())
        async with self._registry_lock:
            local_ports = self._allocate_loopback_ports(tool_keys)
            local_ports["marimo"] = self.settings.marimo_port
            self._generation_counter += 1
            gen = self._generation_counter
            slot = _TunnelSlot(
                session_id=session_id,
                owner=owner or "local",
                session_name=session_name,
                provider_id=provider_id,
                generation=gen,
                tool_ports=local_ports,
                remote_ports=remote_map,
                state="STARTING",
                tool_ready={
                    "marimo": bool(self._local_marimo_ready),
                    **{k: False for k in tool_keys},
                },
            )
            self._slots[session_id] = slot
            self._primary_session_id = session_id

        cancelled_exc: asyncio.CancelledError | None = None
        prev_binding_on_cancel: TunnelBinding | None = None

        async with slot.lock:
            if self.provider.is_mock:
                slot.forward_ready = True
                slot.state = "READY"
                slot.tool_ready["marimo"] = True
                await self.events.publish(
                    level="info",
                    event_type="tunnel.started",
                    entity_id=session_id,
                    owner=slot.owner,
                    message=f"Simulated SSH multi-port tunnel connected for session '{session_name}'",
                    payload={"ports": dict(slot.tool_ports), "mock": True},
                )
                return slot.to_binding()

            try:
                ok = await self._spawn_slot_process(slot)
                if not ok:
                    slot.state = "DEGRADED"
                    await self.events.publish(
                        level="error",
                        event_type="tunnel.error",
                        entity_id=session_id,
                        owner=slot.owner,
                        message=f"SSH tunnel failed to bind loopback ports for session '{session_name}'",
                    )
                    return slot.to_binding()
                slot.state = "READY" if slot.forward_ready else "STARTING"
                slot.monitor_task = asyncio.create_task(
                    self._monitor_slot(slot),
                    name=f"tunnel-monitor-{session_id[:8]}",
                )
                await self.events.publish(
                    level="success",
                    event_type="tunnel.started",
                    entity_id=session_id,
                    owner=slot.owner,
                    message=f"SSH multi-port tunnel established for session '{session_name}'",
                    payload={"ports": dict(slot.tool_ports)},
                )
                return slot.to_binding()
            except asyncio.CancelledError as exc:
                cancelled_exc = exc
                prev_binding_on_cancel = await self._close_slot_locked(slot)
            except Exception as exc:
                logger.warning("Failed to open tunnel for %s: %s", session_id, exc)
                slot.state = "DEGRADED"
                await self._cleanup_slot_process(slot)
                return slot.to_binding()

        if cancelled_exc is not None:
            # Release registry slot & ports cleanly OUTSIDE slot.lock (zero self-deadlock!).
            async def _finalize_cancel() -> None:
                async with self._registry_lock:
                    if self._slots.get(session_id) is slot:
                        self._slots.pop(session_id, None)
                    if self._primary_session_id == session_id:
                        self._primary_session_id = next(iter(self._slots.keys()), None)
                    self._release_loopback_ports(
                        {k: v for k, v in slot.tool_ports.items() if k != "marimo"}
                    )
                if prev_binding_on_cancel is not None:
                    await self._fire_teardown_hooks(prev_binding_on_cancel)

            fin_task = asyncio.ensure_future(_finalize_cancel())
            while not fin_task.done():
                try:
                    await asyncio.shield(fin_task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            raise cancelled_exc
        return slot.to_binding()

    async def close_tunnel(self, session_id: str, *, reason: str = "stopped") -> None:
        async with self._registry_lock:
            slot = self._slots.pop(session_id, None)
            if self._primary_session_id == session_id:
                self._primary_session_id = next(iter(self._slots.keys()), None)
        if slot is None:
            return

        async with slot.lock:
            prev_binding = await self._close_slot_locked(slot)

        async with self._registry_lock:
            self._release_loopback_ports(
                {k: v for k, v in slot.tool_ports.items() if k != "marimo"}
            )
        await self._fire_teardown_hooks(prev_binding)
        await self.events.publish(
            level="info",
            event_type="tunnel.stopped",
            entity_id=session_id,
            owner=slot.owner,
            message=f"SSH tunnel closed for session '{slot.session_name}' ({reason})",
        )

    async def close_for_owner(self, owner: str, *, reason: str = "revoked") -> list[str]:
        target_ids = [
            sid for sid, slot in list(self._slots.items()) if slot.owner == owner
        ]
        for sid in target_ids:
            await self.close_tunnel(sid, reason=reason)
        return target_ids

    async def close_all(self, *, reason: str = "shutdown") -> None:
        for sid in list(self._slots.keys()):
            await self.close_tunnel(sid, reason=reason)

    def _slot_is_alive(self, slot: _TunnelSlot) -> bool:
        if slot.state != "READY":
            return False
        if slot.proc is not None and slot.proc.returncode is not None:
            slot.state = "DEGRADED"
            return False
        return True

    def get_binding(self, session_id: str) -> TunnelBinding | None:
        slot = self._slots.get(session_id)
        if slot is None or not self._slot_is_alive(slot):
            return None
        return slot.to_binding()

    def resolve_binding(
        self,
        *,
        session_id: str | None = None,
        owner: str | None = None,
        is_admin: bool = False,
    ) -> TunnelBinding | None:
        if session_id is not None:
            binding = self.get_binding(session_id)
            if binding is None:
                return None
            if not is_admin and owner is not None and binding.owner != owner:
                return None
            return binding

        candidates = [
            slot.to_binding()
            for slot in self._slots.values()
            if self._slot_is_alive(slot)
            and (is_admin or owner is None or slot.owner == owner)
        ]
        if not candidates:
            return None
        if owner is not None:
            own = [b for b in candidates if b.owner == owner]
            if own:
                return own[0]
        if self._primary_session_id:
            for b in candidates:
                if b.session_id == self._primary_session_id:
                    return b
        return candidates[0]

    def verify_binding(self, binding: TunnelBinding) -> bool:
        current = self.get_binding(binding.session_id)
        if current is None:
            return False
        return current.matches(
            session_id=binding.session_id,
            owner=binding.owner,
            generation=binding.generation,
        )

    def list_bindings(self, *, owner: str | None = None) -> tuple[TunnelBinding, ...]:
        out: list[TunnelBinding] = []
        for slot in self._slots.values():
            if not self._slot_is_alive(slot):
                continue
            if owner is not None and slot.owner != owner:
                continue
            out.append(slot.to_binding())
        return tuple(out)

    def _default_ports_map(self) -> dict[str, bool]:
        return {
            "marimo": bool(self._local_marimo_ready),
            "llama": False,
            "comfy": False,
            "webui": False,
            "files": False,
            "tb": False,
        }

    def get_status(self, *, session_id: str | None = None) -> dict[str, Any]:
        slot: _TunnelSlot | None = None
        if session_id is not None:
            slot = self._slots.get(session_id)
        elif self._primary_session_id is not None:
            slot = self._slots.get(self._primary_session_id)
        elif self._slots:
            slot = next(iter(self._slots.values()))

        if slot is None:
            return {
                "alive": False,
                "process_alive": False,
                "forward_ready": False,
                "session": None,
                "session_id": None,
                "owner": None,
                "generation": self._generation_counter,
                "state": "CLOSED",
                "simulated": bool(self.provider.is_mock),
                "ports": self._default_ports_map(),
                "tool_ports": {},
                "active_tunnels": 0,
            }

        alive = self._slot_is_alive(slot)
        ports_map = dict(slot.tool_ready)
        ports_map["marimo"] = bool(self._local_marimo_ready)
        return {
            "alive": alive,
            "process_alive": bool(slot.process_alive),
            "forward_ready": bool(slot.forward_ready),
            "session": slot.session_name if alive else None,
            "session_id": slot.session_id if alive else None,
            "owner": slot.owner if alive else None,
            "generation": slot.generation,
            "state": slot.state,
            "simulated": bool(self.provider.is_mock),
            "ports": ports_map,
            "tool_ports": dict(slot.tool_ports),
            "active_tunnels": sum(1 for s in self._slots.values() if self._slot_is_alive(s)),
        }

    def mark_tool_ready(
        self,
        tool_key: str,
        ready: bool = True,
        *,
        session_id: str | None = None,
    ) -> None:
        if tool_key == "marimo":
            self._local_marimo_ready = bool(ready)
        slot = (
            self._slots.get(session_id)
            if session_id is not None
            else (
                self._slots.get(self._primary_session_id)
                if self._primary_session_id
                else None
            )
        )
        if slot is not None and tool_key in slot.tool_ready:
            slot.tool_ready[tool_key] = bool(ready)

    async def probe_tool_port(
        self,
        tool_key: str,
        *,
        session_id: str | None = None,
        timeout_s: float | None = None,
    ) -> bool:
        # Local 0-CU Marimo lab is strictly decoupled from active GPU SSH slots (C-05).
        if tool_key == "marimo":
            if self.provider.is_mock:
                self._local_marimo_ready = True
                self.last_marimo_error_code = None
                return True
            eff_timeout = (
                MARIMO_HEALTHZ_TIMEOUT_S if timeout_s is None else float(timeout_s)
            )
            ok, err_code = await self._probe_marimo_healthz(
                int(self.settings.marimo_port), timeout_s=eff_timeout
            )
            self._local_marimo_ready = ok
            self.last_marimo_error_code = err_code
            for s in self._slots.values():
                if "marimo" in s.tool_ready:
                    s.tool_ready["marimo"] = ok
            return ok

        eff_timeout = 0.35 if timeout_s is None else float(timeout_s)
        slot = (
            self._slots.get(session_id)
            if session_id is not None
            else (
                self._slots.get(self._primary_session_id)
                if self._primary_session_id
                else None
            )
        )
        if slot is None:
            return False
        if self.provider.is_mock:
            return bool(slot.tool_ready.get(tool_key, False))
        port = slot.tool_ports.get(tool_key)
        if port is None:
            return False
        ok = await self._http_or_tcp_probe(tool_key, port, timeout_s=eff_timeout)
        slot.tool_ready[tool_key] = ok
        return ok

    async def probe_local_ports(
        self,
        timeout_s: float = 0.25,
        *,
        session_id: str | None = None,
    ) -> dict[str, bool]:
        # Always probe local Marimo independently of active GPU tunnel slots (C-05).
        if self.provider.is_mock:
            self._local_marimo_ready = True
            self.last_marimo_error_code = None
        else:
            marimo_ok, marimo_err = await self._probe_marimo_healthz(
                int(self.settings.marimo_port),
                timeout_s=max(float(timeout_s), MARIMO_HEALTHZ_TIMEOUT_S),
            )
            self._local_marimo_ready = marimo_ok
            self.last_marimo_error_code = marimo_err

        slot = (
            self._slots.get(session_id)
            if session_id is not None
            else (
                self._slots.get(self._primary_session_id)
                if self._primary_session_id
                else None
            )
        )
        if slot is None:
            return self._default_ports_map()
        if self.provider.is_mock:
            res = dict(slot.tool_ready)
            res["marimo"] = bool(self._local_marimo_ready)
            return res
        results: dict[str, bool] = {"marimo": bool(self._local_marimo_ready)}
        slot.tool_ready["marimo"] = bool(self._local_marimo_ready)
        for key, local_port in slot.tool_ports.items():
            if key == "marimo":
                continue
            ok = await self._http_or_tcp_probe(key, local_port, timeout_s=timeout_s)
            results[key] = ok
            slot.tool_ready[key] = ok
        return results


class TunnelService(MultiSlotTunnelRegistry):
    """Backward-compatible TunnelService adapter exposing full v2 TunnelRegistry multi-slot API."""

    @property
    def active_session_id(self) -> str | None:
        st = self.get_status()
        return st["session_id"] if st["alive"] else None

    @property
    def active_session_name(self) -> str | None:
        st = self.get_status()
        return st["session"] if st["alive"] else None

    @property
    def active_owner(self) -> str | None:
        st = self.get_status()
        return st["owner"] if st["alive"] else None

    @property
    def generation(self) -> int:
        return int(self.get_status()["generation"])

    def get_tunnel_binding(self, session_id: str | None = None) -> TunnelBinding | None:
        if session_id is not None:
            return self.get_binding(session_id)
        return self.resolve_binding(is_admin=True)

    def get_binding_snapshot(self, session_id: str | None = None) -> dict[str, Any]:
        st = self.get_status(session_id=session_id)
        return {
            "alive": bool(st["alive"]),
            "session_id": st["session_id"],
            "owner": st["owner"],
            "generation": int(st["generation"]),
            "ports": dict(st["ports"]),
            "tool_ports": dict(st.get("tool_ports") or {}),
        }

    async def start(
        self,
        *,
        session_name: str,
        provider_id: str,
        session_id: str | None = None,
        owner: str | None = None,
    ) -> dict[str, Any]:
        sid = session_id or f"sess_{session_name}"
        await self.open_tunnel(
            session_id=sid,
            owner=owner or "local",
            session_name=session_name,
            provider_id=provider_id,
        )
        return self.get_status(session_id=sid)

    async def stop(
        self,
        *,
        session_name: str | None = None,
        session_id: str | None = None,
        owner: str | None = None,
    ) -> dict[str, Any]:
        if session_id is not None:
            await self.close_tunnel(session_id, reason="stopped")
            return self.get_status()
        if session_name is not None:
            matched = [
                sid
                for sid, slot in list(self._slots.items())
                if slot.session_name == session_name
                and (owner is None or slot.owner == owner)
            ]
            for sid in matched:
                await self.close_tunnel(sid, reason="stopped")
            return self.get_status()
        if owner is not None:
            await self.close_for_owner(owner, reason="stopped")
            return self.get_status()
        await self.close_all(reason="stopped")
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
