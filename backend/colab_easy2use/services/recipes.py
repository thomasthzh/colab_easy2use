"""Curated High-Star AI Tool Launchpad recipes with honest readiness probing & session-scoped deploy tasks."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass
from typing import Any

from ..db.repositories import Repositories
from ..providers.base import ColabProvider, ConfigError, NotFoundError
from .events import EventBus
from .juicer import check_vram_fit
from .tunnels import TunnelService

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecipeDefinition:
    id: str
    name: str
    stars: str
    category: str
    min_vram_gb: int
    recommended_vram_gb: int
    description_zh: str
    description_en: str
    proxy_path: str
    port_key: str
    requires_gpu: bool
    install_eta_s: int


RECIPE_CATALOG: tuple[RecipeDefinition, ...] = (
    RecipeDefinition(
        id="marimo",
        name="Marimo AI Lab",
        stars="12.8k",
        category="notebook",
        min_vram_gb=0,
        recommended_vram_gb=0,
        description_zh="本地 0-CU 交互式 AI 原理实验室：滑块直观体验 LoRA、量化与扩散采样。",
        description_en="Local 0-CU reactive notebooks to explore LoRA, quantization, and diffusion interactively.",
        proxy_path="/marimo/",
        port_key="marimo",
        requires_gpu=False,
        install_eta_s=0,
    ),
    RecipeDefinition(
        id="llama",
        name="LLaMA-Factory",
        stars="46.5k",
        category="finetune",
        min_vram_gb=16,
        recommended_vram_gb=24,
        description_zh="零代码大模型微调面板：可视化配置 QLoRA / LoRA、数据集与训练损失曲线。",
        description_en="Zero-code LLM fine-tuning WebUI for QLoRA/LoRA training, dataset inspection, and eval.",
        proxy_path="/llama/",
        port_key="llama",
        requires_gpu=True,
        install_eta_s=95,
    ),
    RecipeDefinition(
        id="comfy",
        name="ComfyUI",
        stars="72.0k",
        category="media",
        min_vram_gb=12,
        recommended_vram_gb=24,
        description_zh="节点式文生图/图生视频工作流引擎，原生支持 Flux、SDXL 与视频生成管线。",
        description_en="Node-based diffusion studio for Flux, SDXL, ControlNet, and AI video pipelines.",
        proxy_path="/comfy/",
        port_key="comfy",
        requires_gpu=True,
        install_eta_s=110,
    ),
    RecipeDefinition(
        id="webui",
        name="Open WebUI",
        stars="88.0k",
        category="inference",
        min_vram_gb=16,
        recommended_vram_gb=24,
        description_zh="现代化私有大模型对话与知识库 RAG 界面，支持本地与云端权重一键加载。",
        description_en="Modern self-hosted LLM chat & RAG workspace connected directly to your Colab runtime.",
        proxy_path="/webui/",
        port_key="webui",
        requires_gpu=True,
        install_eta_s=85,
    ),
    RecipeDefinition(
        id="files",
        name="FileBrowser",
        stars="28.4k",
        category="ops",
        min_vram_gb=1,
        recommended_vram_gb=1,
        description_zh="可视化管理云端 Colab 文件、权重 Checkpoint 与 LoRA 产物，支持上传下载。",
        description_en="Visual web file manager for Colab datasets, checkpoints, and LoRA adapters.",
        proxy_path="/files/",
        port_key="files",
        requires_gpu=True,
        install_eta_s=20,
    ),
    RecipeDefinition(
        id="tb",
        name="TensorBoard",
        stars="7.2k",
        category="ops",
        min_vram_gb=1,
        recommended_vram_gb=1,
        description_zh="实时追踪训练 Loss、学习率调度与梯度分布的可视化实验看板。",
        description_en="Real-time training loss, learning rate schedule, and scalar experiment tracker.",
        proxy_path="/tb/",
        port_key="tb",
        requires_gpu=True,
        install_eta_s=25,
    ),
)

RECIPE_BY_ID: dict[str, RecipeDefinition] = {r.id: r for r in RECIPE_CATALOG}


class RecipeService:
    """Manages curated recipe catalog, pre-flight VRAM fit, and session-scoped remote deployments."""

    def __init__(
        self,
        repos: Repositories,
        provider: ColabProvider,
        tunnels: TunnelService,
        events: EventBus,
    ) -> None:
        self.repos = repos
        self.provider = provider
        self.tunnels = tunnels
        self.events = events
        self._sessions: Any = None

        # (session_id, recipe_id) -> live deploy state
        self._runtime_status: dict[tuple[str, str], dict[str, Any]] = {}
        self._deploy_tasks: dict[tuple[str, str], asyncio.Task[None]] = {}

    def bind_sessions(self, sessions: Any) -> None:
        self._sessions = sessions

    def reset_gpu_recipes(self, *, session_id: str | None = None) -> None:
        """Cancel in-flight deploy tasks & reset GPU-dependent recipe statuses when a session stops."""
        for key, task in list(self._deploy_tasks.items()):
            sid, _rid = key
            if session_id is None or sid == session_id:
                task.cancel()
                self._deploy_tasks.pop(key, None)

        for key in list(self._runtime_status.keys()):
            sid, rid = key
            if session_id is None or sid == session_id:
                self._runtime_status.pop(key, None)
                recipe = RECIPE_BY_ID.get(rid)
                if recipe and recipe.requires_gpu:
                    self.tunnels.mark_tool_ready(recipe.port_key, False)

        if session_id is None:
            for r in RECIPE_CATALOG:
                if r.requires_gpu:
                    self.tunnels.mark_tool_ready(r.port_key, False)

    def _find_recipe_state(
        self, recipe_id: str, session_id: str | None
    ) -> dict[str, Any] | None:
        if session_id is not None:
            return self._runtime_status.get((session_id, recipe_id))
        return None

    def list_recipes(
        self,
        *,
        gpu: str | None = None,
        active_session: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        is_running = bool(
            active_session
            and active_session.get("status") == "RUNNING"
            and not active_session.get("external_unmanaged")
        )
        active_sid = active_session["id"] if is_running and active_session else None
        effective_gpu = gpu or (active_session.get("accelerator") if is_running and active_session else None)
        active_set = set(active_session.get("active_recipes", [])) if is_running and active_session else set()
        tunnel_status = self.tunnels.get_status()
        tunnel_alive = bool(tunnel_status.get("alive", False))
        tunnel_sid = tunnel_status.get("session_id")
        tunnel_matches_active = tunnel_alive and (tunnel_sid is None or tunnel_sid == active_sid)
        tunnel_ports = tunnel_status.get("ports", {})

        items: list[dict[str, Any]] = []
        for recipe in RECIPE_CATALOG:
            fit, reason_zh, reason_en = check_vram_fit(
                recipe.min_vram_gb, recipe.recommended_vram_gb, effective_gpu
            )
            rt_state = self._find_recipe_state(recipe.id, active_sid)
            error_msg: str | None = None

            if not recipe.requires_gpu:
                ready = bool(tunnel_ports.get(recipe.port_key, False))
                status = "running" if ready else "idle"
                stage = "simulated" if (ready and self.provider.is_mock) else ("ready" if ready else "idle")
                progress_pct = 100 if ready else 0
                stage_message = (
                    "Simulated local Marimo lab (mock mode — no live local server)"
                    if (ready and self.provider.is_mock)
                    else ""
                )
            elif rt_state is not None:
                raw_status = rt_state["status"]
                port_ready = bool(tunnel_ports.get(recipe.port_key, False))
                # Honest readiness (Product P1-04): NEVER report a GPU tool 'running' when the tunnel
                # is dead, bound to a different session, or real-mode port probe flipped False!
                if raw_status == "running" and (
                    not tunnel_matches_active or (not self.provider.is_mock and not port_ready)
                ):
                    status = "error"
                    stage = "tunnel_down" if not tunnel_matches_active else "unhealthy"
                    progress_pct = 0
                    stage_message = (
                        "SSH tunnel disconnected; restart tunnel to reconnect."
                        if not tunnel_matches_active
                        else "Tool stopped responding to health probe."
                    )
                    error_msg = stage_message
                else:
                    status = raw_status
                    stage = rt_state.get("stage", status)
                    progress_pct = int(rt_state.get("progress_pct", 0))
                    stage_message = str(rt_state.get("message", ""))
                    error_msg = rt_state.get("error")
            elif recipe.id in active_set and is_running:
                port_ready = bool(tunnel_ports.get(recipe.port_key, False))
                if tunnel_matches_active and (self.provider.is_mock or port_ready):
                    status = "running"
                    stage = "ready"
                    progress_pct = 100
                    stage_message = ""
                else:
                    status = "idle"
                    stage = "tunnel_down" if not tunnel_matches_active else "unverified"
                    progress_pct = 0
                    stage_message = (
                        "SSH tunnel inactive; redeploy or restart tunnel."
                        if not tunnel_matches_active
                        else "Tool health check pending."
                    )
            else:
                status = "idle"
                stage = "idle"
                progress_pct = 0
                stage_message = ""

            items.append(
                {
                    "id": recipe.id,
                    "name": recipe.name,
                    "stars": recipe.stars,
                    "category": recipe.category,
                    "min_vram_gb": recipe.min_vram_gb,
                    "recommended_vram_gb": recipe.recommended_vram_gb,
                    "description_zh": recipe.description_zh,
                    "description_en": recipe.description_en,
                    "proxy_path": recipe.proxy_path,
                    "port_key": recipe.port_key,
                    "requires_gpu": recipe.requires_gpu,
                    "status": status,
                    "simulated": bool(self.provider.is_mock and not recipe.requires_gpu),
                    "stage": stage,
                    "progress_pct": progress_pct,
                    "stage_message": stage_message,
                    "error": error_msg,
                    "vram_fit": fit,
                    "vram_reason_zh": reason_zh,
                    "vram_reason_en": reason_en,
                    "install_eta_s": recipe.install_eta_s,
                }
            )
        return items

    async def launch_recipe(
        self,
        recipe_id: str,
        *,
        session_id: str | None = None,
        session_name: str = "main",
        confirmed: bool = False,
        owner: str | None = None,
    ) -> dict[str, Any]:
        from ..providers.base import ProviderError

        recipe = RECIPE_BY_ID.get(recipe_id)
        if recipe is None:
            raise NotFoundError(f"Unknown recipe: {recipe_id}")

        if not recipe.requires_gpu:
            # Probe real HTTP readiness in non-mock mode so we never falsely report Marimo ready!
            ready = await self.tunnels.probe_tool_port(recipe.port_key)
            if not ready and not self.provider.is_mock:
                return {
                    "ok": False,
                    "recipe_id": recipe.id,
                    "status": "idle",
                    "proxy_path": recipe.proxy_path,
                    "error": f"Local {recipe.name} server is not responding on port {self.tunnels.settings.marimo_port}. Start `marimo edit --port {self.tunnels.settings.marimo_port}` first.",
                }
            self.tunnels.mark_tool_ready(recipe.port_key, True)
            await self.events.publish(
                level="info",
                event_type="recipe.ready",
                entity_id=recipe.id,
                owner=owner or "local",
                message=f"Local 0-CU tool '{recipe.name}' is ready at {recipe.proxy_path}",
            )
            return {
                "ok": True,
                "recipe_id": recipe.id,
                "status": "running",
                "simulated": bool(self.provider.is_mock),
                "proxy_path": recipe.proxy_path,
            }

        if not confirmed:
            raise ConfigError(
                f"Launching GPU recipe '{recipe.name}' requires confirmed=true."
            )

        target_sid: str | None = None
        if session_id:
            cand = await self.repos.sessions.get(session_id)
            if cand is None:
                raise NotFoundError(f"Session '{session_id}' not found.")
            target_sid = str(cand["id"])
        else:
            cand = await self.repos.sessions.get_active_by_name(
                session_name, provider_scope=self.repos.provider_scope, include_external=False
            )
            if cand is not None:
                target_sid = str(cand["id"])
            elif session_name != "main":
                raise NotFoundError(f"Active managed GPU session '{session_name}' not found.")
            else:
                running = await self.repos.sessions.list_running(
                    provider_scope=self.repos.provider_scope,
                    owner=owner,
                    include_external=False,
                )
                if running:
                    target_sid = str(running[0]["id"])

        if target_sid is None:
            raise ConfigError(
                "No active RUNNING managed GPU runtime found. Start a Colab GPU first before deploying tools."
            )

        # Acquire per-session lifecycle lock so ownership, RUNNING status, and deploy task
        # registration serialize atomically against stop_session() (Backend P1-12!).
        lock_cm = (
            self._sessions.get_lock(target_sid)
            if self._sessions is not None
            else contextlib.nullcontext()
        )
        async with lock_cm:
            session = await self.repos.sessions.get(target_sid)
            if session is None:
                raise NotFoundError(f"Session '{target_sid}' not found.")
            if owner is not None and session.get("owner") != owner:
                raise ProviderError(
                    "You do not have permission to deploy tools onto this GPU session.",
                    code="forbidden",
                    status_code=403,
                )
            if (
                session.get("status") != "RUNNING"
                or session.get("external_unmanaged")
                or not session.get("provider_id")
            ):
                if session_id:
                    raise ProviderError(
                        f"Bound session '{session_id}' is no longer an active RUNNING managed session.",
                        code="session_changed",
                        status_code=409,
                    )
                raise ConfigError(
                    "No active RUNNING managed GPU runtime found. Start a Colab GPU first before deploying tools."
                )

            key = (session["id"], recipe.id)
            existing = self._runtime_status.get(key)
            tunnel_status = self.tunnels.get_status()
            tunnel_alive = bool(tunnel_status.get("alive", False))
            tunnel_matches = tunnel_alive and (
                tunnel_status.get("session_id") in (None, session["id"])
            )
            if existing and existing.get("status") == "deploying":
                return {
                    "ok": True,
                    "recipe_id": recipe.id,
                    "status": "deploying",
                    "session_id": session["id"],
                }
            if existing and existing.get("status") == "running":
                # Round 7 P1-04: Always re-probe live health before short-circuiting cached relaunch!
                still_healthy = tunnel_matches and (
                    self.provider.is_mock
                    or await self.tunnels.probe_tool_port(recipe.port_key, timeout_s=0.5)
                )
                if still_healthy:
                    return {
                        "ok": True,
                        "recipe_id": recipe.id,
                        "status": "running",
                        "session_id": session["id"],
                    }
                # Stale cached status failed live health probe -> clear and redeploy!
                self._runtime_status.pop(key, None)
                self.tunnels.mark_tool_ready(recipe.port_key, False)

            self._runtime_status[key] = {
                "status": "deploying",
                "stage": "preflight",
                "progress_pct": 10,
                "message": f"Starting deployment of {recipe.name}...",
                "error": None,
                "session_id": session["id"],
            }

            task = asyncio.create_task(
                self._run_deploy(recipe, session),
                name=f"deploy-recipe-{session['id']}-{recipe.id}",
            )
            self._deploy_tasks[key] = task

        await self.events.publish(
            level="info",
            event_type="recipe.deploying",
            entity_id=recipe.id,
            owner=str(session.get("owner") or "local"),
            message=f"Deploying {recipe.name} to runtime '{session['name']}' ({session['accelerator']})",
            payload={"recipe_id": recipe.id, "session_id": session["id"]},
        )

        return {
            "ok": True,
            "recipe_id": recipe.id,
            "status": "deploying",
            "session_id": session["id"],
        }

    async def _run_deploy(self, recipe: RecipeDefinition, session: dict[str, Any]) -> None:
        session_id = session["id"]
        session_owner = str(session.get("owner") or "local")
        provider_id = str(session["provider_id"])
        key = (session_id, recipe.id)

        async def _on_stage(stage: str, message: str, pct: int) -> None:
            fresh = await self.repos.sessions.get(session_id)
            if fresh is None or fresh["status"] != "RUNNING":
                raise asyncio.CancelledError("Session stopped during recipe deployment")
            self._runtime_status[key] = {
                "status": "deploying",
                "stage": stage,
                "progress_pct": min(95, pct) if stage != "ready" else 98,
                "message": message,
                "error": None,
                "session_id": session_id,
            }
            await self.events.publish(
                level="info",
                event_type="recipe.stage",
                entity_id=recipe.id,
                owner=session_owner,
                message=f"[{recipe.name}] {message}",
                payload={"recipe_id": recipe.id, "stage": stage, "progress_pct": pct},
            )

        try:
            await self.provider.deploy_recipe(
                provider_id,
                recipe.id,
                name=session["name"],
                on_stage=_on_stage,
            )

            # Revalidate ownership & RUNNING state under lifecycle lock before marking ready (Backend P1-12!)
            lock_cm = (
                self._sessions.get_lock(session_id)
                if self._sessions is not None
                else contextlib.nullcontext()
            )
            async with lock_cm:
                latest_session = await self.repos.sessions.get(session_id)
                if (
                    latest_session is None
                    or latest_session["status"] != "RUNNING"
                    or latest_session.get("external_unmanaged")
                    or str(latest_session.get("owner") or "local") != session_owner
                ):
                    self._runtime_status.pop(key, None)
                    self.tunnels.mark_tool_ready(recipe.port_key, False)
                    return

                # In real CLI mode verify tunnel + application HTTP readiness (rejecting 404/5xx or dead tunnel)
                if not self.provider.is_mock:
                    tunnel_ok = bool(self.tunnels.get_status().get("alive", False))
                    app_ok = tunnel_ok and await self.tunnels.probe_tool_port(
                        recipe.port_key, timeout_s=1.0
                    )
                    if not app_ok:
                        raise RuntimeError(
                            f"{recipe.name} process did not pass HTTP readiness probe through tunnel."
                        )

                self._runtime_status[key] = {
                    "status": "running",
                    "stage": "ready",
                    "progress_pct": 100,
                    "message": f"{recipe.name} is ready at {recipe.proxy_path}",
                    "error": None,
                    "session_id": session_id,
                }
                self.tunnels.mark_tool_ready(recipe.port_key, True)

                recipes_list = list(latest_session.get("active_recipes") or [])
                if recipe.id not in recipes_list:
                    recipes_list.append(recipe.id)
                await self.repos.sessions.update(
                    session_id,
                    {"active_recipes": recipes_list},
                    expected_status="RUNNING",
                )

            await self.events.publish(
                level="success",
                event_type="recipe.ready",
                entity_id=recipe.id,
                owner=session_owner,
                message=f"{recipe.name} deployed and ready at {recipe.proxy_path}",
                payload={"recipe_id": recipe.id, "proxy_path": recipe.proxy_path},
            )
        except asyncio.CancelledError:
            self._runtime_status.pop(key, None)
            self.tunnels.mark_tool_ready(recipe.port_key, False)
            raise
        except Exception as exc:
            logger.warning("Recipe %s deploy failed: %s", recipe.id, exc)
            safe_msg = f"Failed to deploy {recipe.name}; inspect runtime logs for details."
            self._runtime_status[key] = {
                "status": "error",
                "stage": "error",
                "progress_pct": 0,
                "message": safe_msg,
                "error": safe_msg,
                "session_id": session_id,
            }
            await self.events.publish(
                level="error",
                event_type="recipe.error",
                entity_id=recipe.id,
                owner=session_owner,
                message=safe_msg,
                payload={"recipe_id": recipe.id},
            )
        finally:
            self._deploy_tasks.pop(key, None)

    async def shutdown(self) -> None:
        for task in list(self._deploy_tasks.values()):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._deploy_tasks.clear()
