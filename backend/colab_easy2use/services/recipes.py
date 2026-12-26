"""Curated High-Star AI Tool Launchpad recipes with honest readiness probing & session-scoped deploy tasks."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

from ..auth.base import QuotaProfile, cu_to_micro_cu, micro_cu_to_cu
from ..config import GPU_BY_ID
from ..db.repositories import Repositories
from ..providers.base import ColabProvider, ConfigError, NotFoundError
from ..providers.cli import build_lora_training_overrides
from .allocation_policy import compute_launch_quote
from .events import EventBus
from .juicer import (
    DEFAULT_MODEL_PRESETS,
    check_vram_fit,
    compute_diffusion_vram_gib,
    compute_lora_math,
    estimate_vram,
)
from .tunnels import TunnelService

if TYPE_CHECKING:
    from ..api.schemas import ExperimentSpec, RecipeCompileResponse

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
                    self.tunnels.mark_tool_ready(recipe.port_key, False, session_id=sid)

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
        tunnel_status = self.tunnels.get_status(session_id=active_sid)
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
                    "error_code": (
                        getattr(self.tunnels, "last_marimo_error_code", None)
                        if (not recipe.requires_gpu and status != "running" and not self.provider.is_mock)
                        else None
                    ),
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
            # Probe real HTTP /marimo/healthz readiness in non-mock mode (decoupled from GPU slots).
            ready = await self.tunnels.probe_tool_port(recipe.port_key)
            if not ready and not self.provider.is_mock:
                raw_code = getattr(self.tunnels, "last_marimo_error_code", None)
                error_code = (
                    raw_code
                    if raw_code
                    in {
                        "MARIMO_OFFLINE",
                        "MARIMO_TIMEOUT",
                        "MARIMO_VERSION_MISMATCH",
                        "MARIMO_NOTEBOOK_MISSING",
                    }
                    else "MARIMO_OFFLINE"
                )
                error_messages = {
                    "MARIMO_OFFLINE": "Local 0-CU Marimo lab service is currently offline.",
                    "MARIMO_TIMEOUT": "Local 0-CU Marimo lab health check timed out.",
                    "MARIMO_VERSION_MISMATCH": "Local 0-CU Marimo lab version does not match the workbench.",
                    "MARIMO_NOTEBOOK_MISSING": "One or more 0-CU Marimo lab notebooks are unavailable.",
                }
                return {
                    "ok": False,
                    "recipe_id": recipe.id,
                    "status": "idle",
                    "simulated": False,
                    "proxy_path": recipe.proxy_path,
                    "error_code": error_code,
                    "error": error_messages[error_code],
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

        # Acquire per-session ref-counted lifecycle lock so ownership, RUNNING status, and deploy task
        # registration serialize atomically against stop_session() (Backend P1-12 & BE-P1-08!).
        lock_cm = (
            self._sessions._session_lock_registry.lock(target_sid)
            if self._sessions is not None and hasattr(self._sessions, "_session_lock_registry")
            else (
                self._sessions.get_lock(target_sid)
                if self._sessions is not None
                else contextlib.nullcontext()
            )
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
            tunnel_status = self.tunnels.get_status(session_id=session["id"])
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
                    or await self.tunnels.probe_tool_port(
                        recipe.port_key, session_id=session["id"], timeout_s=0.5
                    )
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
                self.tunnels.mark_tool_ready(recipe.port_key, False, session_id=session["id"])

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

            # Revalidate ownership & RUNNING state under lifecycle lock before marking ready (Backend P1-12 & BE-P1-08!)
            lock_cm = (
                self._sessions._session_lock_registry.lock(session_id)
                if self._sessions is not None and hasattr(self._sessions, "_session_lock_registry")
                else (
                    self._sessions.get_lock(session_id)
                    if self._sessions is not None
                    else contextlib.nullcontext()
                )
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
                    self.tunnels.mark_tool_ready(recipe.port_key, False, session_id=session_id)
                    return

                # In real CLI mode verify tunnel + application HTTP readiness (rejecting 404/5xx or dead tunnel)
                if not self.provider.is_mock:
                    tunnel_ok = bool(self.tunnels.get_status(session_id=session_id).get("alive", False))
                    app_ok = tunnel_ok and await self.tunnels.probe_tool_port(
                        recipe.port_key, session_id=session_id, timeout_s=1.0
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
                self.tunnels.mark_tool_ready(recipe.port_key, True, session_id=session_id)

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
            self.tunnels.mark_tool_ready(recipe.port_key, False, session_id=session_id)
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


def _render_simple_yaml(mapping: dict[str, Any]) -> str:
    """Render deterministic flat YAML without external PyYAML dependency."""
    lines: list[str] = []
    for key, val in mapping.items():
        if isinstance(val, bool):
            lines.append(f"{key}: {'true' if val else 'false'}")
        elif val is None:
            lines.append(f"{key}: null")
        elif isinstance(val, (int, float)):
            lines.append(f"{key}: {val}")
        else:
            text = str(val).replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'{key}: "{text}"')
    return "\n".join(lines) + "\n"


def compile_experiment_spec(
    spec: ExperimentSpec,
    *,
    target: str = "all",
    accelerator: str | None = None,
    duration_minutes: int | None = None,
    cu_cap: float | None = None,
    allow_higher_cost_fallback: bool = False,
    max_rate_per_hour: float | None = None,
    quota_profile: QuotaProfile | None = None,
    available_to_commit_cu: float | None = None,
    mock_mode: bool = False,
    is_admin: bool = True,
) -> RecipeCompileResponse:
    """Authoritative 0-CU experiment compiler (Blueprint Section 5.5).

    HARD INVARIANT: Strictly 0 CU — NEVER touches provider.allocate()!
    Computes calibrated GiB VRAM gate, exact heterogeneous LoRA math, personal-quota
    admissibility & LaunchQuote (Mode A/B + 90s non-guarantee risk buffer), LLaMA-Factory
    YAML, ComfyUI preset, whitelisted /marimo/?... query, and lossless JobPayload.
    """
    from ..api.schemas import (
        GpuCompatEntryV2,
        LaunchQuote,
        LoraSummaryDto,
        RecipeCompileResponse,
        VramEstimateResponseV2,
    )

    preset = DEFAULT_MODEL_PRESETS.get(spec.model_id, {})
    params_b = float(spec.params_b or preset.get("params_b") or 7.0)
    num_layers = spec.num_layers or preset.get("num_layers") or 28
    hidden_size = spec.hidden_size or preset.get("hidden_size") or 3584
    kv_dim = spec.kv_dim or preset.get("kv_dim") or 512
    num_kv_heads = spec.num_kv_heads or preset.get("num_kv_heads")
    head_dim = spec.head_dim or preset.get("head_dim")
    intermediate_size = spec.intermediate_size or preset.get("intermediate_size") or 18944
    total_model_params = preset.get("total_model_params")

    mode_map = {
        "lora_finetune": "lora",
        "qlora_finetune": "lora",
        "full_finetune": "full",
        "inference": "inference",
        "comfy_batch": "inference",
        "diffusion_image": "inference",
        "diffusion_video": "inference",
        "notebook": "inference",
        "dataset_prep": "inference",
    }
    vram_mode = mode_map.get(spec.task_type, "lora")
    allowed_accs: tuple[str, ...] | None = None
    if quota_profile is not None and quota_profile.allowed_accelerators:
        allowed_accs = quota_profile.normalized_accelerators()

    lora_dto: LoraSummaryDto | None = None
    exact_trainable_params: int | None = None
    if spec.task_type in {"lora_finetune", "qlora_finetune"} and (spec.lora_rank > 0 or spec.layer_specs):
        lora_raw = compute_lora_math(
            hidden_size=hidden_size,
            num_layers=num_layers,
            rank=max(1, spec.lora_rank),
            alpha=spec.lora_alpha,
            target_modules=max(1, len(spec.target_modules)),
            rs_lora=spec.rs_lora,
            kv_dim=kv_dim,
            intermediate_size=intermediate_size,
            module_names=spec.target_modules,
            total_model_params=total_model_params,
            layer_specs=[ls.model_dump() for ls in spec.layer_specs] if spec.layer_specs else None,
        )
        exact_trainable_params = int(lora_raw["trainable_params"])
        lora_dto = LoraSummaryDto(
            trainable_params=lora_raw["trainable_params"],
            target_layer_params=lora_raw["target_layer_params"],
            total_model_params=lora_raw["total_model_params"],
            pct_of_target_layers=lora_raw["pct_of_target_layers"],
            pct_of_total_model=lora_raw["pct_of_total_model"],
            adapter_bf16_bytes=lora_raw["adapter_bf16_bytes"],
            adapter_bf16_mib=lora_raw["adapter_bf16_mib"],
            scaling_factor=lora_raw["scaling_factor"],
            rs_lora=lora_raw["rs_lora"],
            evidence_level="exact",
        )

    eff_use_cache = (
        (True if spec.use_cache is None else bool(spec.use_cache))
        if vram_mode == "inference"
        else False
    )

    vram_raw = estimate_vram(
        params_b=params_b,
        quant=spec.quant,
        lora_rank=spec.lora_rank,
        seq_len=spec.seq_len,
        batch_size=spec.batch_size,
        mode=vram_mode,
        num_layers=num_layers,
        hidden_size=hidden_size,
        kv_dim=kv_dim,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        use_cache=eff_use_cache,
        total_model_params=total_model_params,
        trainable_params=exact_trainable_params,
        allowed_accelerators=allowed_accs,
    )

    # Diffusion family VRAM gate BEFORE quoting (Blueprint §5.3 & BE-P0-14: unified SDXL/FLUX/Video formula + T4 BF16 gate)
    warnings: list[str] = []
    diff_family = spec.diffusion_family or spec.diffusion_model_family
    is_diffusion = spec.task_type in {"comfy_batch", "diffusion_image", "diffusion_video"} or diff_family is not None
    raw_diff_fam = (diff_family or ("video" if spec.task_type == "diffusion_video" else "sdxl")).strip().lower()
    is_wan_diff = raw_diff_fam == "wan21"
    diff_fam = "video" if is_wan_diff else raw_diff_fam
    diff_requires_bf16 = bool(is_diffusion and diff_fam == "flux")
    is_distilled_flag = bool(
        spec.nfe_one_distilled or spec.diffusion_sampler == "distilled_nfe1"
    )
    diff_w = int(spec.diffusion_width or 1024)
    diff_h = int(spec.diffusion_height or (576 if diff_fam == "video" else 1024))
    diff_frames = int(spec.diffusion_frames or (97 if diff_fam == "video" else 1))
    diff_steps = 1 if is_distilled_flag else int(spec.diffusion_steps or 20)
    diff_cfg = 1.0 if is_distilled_flag else float(spec.diffusion_cfg if spec.diffusion_cfg is not None else 7.0)

    if is_diffusion:
        diff_vram_gib = compute_diffusion_vram_gib(
            diff_fam, width=diff_w, height=diff_h, frames=diff_frames, cfg=diff_cfg
        )
        vram_raw["weights_gib"] = round(diff_vram_gib * 0.65, 4)
        vram_raw["weights_gb"] = vram_raw["weights_gib"]
        vram_raw["activations_gib"] = round(diff_vram_gib * 0.35, 4)
        vram_raw["activations_gb"] = vram_raw["activations_gib"]
        vram_raw["kv_cache_gib"] = 0.0
        vram_raw["kv_cache_gb"] = 0.0
        vram_raw["kv_cache_bytes"] = 0
        vram_raw["gradients_gib"] = 0.0
        vram_raw["gradients_gb"] = 0.0
        vram_raw["optimizer_gib"] = 0.0
        vram_raw["optimizer_gb"] = 0.0
        vram_raw["total_gib"] = diff_vram_gib
        vram_raw["total_gb"] = diff_vram_gib
        first_fit: str | None = None
        first_tight: str | None = None
        for entry in sorted(vram_raw["gpu_compat"], key=lambda e: float(e["rate_per_hour"])):
            usable = float(entry["usable_vram_gib"])
            margin = float(entry["comfort_margin_gb"])
            hr = round(usable - diff_vram_gib, 4)
            entry["headroom_gb"] = hr
            if diff_requires_bf16 and not entry.get("supports_bf16", True):
                entry["status"] = "unsupported"
                entry["note"] = f"{entry['id']} (sm_75) lacks native BF16 hardware support for FLUX"
                entry["reason"] = "bf16_unsupported_sm75"
            elif hr >= margin:
                entry["status"] = "fits"
                entry.pop("note", None)
                entry.pop("reason", None)
                if first_fit is None and entry["allowed_by_quota"]:
                    first_fit = entry["id"]
            elif hr >= 0.0:
                entry["status"] = "tight"
                entry.pop("note", None)
                entry.pop("reason", None)
                if first_tight is None and entry["allowed_by_quota"]:
                    first_tight = entry["id"]
            else:
                entry["status"] = "insufficient"
                entry["note"] = f"{entry['id']} ({usable:.1f} GiB usable) cannot fit {diff_vram_gib:.1f} GiB {diff_fam.upper()}"
                entry["reason"] = "vram_gate_blocked"
        vram_raw["recommended_gpu"] = first_fit or first_tight

    vram_dto = VramEstimateResponseV2(
        weights_gb=vram_raw["weights_gb"],
        weights_gib=vram_raw["weights_gib"],
        kv_cache_gb=vram_raw["kv_cache_gb"],
        kv_cache_gib=vram_raw["kv_cache_gib"],
        kv_cache_bytes=vram_raw["kv_cache_bytes"],
        gradients_gb=vram_raw["gradients_gb"],
        gradients_gib=vram_raw["gradients_gib"],
        optimizer_gb=vram_raw["optimizer_gb"],
        optimizer_gib=vram_raw["optimizer_gib"],
        activations_gb=vram_raw["activations_gb"],
        activations_gib=vram_raw["activations_gib"],
        total_gb=vram_raw["total_gb"],
        total_gib=vram_raw["total_gib"],
        weights_evidence=vram_raw["weights_evidence"],
        kv_evidence=vram_raw["kv_evidence"],
        evidence_level=vram_raw["evidence_level"],
        training_kv_disabled_note=vram_raw["training_kv_disabled_note"],
        gpu_compat=[GpuCompatEntryV2(**e) for e in vram_raw["gpu_compat"]],
        recommended_gpu=vram_raw["recommended_gpu"],
    )

    selected_acc = (
        (accelerator or spec.accelerator_pref or vram_dto.recommended_gpu or "L4").strip().upper()
    )
    if selected_acc not in GPU_BY_ID:
        selected_acc = vram_dto.recommended_gpu or "L4"

    eff_duration = duration_minutes or spec.duration_minutes or 30
    eff_allow_higher = bool(allow_higher_cost_fallback or spec.allow_higher_cost_fallback)
    eff_max_rate = max_rate_per_hour if max_rate_per_hour is not None else spec.max_rate_per_hour
    if eff_allow_higher and eff_max_rate is None:
        eff_allow_higher = False

    quote_res = compute_launch_quote(
        accelerator=selected_acc,
        duration_minutes=eff_duration,
        requested_cu_cap=cu_cap,
        auto_fallback=True,
        allow_higher_cost_fallback=eff_allow_higher,
        max_rate_per_hour=eff_max_rate if eff_allow_higher else None,
        allowed_accelerators=allowed_accs,
        require_bf16=(spec.quant == "bf16" or diff_requires_bf16),
    )

    compat_entry = next((e for e in vram_dto.gpu_compat if e.id == selected_acc), None)
    vram_status = compat_entry.status if compat_entry else "uncertain"
    quota_ok = True
    blocking_code: str | None = None
    blocking_reason: str | None = None

    if vram_status in {"insufficient", "unsupported"}:
        quota_ok = False
        blocking_code = "vram_insufficient" if vram_status == "insufficient" else "hardware_unsupported"
        blocking_reason = (
            compat_entry.note
            if compat_entry and compat_entry.note
            else f"{selected_acc} cannot fit estimated {vram_dto.total_gib:.2f} GiB workload."
        )
        warnings.append(blocking_reason)
    elif not is_admin and (quota_profile is None or not quota_profile.compute_enabled):
        quota_ok = False
        blocking_code = "compute_disabled"
        blocking_reason = "Cloud GPU compute is disabled for this account (0-CU Academy mode only)."
    elif quota_profile is not None and not quota_profile.compute_enabled:
        quota_ok = False
        blocking_code = "compute_disabled"
        blocking_reason = "Cloud GPU compute is disabled for this account (0-CU Academy mode only)."
    elif allowed_accs is not None and selected_acc not in allowed_accs:
        quota_ok = False
        blocking_code = "accelerator_not_allowed"
        blocking_reason = f"Accelerator {selected_acc} is outside your allowed tiers ({', '.join(allowed_accs)})."
    elif (
        available_to_commit_cu is not None
        and quote_res.total_reserved_uc > cu_to_micro_cu(available_to_commit_cu)
    ):
        quota_ok = False
        blocking_code = "quota_exceeded"
        blocking_reason = (
            f"Reservation {micro_cu_to_cu(quote_res.total_reserved_uc):.4f} CU "
            f"(incl. {quote_res.stop_buffer_seconds}s risk buffer) exceeds available quota {available_to_commit_cu:.4f} CU."
        )

    launch_quote = LaunchQuote(
        mock_mode=mock_mode,
        accelerator=quote_res.accelerator,
        rate_per_hour=quote_res.rate_per_hour,
        duration_minutes=quote_res.duration_minutes,
        run_budget_cu=round(micro_cu_to_cu(quote_res.run_budget_uc), 6),
        run_budget_uc=quote_res.run_budget_uc,
        stop_buffer_seconds=quote_res.stop_buffer_seconds,
        stop_buffer_cu=round(micro_cu_to_cu(quote_res.stop_buffer_uc), 6),
        stop_buffer_uc=quote_res.stop_buffer_uc,
        stop_buffer_is_guarantee=False,
        stop_buffer_disclosure=quote_res.stop_buffer_disclosure,
        total_reservation_cu=round(micro_cu_to_cu(quote_res.total_reserved_uc), 6),
        total_reserved_cu=round(micro_cu_to_cu(quote_res.total_reserved_uc), 6),
        total_reserved_uc=quote_res.total_reserved_uc,
        max_case_total_reservation_cu=quote_res.max_case_total_reservation_cu,
        max_case_total_reserved_uc=quote_res.max_case_total_reserved_uc,
        fallback_mode=quote_res.fallback_mode,
        allow_higher_cost_fallback=quote_res.allow_higher_cost_fallback,
        max_rate_per_hour=quote_res.max_rate_per_hour,
        candidate_chain=list(quote_res.candidate_chain),
        quota_ok=quota_ok,
        admissible=quota_ok,
        blocking_code=blocking_code,
        blocking_reason=blocking_reason,
        available_to_commit_cu=available_to_commit_cu,
        vram_fit=vram_status,
    )

    if is_diffusion:
        job_type: Any = "comfy_batch"
        queue_eligible = True
        compile_blocking_reason: str | None = None
    elif spec.task_type in {"lora_finetune", "qlora_finetune", "full_finetune"}:
        job_type = "lora_finetune"
        queue_eligible = True
        compile_blocking_reason = None
    else:
        job_type = None
        queue_eligible = False
        compile_blocking_reason = (
            f"Task type '{spec.task_type}' is simulation/interactive only and cannot be enqueued as a batch job."
        )

    # Build full lossless LLaMA-Factory YAML + job_payload
    llama_yaml: str | None = None
    comfy_preset: dict[str, Any] | None = None
    job_payload: dict[str, Any] = {}

    if target in {"all", "llama_factory", "queue_job"} and not is_diffusion:
        overrides = build_lora_training_overrides(
            {
                "model": spec.model_id,
                "task_type": spec.task_type,
                "finetuning_type": "full" if spec.task_type == "full_finetune" else "lora",
                "lora_rank": spec.lora_rank,
                "lora_alpha": spec.lora_alpha,
                "lora_dropout": spec.lora_dropout,
                "rs_lora": spec.rs_lora,
                "target_modules": list(spec.target_modules),
                "quant": spec.quant,
                "seq_len": spec.seq_len,
                "batch_size": spec.batch_size,
                "gradient_accumulation_steps": spec.gradient_accumulation_steps,
                "learning_rate": spec.learning_rate,
                "num_epochs": spec.num_epochs,
            },
            output_dir="/content/colab_easy2use/outputs/compiled_run",
            model=spec.model_id,
        )
        llama_yaml = _render_simple_yaml(overrides)
        job_payload = {
            "model": spec.model_id,
            "model_id": spec.model_id,
            "task_type": spec.task_type,
            "finetuning_type": overrides["finetuning_type"],
            "lora_rank": spec.lora_rank,
            "lora_alpha": spec.lora_alpha,
            "lora_dropout": spec.lora_dropout,
            "rs_lora": spec.rs_lora,
            "target_modules": list(spec.target_modules),
            "quant": spec.quant,
            "seq_len": spec.seq_len,
            "batch_size": spec.batch_size,
            "gradient_accumulation_steps": spec.gradient_accumulation_steps,
            "learning_rate": spec.learning_rate,
            "epochs": spec.num_epochs,
            "num_epochs": spec.num_epochs,
            "use_cache": False,
            "llamafactory_yaml": llama_yaml,
        }
        if spec.dataset_sha256:
            job_payload["dataset_snapshot_sha256"] = spec.dataset_sha256

    if target in {"all", "comfyui", "queue_job"} and is_diffusion:
        latent_channels = 4 if diff_fam == "sdxl" else 16
        # CRIT-P1-04: half-up rounding (e.g. 68/8=8.5 -> 9), matching math spec (never banker's round)
        lh = max(1, (int(diff_h) + 4) // 8)
        lw = max(1, (int(diff_w) + 4) // 8)
        # Generic video (LTX/Hunyuan) default temporal ratio 8 (97->13, diff_06); Wan2.1 3D VAE ratio 4 (17->5, 49->13, 97->25)
        t_ratio = 4 if is_wan_diff else 8
        lf = 1 if diff_frames <= 1 else max(1, math.ceil((diff_frames - 1) / t_ratio) + 1)
        latent_shape = (
            [1, latent_channels, lf, lh, lw]
            if (diff_fam == "video" and diff_frames > 1)
            else [1, latent_channels, lh, lw]
        )
        eff_sampler = spec.diffusion_sampler or (
            "distilled_nfe1" if spec.nfe_one_distilled else ("euler" if diff_fam == "flux" else "ddim")
        )
        eff_seed = spec.diffusion_seed if spec.diffusion_seed is not None else 42
        latent_node_cls = (
            "EmptySD3LatentImage"
            if diff_fam == "flux"
            else ("EmptyHunyuanLatentVideo" if diff_fam == "video" else "EmptyLatentImage")
        )
        latent_inputs: dict[str, Any] = (
            {"width": diff_w, "height": diff_h, "length": diff_frames, "batch_size": 1}
            if diff_fam == "video"
            else {"width": diff_w, "height": diff_h, "batch_size": 1}
        )
        default_workflow: dict[str, Any] = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": spec.model_id},
            },
            "2": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": "masterpiece, high detail", "clip": ["1", 1]},
            },
            "3": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": "blurry, low quality", "clip": ["1", 1]},
            },
            "4": {
                "class_type": latent_node_cls,
                "inputs": latent_inputs,
            },
            "5": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["1", 0],
                    "positive": ["2", 0],
                    "negative": ["3", 0],
                    "latent_image": ["4", 0],
                    "seed": eff_seed,
                    "steps": diff_steps,
                    "cfg": diff_cfg,
                    "sampler_name": eff_sampler,
                    "scheduler": "normal",
                    "denoise": 1.0,
                },
            },
            "6": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["5", 0], "vae": ["1", 2]},
            },
            "7": {
                "class_type": "SaveVideo" if diff_fam == "video" else "SaveImage",
                "inputs": {"images": ["6", 0], "filename_prefix": f"colab_{diff_fam}"},
            },
        }
        comfy_preset = {
            "model_id": spec.model_id,
            "diffusion_family": raw_diff_fam,
            "latent_channels": latent_channels,
            "latent_shape": latent_shape,
            "sampler": eff_sampler,
            "steps": diff_steps,
            "cfg": diff_cfg,
            "eta": spec.diffusion_eta if spec.diffusion_eta is not None else 0.0,
            "width": diff_w,
            "height": diff_h,
            "frames": diff_frames,
            "seed": eff_seed,
            "workflow": default_workflow,
        }
        job_payload = {
            "model_id": spec.model_id,
            "task_type": spec.task_type,
            **comfy_preset,
        }

    # Strictly whitelisted scalar query parameters routed to the matching Marimo dual-lab ASGI mount.
    if is_diffusion:
        is_distilled_flag = bool(
            spec.nfe_one_distilled or spec.diffusion_sampler == "distilled_nfe1"
        )
        resolved_steps = 1 if is_distilled_flag else diff_steps
        resolved_cfg = 1.0 if is_distilled_flag else diff_cfg
        marimo_params: dict[str, str | int | float | bool] = {
            "diffusion_family": raw_diff_fam,
            "model": spec.model_id,
            "task": spec.task_type,
            "width": diff_w,
            "height": diff_h,
            "frames": diff_frames,
            "steps": resolved_steps,
            "cfg": resolved_cfg,
            "distilled": is_distilled_flag,
            "quant": spec.quant,
        }
        marimo_query = "/marimo/diffusion/?" + urlencode(marimo_params)
    else:
        marimo_params = {
            "model": spec.model_id,
            "task": spec.task_type,
            "rank": spec.lora_rank,
            "alpha": spec.lora_alpha,
            "rs_lora": spec.rs_lora,
            "quant": spec.quant,
            "seq_len": spec.seq_len,
            "batch_size": spec.batch_size,
            "use_cache": eff_use_cache,
        }
        if spec.target_modules:
            marimo_params["target_modules"] = ",".join(spec.target_modules)
        if spec.layer_specs:
            warnings.append("heterogeneous_layer_specs_not_encoded_in_marimo_url")
        marimo_query = "/marimo/lora/?" + urlencode(marimo_params)

    return RecipeCompileResponse(
        ok=True,
        zero_cu_verified=True,
        spec=spec,
        task_type=spec.task_type,
        quote=launch_quote,
        launch_quote=launch_quote,
        vram_estimate=vram_dto,
        vram=vram_dto,
        lora=lora_dto,
        recommended_accelerator=vram_dto.recommended_gpu,
        job_type=job_type,
        queue_eligible=queue_eligible,
        blocking_reason=compile_blocking_reason or blocking_reason,
        job_payload=job_payload,
        llama_factory_yaml=llama_yaml,
        comfy_preset=comfy_preset,
        comfyui_preset=comfy_preset,
        marimo_query=marimo_query,
        marimo_query_params=marimo_params,
        warnings=warnings,
    )
