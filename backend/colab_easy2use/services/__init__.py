"""Domain services for colab_easy2use."""

from .budget import BudgetExceededError, BudgetService
from .datasets import DatasetService, starter_alpaca_jsonl, validate_dataset_content
from .events import EventBus
from .juicer import check_vram_fit, compute_cu_juicer, compute_lora_math, estimate_vram
from .recipes import RECIPE_BY_ID, RECIPE_CATALOG, RecipeService
from .scheduler import BatchSchedulerService
from .sessions import EXEC_PRESETS, SessionService
from .telemetry import TelemetryService
from .tunnels import TunnelService
from .watchdog import WatchdogService

__all__ = [
    "BatchSchedulerService",
    "BudgetExceededError",
    "BudgetService",
    "DatasetService",
    "EXEC_PRESETS",
    "EventBus",
    "RECIPE_BY_ID",
    "RECIPE_CATALOG",
    "RecipeService",
    "SessionService",
    "TelemetryService",
    "TunnelService",
    "WatchdogService",
    "check_vram_fit",
    "compute_cu_juicer",
    "compute_lora_math",
    "estimate_vram",
    "starter_alpaca_jsonl",
    "validate_dataset_content",
]
