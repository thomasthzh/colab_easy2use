from __future__ import annotations

from .admin import router as admin_router
from .analytics import router as analytics_router
from .datasets import router as datasets_router
from .events import router as events_router
from .health import router as health_router
from .jobs import router as jobs_router
from .learning import router as learning_router
from .operations import router as operations_router
from .overview import router as overview_router
from .proxy import router as proxy_router
from .quotas import router as quotas_router
from .recipes import router as recipes_router
from .session_files import router as session_files_router
from .sessions import router as sessions_router
from .settings import router as settings_router
from .terminal import router as terminal_router

ALL_ROUTERS = (
    health_router,
    overview_router,
    sessions_router,
    terminal_router,
    session_files_router,
    operations_router,
    quotas_router,
    admin_router,
    recipes_router,
    jobs_router,
    datasets_router,
    learning_router,
    analytics_router,
    settings_router,
    events_router,
    proxy_router,
)

__all__ = [
    "ALL_ROUTERS",
    "admin_router",
    "analytics_router",
    "datasets_router",
    "events_router",
    "health_router",
    "jobs_router",
    "learning_router",
    "operations_router",
    "overview_router",
    "proxy_router",
    "quotas_router",
    "recipes_router",
    "session_files_router",
    "sessions_router",
    "settings_router",
    "terminal_router",
]
