"""Coordinator construction and the process-wide configured instance."""

from .base import TaskCoordinator
from .config import TaskCoordinatorSettings
from .memory import InMemoryTaskCoordinator


def create_task_coordinator(
    settings: TaskCoordinatorSettings | None = None,
) -> TaskCoordinator:
    """Create the configured coordinator implementation."""

    resolved_settings = settings or TaskCoordinatorSettings.from_env()
    if resolved_settings.backend == "memory":
        return InMemoryTaskCoordinator(resolved_settings)

    if resolved_settings.backend == "redis":
        from .redis_backend import RedisTaskCoordinator

        return RedisTaskCoordinator(resolved_settings)

    raise ValueError(
        f"Unsupported task coordinator backend: {resolved_settings.backend!r}"
    )


task_coordinator = create_task_coordinator()
