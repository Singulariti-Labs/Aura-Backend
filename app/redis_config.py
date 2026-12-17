"""Shared Redis key namespace for this deployment."""

import os

DEFAULT_NAMESPACE = "compute-agent"


def redis_namespace() -> str:
    namespace = os.getenv(
        "REDIS_NAMESPACE", os.getenv("TASK_COORDINATOR_NAMESPACE", DEFAULT_NAMESPACE)
    ).strip()
    if not namespace or "{" in namespace or "}" in namespace:
        raise ValueError("Invalid REDIS_NAMESPACE")
    return namespace


def redis_prefix(namespace: str, feature: str) -> str:
    # Lua scripts require all keys for one feature to share a Redis hash slot.
    return f"{{{namespace}:{feature}}}:"
