"""Task type registry for ForgeML."""

from __future__ import annotations

from forgeml.exceptions import ConfigError
from forgeml.tasks.types import TaskInfo, TaskType

# Module-level singleton registry
_registry: dict[str, TaskInfo] = {}


def register_task(task_info: TaskInfo) -> None:
    """Register a task type with its metadata.

    Args:
        task_info: TaskInfo describing the task type.

    Raises:
        ConfigError: If the task type is already registered.
    """
    key = str(task_info.task_type)
    if key in _registry:
        raise ConfigError(f"Task type '{key}' is already registered.")
    _registry[key] = task_info


def get_task(task_string: str) -> TaskInfo:
    """Look up a registered task type by its string identifier.

    Args:
        task_string: Task type string (e.g., 'text/chat').

    Returns:
        TaskInfo for the requested task type.

    Raises:
        ConfigError: If the task type string is invalid or not registered.
    """
    # Validate the format first
    task_type = TaskType.from_string(task_string)
    key = str(task_type)

    if key not in _registry:
        registered = ", ".join(sorted(_registry.keys())) or "(none)"
        raise ConfigError(f"Unknown task type: '{key}'. Registered tasks: {registered}")

    return _registry[key]


def list_tasks() -> list[TaskInfo]:
    """Return all registered task types.

    Returns:
        List of TaskInfo objects, sorted by task type string.
    """
    return [_registry[k] for k in sorted(_registry.keys())]


def _clear_registry() -> None:
    """Clear all registered tasks. For testing only."""
    _registry.clear()
