"""ForgeML task type system."""

from forgeml.tasks import audio as audio  # noqa: F401 — side-effect import for registration
from forgeml.tasks import (
    multimodal as multimodal,  # noqa: F401 — side-effect import for registration
)
from forgeml.tasks import tabular as tabular  # noqa: F401 — side-effect import for registration
from forgeml.tasks import text as text  # noqa: F401 — side-effect import for registration
from forgeml.tasks import vision as vision  # noqa: F401 — side-effect import for registration
from forgeml.tasks.registry import get_task, list_tasks, register_task
from forgeml.tasks.types import Modality, TaskInfo, TaskType

__all__ = [
    "Modality",
    "TaskType",
    "TaskInfo",
    "register_task",
    "get_task",
    "list_tasks",
]
