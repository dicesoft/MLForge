"""Multimodal task type registrations."""

from forgeml.tasks.registry import register_task
from forgeml.tasks.types import Modality, TaskInfo, TaskType

# multimodal/vlm — Vision-Language Model fine-tuning, default backend: llava
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.MULTIMODAL, subtask="vlm"),
        description="Vision-Language Model fine-tuning with image+text conversations.",
        default_backend="llava",
        supported_formats=("llava_json", "conversation"),
    )
)
