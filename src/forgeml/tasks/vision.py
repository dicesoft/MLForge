"""Vision task type registrations."""

from forgeml.tasks.registry import register_task
from forgeml.tasks.types import Modality, TaskInfo, TaskType

# vision/classification — ImageFolder format, default backend: vision-classification
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.VISION, subtask="classification"),
        description=("Image classification fine-tuning with labeled image folders."),
        default_backend="vision-classification",
        supported_formats=("image_folder",),
    )
)

# vision/object_detection — COCO/YOLO format, default backend: ultralytics
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.VISION, subtask="object_detection"),
        description=("Object detection training with COCO or YOLO annotated datasets."),
        default_backend="ultralytics",
        supported_formats=("coco", "yolo"),
    )
)

# vision/generation — ImageFolder format, default backend: diffusers
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.VISION, subtask="generation"),
        description=("Image generation fine-tuning (LoRA/DreamBooth) with image folders."),
        default_backend="diffusers",
        supported_formats=("image_folder",),
    )
)
