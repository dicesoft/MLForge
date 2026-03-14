"""ForgeML training backends."""

from forgeml.backends.base import (
    AudioBackend,
    BaseBackend,
    LLMBackend,
    MultimodalBackend,
    VisionBackend,
)
from forgeml.backends.callbacks import DefaultTrainingCallback, TrainingCallback
from forgeml.backends.registry import get_backend, get_for_task, list_backends, register_backend
from forgeml.backends.result import TrainResult

__all__ = [
    "AudioBackend",
    "BaseBackend",
    "LLMBackend",
    "MultimodalBackend",
    "VisionBackend",
    "TrainResult",
    "TrainingCallback",
    "DefaultTrainingCallback",
    "register_backend",
    "get_backend",
    "get_for_task",
    "list_backends",
]
