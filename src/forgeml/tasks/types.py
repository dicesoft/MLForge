"""Task type definitions for ForgeML."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from forgeml.exceptions import ConfigError


class Modality(str, Enum):
    """Supported input modalities."""

    TEXT = "text"
    VISION = "vision"
    AUDIO = "audio"
    MULTIMODAL = "multimodal"
    TABULAR = "tabular"


# Common modality aliases that users may type instead of the canonical name
_MODALITY_ALIASES: dict[str, str] = {
    "image": "vision",
    "img": "vision",
    "visual": "vision",
    "sound": "audio",
    "speech": "audio",
    "multi": "multimodal",
    "vlm": "multimodal",
}


@dataclass(frozen=True)
class TaskType:
    """Immutable task type identifier (e.g., text/chat)."""

    modality: Modality
    subtask: str

    def __str__(self) -> str:
        return f"{self.modality.value}/{self.subtask}"

    @staticmethod
    def from_string(task_string: str) -> TaskType:
        """Parse a task type string like 'text/chat' into a TaskType.

        Args:
            task_string: A string in the format 'modality/subtask'.

        Returns:
            A TaskType instance.

        Raises:
            ConfigError: If the string format is invalid or the modality is unknown.
        """
        parts = task_string.strip().split("/")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ConfigError(
                f"Invalid task type format: '{task_string}'. "
                f"Expected 'modality/subtask' (e.g., 'text/chat')."
            )

        modality_str, subtask = parts[0], parts[1]

        # Resolve common modality aliases (e.g., "image" -> "vision")
        if modality_str in _MODALITY_ALIASES:
            modality_str = _MODALITY_ALIASES[modality_str]

        try:
            modality = Modality(modality_str)
        except ValueError:
            valid = ", ".join(m.value for m in Modality)
            raise ConfigError(f"Unknown modality: '{modality_str}'. Valid modalities: {valid}")

        return TaskType(modality=modality, subtask=subtask)


@dataclass(frozen=True)
class TaskInfo:
    """Metadata about a registered task type."""

    task_type: TaskType
    description: str
    default_backend: str
    supported_formats: tuple[str, ...]
