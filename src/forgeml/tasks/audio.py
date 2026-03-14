"""Audio task type registrations."""

from forgeml.tasks.registry import register_task
from forgeml.tasks.types import Modality, TaskInfo, TaskType

# audio/asr — Automatic Speech Recognition, default backend: whisper
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.AUDIO, subtask="asr"),
        description="Automatic speech recognition fine-tuning (Whisper).",
        default_backend="whisper",
        supported_formats=("common_voice", "librispeech", "audio_folder"),
    )
)

# audio/classification — Audio classification, default backend: audio-classification
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.AUDIO, subtask="classification"),
        description="Audio classification with labeled audio files.",
        default_backend="audio-classification",
        supported_formats=("audio_folder",),
    )
)
