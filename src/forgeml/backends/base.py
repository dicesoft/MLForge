"""Backend base classes for training."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from forgeml.exceptions import BackendError

if TYPE_CHECKING:
    from forgeml.backends.callbacks import TrainingCallback
    from forgeml.backends.result import TrainResult
    from forgeml.config.models import ForgeConfig

_base_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# VRAM estimation helpers (shared across LLM backends)
# ---------------------------------------------------------------------------


def _get_model_size_via_accelerate(model_name: str) -> int | None:
    """Estimate model size by loading on a *meta* device (downloads only config.json).

    Returns total parameter bytes (fp32) or ``None`` on failure.
    """
    if not isinstance(model_name, str):
        return None
    try:
        from accelerate.commands.estimate import create_empty_model
        from accelerate.utils import calculate_maximum_sizes

        model = create_empty_model(model_name, library_name="transformers")
        total_size, _ = calculate_maximum_sizes(model)
        return int(total_size)
    except Exception:
        return None


def _estimate_from_name(model_name: str) -> int:
    """Fallback: extract param count from model name (e.g. '1.5B', '7B').

    Defaults to 7B if nothing is found.  Returns size in bytes (fp32).
    """
    name_str = str(model_name) if model_name else ""
    match = re.search(r"(\d+(?:\.\d+)?)[Bb]", name_str)
    params_b = float(match.group(1)) if match else 7.0
    return int(params_b * 1e9 * 4)  # fp32 bytes


def estimate_llm_vram_mb(
    model_name: str,
    quantization: str | None,
    batch_size: int,
    max_seq_length: int,
    *,
    ref_model_factor: float = 1.0,
    lora_enabled: bool = False,
) -> int:
    """Estimate VRAM in MB for an LLM training run.

    Uses ``accelerate``'s meta-device loader when available, otherwise falls
    back to regex extraction from the model name.

    Args:
        model_name: HuggingFace model id or path.
        quantization: ``"4bit"``, ``"8bit"``, or ``None`` (full precision).
        batch_size: Per-device batch size.
        max_seq_length: Maximum sequence length.
        ref_model_factor: Multiplier for algorithms that keep extra model
            copies in memory (e.g. 2.0 for DPO, 3.0 for PPO).
        lora_enabled: Whether LoRA/QLoRA is used. When True, optimizer
            states and gradients are only computed for adapter params,
            reducing training overhead from ~3x to ~1.2x.
    """
    model_size_bytes = _get_model_size_via_accelerate(model_name)
    if model_size_bytes is None:
        model_size_bytes = _estimate_from_name(model_name)
        _base_logger.debug(
            "VRAM estimate: used name-based fallback for %s (%d bytes)",
            model_name,
            model_size_bytes,
        )

    # Coerce numeric args to int/float for safety (e.g. when called via MagicMock)
    try:
        batch_size = int(batch_size)
    except (TypeError, ValueError):
        batch_size = 4
    try:
        max_seq_length = int(max_seq_length)
    except (TypeError, ValueError):
        max_seq_length = 2048

    # Apply quantization reduction
    quant_str = str(quantization) if quantization else ""
    if quant_str == "4bit":
        model_bytes = model_size_bytes // 8  # fp32 -> 4-bit
    elif quant_str == "8bit":
        model_bytes = model_size_bytes // 4  # fp32 -> 8-bit
    else:
        model_bytes = model_size_bytes  # fp32

    # Training overhead: optimizer states + gradients.
    # Full fine-tuning: ~3x (optimizer ~2x + gradients ~1x).
    # LoRA: only adapter params are optimised (~2-5% of total), so ~1.2x.
    training_overhead = 1.2 if lora_enabled else 3.0

    # Activation memory scales with batch * sequence length, but sub-linearly
    # relative to model weights.  Use a small additive factor instead of a
    # multiplicative one so that bs=4/seq=2048 doesn't inflate the estimate
    # by 4x.
    batch_seq_factor = 0.1 * max(1.0, (batch_size * max_seq_length) / 2048)

    total_bytes = model_bytes * ref_model_factor * (training_overhead + batch_seq_factor)
    return max(512, int(total_bytes / (1024 * 1024)))


def _check_gguf_model_name(model_name: str) -> None:
    """Raise ``BackendError`` if *model_name* looks like a GGUF model repo.

    GGUF repos (e.g. ``unsloth/Qwen3.5-9B-GGUF``) contain only quantised
    GGUF blobs and lack the tokenizer / safetensors files required for
    training.  Call this early in every LLM backend's ``train()`` method.

    Raises:
        BackendError: When the name contains "gguf" (case-insensitive).
    """
    if not isinstance(model_name, str):
        return
    if "gguf" in model_name.lower():
        # Try to suggest the base model name by stripping the -GGUF suffix
        suggestion = re.sub(r"[-_]?[Gg][Gg][Uu][Ff]", "", model_name)
        raise BackendError(
            f"'{model_name}' appears to be a GGUF model repository.\n"
            "GGUF repos do not contain the tokenizer or model weight files "
            "needed for training.\n"
            f"Try using the base model instead: '{suggestion}'"
        )


class BaseBackend(ABC):
    """Abstract base class for all training backends.

    Subclasses should set the following class variables:
        extra_name: The pip extra name for installation (e.g. "trl", "vision").
            If empty, the backend's registered name is used as the extra name.
        priority: Priority within the modality for auto-selection.
            Lower values are tried first. Default is 100 (low priority).
        supports_backend_config: Whether this backend consumes backend_config.
            Default is False. Set True in backends that pass through backend_config.
    """

    extra_name: ClassVar[str] = ""
    priority: ClassVar[int] = 100
    supports_backend_config: ClassVar[bool] = False

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the backend name."""

    @property
    @abstractmethod
    def supported_tasks(self) -> list[str]:
        """Return list of supported task type strings."""

    @abstractmethod
    def check_requirements(self) -> bool:
        """Check whether this backend's dependencies are available.

        Returns:
            True if all requirements are met, False otherwise.
        """

    @abstractmethod
    def train(
        self,
        config: ForgeConfig,
        dataset: Any,
        callbacks: list[TrainingCallback] | None = None,
        log_file: str | None = None,
        quiet: bool = False,
        run_id: str | None = None,
        baseline: bool = False,
        val_dataset: Any | None = None,
    ) -> TrainResult:
        """Run training.

        Args:
            config: Full ForgeML configuration.
            dataset: The loaded and processed dataset.
            callbacks: Optional list of training callbacks.
            log_file: Optional path to save training logs as JSONL.
            quiet: Suppress non-essential output (e.g. Rich progress bars).
            run_id: Optional run identifier. Generated if not provided.
            baseline: If True, evaluate before training to capture baseline metrics.
            val_dataset: Optional validation dataset for evaluation during training.

        Returns:
            TrainResult with model path, metrics, and artifacts.
        """

    def estimate_resources(self, config: ForgeConfig) -> dict[str, Any]:
        """Estimate resource requirements for a training run.

        Args:
            config: Full ForgeML configuration.

        Returns:
            Dict with estimated VRAM, disk space, etc.
        """
        return {
            "vram_mb": 0,
            "disk_mb": 0,
            "estimated_time_minutes": 0,
        }


class LLMBackend(BaseBackend):
    """Extended base class for LLM-specific backends."""

    @abstractmethod
    def merge_lora(self, model_path: str, output_path: str) -> str:
        """Merge LoRA adapters into the base model.

        Args:
            model_path: Path to the LoRA adapter checkpoint.
            output_path: Path to save the merged model.

        Returns:
            Path to the merged model directory.
        """

    @abstractmethod
    def get_tokenizer(self, config: ForgeConfig) -> Any:
        """Load and return the tokenizer for the configured model.

        Args:
            config: Full ForgeML configuration.

        Returns:
            The loaded tokenizer.
        """


class VisionBackend(BaseBackend):
    """Extended base class for vision-specific backends.

    Unlike LLMBackend, vision backends do not have merge_lora() or
    get_tokenizer() methods. Instead, they provide export_onnx() for
    model export.
    """

    @abstractmethod
    def export_onnx(self, model_path: str, output_path: str) -> str:
        """Export the trained model to ONNX format.

        Args:
            model_path: Path to the trained model.
            output_path: Path to save the ONNX model.

        Returns:
            Path to the exported ONNX file.
        """


class AudioBackend(BaseBackend):
    """Extended base class for audio-specific backends.

    Provides audio-specific methods: transcribe (for ASR backends)
    and synthesize (for TTS backends). Not all subclasses need both;
    ASR backends implement transcribe, TTS backends implement synthesize.
    """

    def transcribe(self, model_path: str, audio_path: str) -> str:
        """Transcribe audio to text (ASR backends only).

        Args:
            model_path: Path to the trained model.
            audio_path: Path to the audio file.

        Returns:
            Transcribed text string.

        Raises:
            NotImplementedError: If the backend does not support ASR.
        """
        raise NotImplementedError(f"{self.name} does not support transcription.")

    def synthesize(self, model_path: str, text: str, output_path: str) -> str:
        """Synthesize audio from text (TTS backends only).

        Args:
            model_path: Path to the trained model.
            text: Text to synthesize.
            output_path: Path to save the generated audio.

        Returns:
            Path to the generated audio file.

        Raises:
            NotImplementedError: If the backend does not support TTS.
        """
        raise NotImplementedError(f"{self.name} does not support synthesis.")


class TabularBackend(BaseBackend):
    """Extended base class for tabular/classical-ML backends.

    Provides predict(), feature_importance(), and export_model() methods
    specific to classical ML models (sklearn, XGBoost, LightGBM, CatBoost,
    Prophet). No GPU, LoRA, or tokenizer methods.
    """

    @abstractmethod
    def predict(self, model_path: str, data: Any) -> Any:
        """Run inference on tabular data.

        Args:
            model_path: Path to the saved model file.
            data: Input data (DataFrame, numpy array, or dict).

        Returns:
            Predictions (numpy array or list).
        """

    @abstractmethod
    def feature_importance(self, model_path: str) -> dict[str, float]:
        """Extract feature importance from a trained model.

        Args:
            model_path: Path to the saved model file.

        Returns:
            Dict mapping feature names to importance scores.
        """

    @abstractmethod
    def export_model(self, model_path: str, output_path: str, fmt: str = "joblib") -> str:
        """Export the trained model to a portable format.

        Args:
            model_path: Path to the saved model file.
            output_path: Path to save the exported model.
            fmt: Export format (e.g., "joblib", "pickle", "onnx").

        Returns:
            Path to the exported model file.
        """


class MultimodalBackend(BaseBackend):
    """Extended base class for multimodal backends (VLM, ALM, etc).

    Provides infer() for mixed-input inference (image + text, audio + text).
    Extends with export_gguf_vision() for GGUF vision model export.
    """

    @abstractmethod
    def infer(
        self,
        model_path: str,
        inputs: dict[str, Any],
    ) -> Any:
        """Run inference with mixed inputs.

        Args:
            model_path: Path to the trained model.
            inputs: Dict with modality-specific keys, e.g.,
                    {"image": "path/to/image.jpg", "text": "What is this?"}

        Returns:
            Model output (text response, logits, etc.)
        """

    def export_gguf_vision(
        self,
        model_path: str,
        output_dir: str,
    ) -> tuple[str, str]:
        """Export VLM to GGUF format with separate mmproj.

        Args:
            model_path: Path to the trained model.
            output_dir: Output directory for GGUF files.

        Returns:
            Tuple of (model_gguf_path, mmproj_gguf_path).

        Raises:
            NotImplementedError: If backend does not support GGUF export.
        """
        raise NotImplementedError(f"{self.name} does not support GGUF vision export.")
