"""ForgeML exception hierarchy."""

from __future__ import annotations

from typing import Any


class ForgeError(Exception):
    """Base exception for all ForgeML errors."""

    exit_code: int = 1

    def __init__(self, message: str, exit_code: int | None = None) -> None:
        super().__init__(message)
        if exit_code is not None:
            self.exit_code = exit_code

    def to_dict(self) -> dict[str, Any]:
        """Serialize error to a JSON-safe dictionary."""
        return {
            "error": True,
            "code": self.exit_code,
            "type": type(self).__name__,
            "message": str(self),
        }


class ConfigError(ForgeError):
    """Configuration parsing or validation error."""

    exit_code: int = 2


class BackendError(ForgeError):
    """Training backend error (e.g., Unsloth, TRL)."""

    exit_code: int = 3


class NetworkError(ForgeError):
    """Network-related error (downloads, API calls)."""

    exit_code: int = 4


class HardwareError(ForgeError):
    """Hardware detection or resource error (GPU, VRAM)."""

    exit_code: int = 5


class LlamaCppError(ForgeError):
    """llama.cpp related error (build, convert, quantize, serve)."""

    exit_code: int = 6


class EvaluationError(ForgeError):
    """Evaluation-related error (benchmarking, perplexity, lm-eval)."""

    exit_code: int = 7


class PublishingError(ForgeError):
    """Publishing-related error (HuggingFace Hub upload, token validation)."""

    exit_code: int = 8


class ExportError(ForgeError):
    """Model export error (ONNX conversion, validation)."""

    exit_code: int = 9


class AudioError(ForgeError):
    """Audio processing error (loading, resampling, encoding)."""

    exit_code: int = 10


class DataPipelineError(ForgeError):
    """Data pipeline error (augmentation, validation, versioning)."""

    exit_code: int = 11


class SearchError(ForgeError):
    """Hyperparameter search error (Optuna study, trial failures)."""

    exit_code: int = 12


class PipelineError(ForgeError):
    """Pipeline execution error (DAG resolution, step failure, state)."""

    exit_code: int = 13


class ServingError(ForgeError):
    """Model serving error (vLLM, Gradio, server lifecycle)."""

    exit_code: int = 14


class PluginError(ForgeError):
    """Plugin system error (discovery, loading, conflicts)."""

    exit_code: int = 15
