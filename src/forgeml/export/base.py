"""Base exporter ABC for model export."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class BaseExporter(ABC):
    """Abstract base class for model exporters."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the exporter name (e.g. 'onnx')."""

    @abstractmethod
    def export(
        self,
        model_path: str | Path,
        output_path: str | Path,
        **kwargs: object,
    ) -> Path:
        """Export a model to the target format.

        Args:
            model_path: Path to the source model directory.
            output_path: Path to write the exported model.
            **kwargs: Format-specific options.

        Returns:
            Path to the exported model.

        Raises:
            ExportError: If export fails.
        """

    def validate(self, model_path: str | Path) -> bool:
        """Validate that a model can be exported.

        Args:
            model_path: Path to the model directory.

        Returns:
            True if the model can be exported.
        """
        model_path = Path(model_path)
        if not model_path.exists():
            return False
        if not model_path.is_dir():
            return False
        # Check for standard HF model files
        has_model = any(
            (model_path / f).exists()
            for f in ("config.json", "model.safetensors", "pytorch_model.bin")
        )
        return has_model
