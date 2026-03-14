"""CoreML model export using coremltools.

Converts PyTorch (HuggingFace) models to Apple CoreML format (.mlpackage).
Requires macOS -- raises an actionable error on other platforms.

Heavy dependencies (coremltools, torch, transformers) are lazy-imported.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from forgeml.exceptions import ExportError
from forgeml.export.base import BaseExporter

logger = logging.getLogger(__name__)

# Supported model architectures for CoreML conversion
_SUPPORTED_ARCHITECTURES = [
    "AutoModelForSequenceClassification",
    "AutoModelForTokenClassification",
    "AutoModelForQuestionAnswering",
    "AutoModelForImageClassification",
    "AutoModel",
]


def _check_platform() -> None:
    """Raise ExportError if not running on macOS.

    Raises:
        ExportError: With actionable suggestion for alternative export formats.
    """
    if sys.platform != "darwin":
        raise ExportError(
            "CoreML export is only supported on macOS.\n"
            "On this platform, consider these alternatives:\n"
            "  - ONNX:   forge convert onnx --model ./output\n"
            "  - TFLite: forge convert tflite --model ./output\n"
            "  - GGUF:   forge convert gguf --model ./output"
        )


class CoreMLExporter(BaseExporter):
    """Export HuggingFace models to Apple CoreML format using coremltools.

    Supports text (classification, NER, QA) and vision (classification)
    models. Requires macOS and the coremltools library.

    Precision options:
        - float32: Full precision, largest model size.
        - float16: Half precision (default), smaller and faster on Apple Neural Engine.
    """

    @property
    def name(self) -> str:
        return "coreml"

    def validate(self, model_path: str | Path) -> bool:
        """Validate that a model can be exported to CoreML.

        Checks platform (macOS only) and verifies the model directory
        contains standard HuggingFace model files.

        Args:
            model_path: Path to the model directory.

        Returns:
            True if the model can be exported.
        """
        # Platform check -- return False rather than raising in validate()
        if sys.platform != "darwin":
            return False

        model_path = Path(model_path)
        if not model_path.exists() or not model_path.is_dir():
            return False

        # Check for standard HF model files
        has_model = any(
            (model_path / f).exists()
            for f in ("config.json", "model.safetensors", "pytorch_model.bin")
        )
        return has_model

    def export(
        self,
        model_path: str | Path,
        output_path: str | Path,
        precision: str = "float16",
        **kwargs: object,
    ) -> Path:
        """Export a HuggingFace model to CoreML format.

        Args:
            model_path: Path to the HuggingFace model directory.
            output_path: Path for the exported CoreML model (.mlpackage).
            precision: Compute precision -- "float32" or "float16" (default).
            **kwargs: Additional options.

        Returns:
            Path to the exported CoreML model.

        Raises:
            ExportError: If export fails, platform is not macOS, or
                dependencies are missing.
        """
        _check_platform()

        try:
            import coremltools as ct
            import torch
        except ImportError as exc:
            raise ExportError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[coreml]'"
            ) from exc

        model_path = Path(model_path).resolve()
        output_path = Path(output_path).resolve()

        if not self.validate(model_path):
            raise ExportError(
                f"Cannot export model at '{model_path}'. "
                "Ensure it is a valid HuggingFace model directory."
            )

        # Ensure output has .mlpackage extension
        if output_path.suffix not in (".mlpackage", ".mlmodel"):
            output_path = output_path / "model.mlpackage"

        try:
            from transformers import AutoConfig, AutoModel

            config = AutoConfig.from_pretrained(str(model_path))
            model = AutoModel.from_pretrained(str(model_path))
            model.eval()

            # Determine input shape from model config
            dummy_input, input_description = self._build_dummy_input(config, model_path)

            # Trace the model
            with torch.no_grad():
                traced_model = torch.jit.trace(model, dummy_input)

            # Convert to CoreML
            compute_precision = (
                ct.precision.FLOAT16 if precision == "float16" else ct.precision.FLOAT32
            )
            mlmodel = ct.convert(
                traced_model,
                inputs=[ct.TensorType(shape=dummy_input.shape, name=input_description)],
                compute_precision=compute_precision,
            )

            output_path.parent.mkdir(parents=True, exist_ok=True)
            mlmodel.save(str(output_path))

            logger.info("CoreML model exported to: %s", output_path)
            return output_path

        except ExportError:
            raise
        except Exception as exc:
            raise ExportError(f"CoreML export failed: {exc}") from exc

    def _build_dummy_input(self, config: object, model_path: Path) -> tuple[object, str]:
        """Build a dummy input tensor for tracing based on model configuration.

        Args:
            config: HuggingFace model config object.
            model_path: Path to the model directory.

        Returns:
            Tuple of (dummy_input_tensor, input_name).
        """
        import torch

        # Check if this is a vision model
        model_type = getattr(config, "model_type", "")
        if hasattr(config, "image_size") or model_type in (
            "vit",
            "swin",
            "convnext",
            "resnet",
            "deit",
        ):
            image_size = getattr(config, "image_size", 224)
            if isinstance(image_size, (list, tuple)):
                h, w = image_size[0], image_size[1]
            else:
                h = w = image_size
            num_channels = getattr(config, "num_channels", 3)
            return torch.randn(1, num_channels, h, w), "pixel_values"

        # Text model -- use input_ids
        max_seq = getattr(config, "max_position_embeddings", 512)
        seq_len = min(max_seq, 128)  # Use a reasonable default for tracing
        return torch.randint(0, 1000, (1, seq_len)), "input_ids"
