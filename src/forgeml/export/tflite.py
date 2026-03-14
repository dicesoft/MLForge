"""TFLite model export via PyTorch -> ONNX -> TFLite pipeline.

Uses onnx2tf to convert ONNX models to TFLite format. This is the most
reliable cross-framework conversion path for HuggingFace models.

Supported model architectures:
    - Vision classification (ViT, ResNet, ConvNeXt, EfficientNet, Swin)
    - Text classification (BERT, DistilBERT, RoBERTa -- encoder-only)
    - Audio classification (Wav2Vec2, HuBERT -- encoder-only)

Not supported (known limitations):
    - Autoregressive / decoder-only LLMs (use GGUF instead)
    - Models with dynamic control flow (if/while in forward pass)
    - Models with complex custom ops not in the ONNX spec

Heavy dependencies (onnx2tf, tensorflow, torch, optimum) are lazy-imported.
"""

from __future__ import annotations

import logging
from pathlib import Path

from forgeml.exceptions import ExportError
from forgeml.export.base import BaseExporter

logger = logging.getLogger(__name__)

_VALID_QUANTIZE_OPTIONS = ("none", "float16", "int8")
_VALID_DELEGATES = ("cpu", "gpu", "npu")


class TFLiteExporter(BaseExporter):
    """Export HuggingFace models to TensorFlow Lite format.

    Conversion pipeline: PyTorch model -> ONNX -> TFLite (via onnx2tf).

    Supports quantization options:
        - none: No quantization (float32).
        - float16: Float16 quantization (smaller, faster on mobile GPU).
        - int8: Int8 post-training quantization (smallest, fastest on NPU/DSP).

    Delegate hints:
        - cpu: Default CPU inference.
        - gpu: GPU delegate (mobile GPU acceleration).
        - npu: NPU/DSP delegate (edge TPU, Hexagon DSP, etc.).
    """

    @property
    def name(self) -> str:
        return "tflite"

    def validate(self, model_path: str | Path) -> bool:
        """Validate that a model can be exported to TFLite.

        Checks that the model directory exists and contains standard
        HuggingFace model files.

        Args:
            model_path: Path to the model directory.

        Returns:
            True if the model can be exported.
        """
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
        quantize: str = "none",
        delegate: str = "cpu",
        **kwargs: object,
    ) -> Path:
        """Export a HuggingFace model to TFLite format.

        Pipeline: HF model -> ONNX (via optimum/torch) -> TFLite (via onnx2tf).

        Args:
            model_path: Path to the HuggingFace model directory.
            output_path: Path for the exported TFLite model file.
            quantize: Quantization mode -- "none", "float16", or "int8".
            delegate: Target delegate -- "cpu", "gpu", or "npu".
            **kwargs: Additional options.

        Returns:
            Path to the exported TFLite model.

        Raises:
            ExportError: If export fails or dependencies are missing.
        """
        # Validate inputs
        if quantize not in _VALID_QUANTIZE_OPTIONS:
            raise ExportError(
                f"Invalid quantize option '{quantize}'. "
                f"Valid options: {', '.join(_VALID_QUANTIZE_OPTIONS)}"
            )
        if delegate not in _VALID_DELEGATES:
            raise ExportError(
                f"Invalid delegate '{delegate}'. Valid options: {', '.join(_VALID_DELEGATES)}"
            )

        try:
            import onnx2tf  # noqa: F401
        except ImportError:
            raise ExportError(
                "onnx2tf is required for TFLite export. Install with: pip install 'forgeml[tflite]'"
            ) from None

        try:
            import tensorflow  # noqa: F401
        except ImportError:
            raise ExportError(
                "tensorflow is required for TFLite export. "
                "Install with: pip install 'forgeml[tflite]'"
            ) from None

        model_path = Path(model_path).resolve()
        output_path = Path(output_path).resolve()

        if not self.validate(model_path):
            raise ExportError(
                f"Cannot export model at '{model_path}'. "
                "Ensure it is a valid HuggingFace model directory."
            )

        # Ensure output has .tflite extension
        if output_path.suffix != ".tflite":
            output_path = output_path / "model.tflite"

        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            # Step 1: Export to ONNX
            onnx_path = self._export_to_onnx(model_path, output_path.parent)

            # Step 2: Convert ONNX to TFLite
            tflite_path = self._convert_onnx_to_tflite(onnx_path, output_path, quantize=quantize)

            logger.info(
                "TFLite model exported to: %s (quantize=%s, delegate=%s)",
                tflite_path,
                quantize,
                delegate,
            )
            return tflite_path

        except ExportError:
            raise
        except Exception as exc:
            raise ExportError(f"TFLite export failed: {exc}") from exc

    def _export_to_onnx(self, model_path: Path, work_dir: Path) -> Path:
        """Export the HuggingFace model to ONNX as an intermediate step.

        Tries optimum first (cleaner output), falls back to torch.onnx.

        Args:
            model_path: Path to the HuggingFace model directory.
            work_dir: Working directory for intermediate files.

        Returns:
            Path to the exported ONNX file.

        Raises:
            ExportError: If ONNX export fails.
        """
        onnx_dir = work_dir / "_onnx_intermediate"
        onnx_dir.mkdir(parents=True, exist_ok=True)

        # Try optimum first
        try:
            from optimum.exporters.onnx import main_export

            main_export(
                model_name_or_path=str(model_path),
                output=str(onnx_dir),
                opset=17,
            )
            # Find the generated .onnx file
            onnx_files = list(onnx_dir.glob("*.onnx"))
            if onnx_files:
                logger.info("ONNX intermediate created via optimum: %s", onnx_files[0])
                return onnx_files[0]
        except ImportError:
            logger.debug("optimum not available, falling back to torch.onnx")
        except Exception as exc:
            logger.debug("optimum export failed (%s), falling back to torch.onnx", exc)

        # Fallback: torch.onnx.export
        try:
            import torch
            from transformers import AutoConfig, AutoModel

            config = AutoConfig.from_pretrained(str(model_path))
            model = AutoModel.from_pretrained(str(model_path))
            model.eval()

            # Build dummy input
            max_seq = getattr(config, "max_position_embeddings", 512)
            seq_len = min(max_seq, 128)
            dummy_input = torch.randint(0, 1000, (1, seq_len))

            onnx_file = onnx_dir / "model.onnx"
            torch.onnx.export(
                model,
                dummy_input,
                str(onnx_file),
                input_names=["input_ids"],
                output_names=["output"],
                dynamic_axes={
                    "input_ids": {0: "batch_size", 1: "sequence_length"},
                    "output": {0: "batch_size"},
                },
                opset_version=17,
            )
            logger.info("ONNX intermediate created via torch.onnx: %s", onnx_file)
            return onnx_file

        except ImportError as exc:
            raise ExportError(
                f"torch and transformers are required for ONNX intermediate export: {exc}. "
                "Install with: pip install 'forgeml[torch]'"
            ) from exc

    def _convert_onnx_to_tflite(
        self,
        onnx_path: Path,
        output_path: Path,
        quantize: str = "none",
    ) -> Path:
        """Convert an ONNX model to TFLite using onnx2tf.

        Args:
            onnx_path: Path to the ONNX model file.
            output_path: Desired path for the TFLite output file.
            quantize: Quantization mode.

        Returns:
            Path to the exported TFLite file.
        """
        import onnx2tf

        # onnx2tf outputs to a directory
        tf_output_dir = output_path.parent / "_tf_intermediate"

        # Build onnx2tf arguments
        onnx2tf_kwargs: dict[str, object] = {
            "input_onnx_file_path": str(onnx_path),
            "output_folder_path": str(tf_output_dir),
            "non_verbose": True,
        }

        # Apply quantization
        if quantize == "float16":
            onnx2tf_kwargs["output_signaturedefs"] = True
            onnx2tf_kwargs["copy_onnx_input_output_names_to_tflite"] = True
        elif quantize == "int8":
            onnx2tf_kwargs["output_integer_quantized_tflite"] = True

        onnx2tf.convert(**onnx2tf_kwargs)

        # Find the generated .tflite file
        tflite_files = list(tf_output_dir.rglob("*.tflite"))
        if not tflite_files:
            raise ExportError(
                f"onnx2tf conversion completed but no .tflite file found in {tf_output_dir}"
            )

        # Move the first .tflite file to the desired output path
        import shutil

        source_tflite = tflite_files[0]
        shutil.move(str(source_tflite), str(output_path))

        # Clean up intermediate files
        try:
            shutil.rmtree(str(tf_output_dir))
        except OSError:
            logger.debug("Could not clean up intermediate TF directory: %s", tf_output_dir)

        return output_path

    def _apply_post_quantization(self, tflite_path: Path, quantize: str) -> Path:
        """Apply post-training quantization to a TFLite model.

        Args:
            tflite_path: Path to the TFLite model file.
            quantize: Quantization mode ("float16" or "int8").

        Returns:
            Path to the quantized TFLite model.
        """
        import tensorflow as tf

        converter = tf.lite.TFLiteConverter.from_saved_model(
            str(tflite_path.parent / "_tf_intermediate")
        )

        if quantize == "float16":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        elif quantize == "int8":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

        tflite_model = converter.convert()

        quantized_path = tflite_path.parent / f"model_{quantize}.tflite"
        quantized_path.write_bytes(tflite_model)

        logger.info("TFLite model quantized (%s): %s", quantize, quantized_path)
        return quantized_path
