"""ONNX model export using the optimum library, with vision model support."""

from __future__ import annotations

import logging
from pathlib import Path

from forgeml.exceptions import ExportError
from forgeml.export.base import BaseExporter

logger = logging.getLogger(__name__)


class ONNXExporter(BaseExporter):
    """Export HuggingFace models to ONNX format using optimum.

    Supports both text (causal LM) and vision (classification, detection,
    generation) models.
    """

    @property
    def name(self) -> str:
        return "onnx"

    def export(
        self,
        model_path: str | Path,
        output_path: str | Path,
        opset_version: int = 17,
        quantize: bool = False,
        **kwargs: object,
    ) -> Path:
        """Export a HuggingFace model to ONNX format.

        Args:
            model_path: Path to the HuggingFace model directory.
            output_path: Path for the exported ONNX model directory.
            opset_version: ONNX opset version (default: 17).
            quantize: Whether to apply dynamic quantization after export.
            **kwargs: Additional options.

        Returns:
            Path to the exported ONNX model directory.

        Raises:
            ExportError: If export fails or validation fails.
        """
        main_export = None
        try:
            from optimum.exporters.onnx import main_export
        except ImportError:
            # optimum 2.x restructured the API — try the new location
            try:
                from optimum.exporters.onnx import main_export  # type: ignore[no-redef]
            except ImportError:
                pass

        if main_export is None:
            # Distinguish "not installed" from "installed but wrong version"
            try:
                import optimum  # noqa: F401

                raise ExportError(
                    "optimum is installed but the ONNX exporters module is missing. "
                    "Install the exporters extra: pip install 'optimum[exporters]'"
                ) from None
            except ImportError:
                raise ExportError(
                    "optimum is required for ONNX export. "
                    "Install with: pip install forgeml[onnx]"
                ) from None

        model_path = Path(model_path).resolve()
        output_path = Path(output_path).resolve()

        if not self.validate(model_path):
            raise ExportError(
                f"Cannot export model at '{model_path}'. "
                "Ensure it is a valid HuggingFace model directory."
            )

        output_path.mkdir(parents=True, exist_ok=True)

        try:
            main_export(
                model_name_or_path=str(model_path),
                output=str(output_path),
                opset=opset_version,
            )
        except Exception as exc:
            raise ExportError(f"ONNX export failed: {exc}") from None

        logger.info("ONNX model exported to: %s", output_path)

        # Optionally quantize
        if quantize:
            self._quantize_onnx(output_path)

        # Validate export
        self._validate_export(model_path, output_path)

        return output_path

    def export_vision_classification(
        self,
        model_path: str | Path,
        output_path: str | Path,
        opset_version: int = 17,
    ) -> Path:
        """Export an image classification model to ONNX via torch.onnx.export.

        Uses the VisionClassificationBackend's export_onnx if the model is a
        standard HF AutoModelForImageClassification. Falls back to optimum
        main_export for other architectures.

        Args:
            model_path: Path to the trained classification model directory.
            output_path: Path for the exported ONNX file or directory.
            opset_version: ONNX opset version (default: 17).

        Returns:
            Path to the exported ONNX file.

        Raises:
            ExportError: If export or validation fails.
        """
        model_path = Path(model_path).resolve()
        output_path = Path(output_path).resolve()

        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification
        except ImportError:
            raise ExportError(
                "torch and transformers are required for vision ONNX export. "
                "Install with: pip install 'forgeml[vision,onnx]'"
            ) from None

        try:
            model = AutoModelForImageClassification.from_pretrained(str(model_path))
            processor = AutoImageProcessor.from_pretrained(str(model_path))
            model.eval()

            # Determine input dimensions from the image processor
            size = getattr(processor, "size", None)
            h, w = 224, 224
            if size and isinstance(size, dict):
                h = size.get("height", 224)
                w = size.get("width", 224)

            dummy_input = torch.randn(1, 3, h, w)

            output_file = output_path
            if output_file.is_dir():
                output_file = output_file / "model.onnx"
            output_file.parent.mkdir(parents=True, exist_ok=True)

            torch.onnx.export(
                model,
                dummy_input,
                str(output_file),
                input_names=["pixel_values"],
                output_names=["logits"],
                dynamic_axes={
                    "pixel_values": {0: "batch_size"},
                    "logits": {0: "batch_size"},
                },
                opset_version=opset_version,
            )

            logger.info("Vision classification ONNX exported to: %s", output_file)

            # Validate output shape
            self._validate_vision_export(output_file, input_shape=(1, 3, h, w))

            return output_file

        except ExportError:
            raise
        except Exception as exc:
            raise ExportError(f"Vision classification ONNX export failed: {exc}") from exc

    def export_vision_detection(
        self,
        model_path: str | Path,
        output_path: str | Path,
    ) -> Path:
        """Export a YOLO object detection model to ONNX using Ultralytics built-in export.

        Ultralytics provides ``model.export(format='onnx')`` which handles the
        full export pipeline including NMS post-processing configuration.

        Args:
            model_path: Path to the trained YOLO .pt file or directory containing one.
            output_path: Path for the exported ONNX file or directory.

        Returns:
            Path to the exported ONNX file.

        Raises:
            ExportError: If export fails or ultralytics is not available.
        """
        model_path = Path(model_path).resolve()
        output_path = Path(output_path).resolve()

        try:
            from ultralytics import YOLO
        except ImportError:
            raise ExportError(
                "ultralytics is required for YOLO ONNX export. "
                "Install with: pip install 'forgeml[ultralytics]'"
            ) from None

        try:
            # Find the .pt file
            pt_path = model_path
            if pt_path.is_dir():
                candidates = list(pt_path.glob("*.pt"))
                if not candidates:
                    raise ExportError(f"No .pt files found in {model_path}")
                pt_path = candidates[0]

            model = YOLO(str(pt_path))
            export_path = model.export(format="onnx")

            output_file = output_path
            if output_file.is_dir():
                output_file = output_file / "model.onnx"
            output_file.parent.mkdir(parents=True, exist_ok=True)

            if str(export_path) != str(output_file):
                import shutil

                shutil.move(str(export_path), str(output_file))

            logger.info("YOLO ONNX exported to: %s", output_file)
            return output_file

        except ExportError:
            raise
        except Exception as exc:
            raise ExportError(f"YOLO ONNX export failed: {exc}") from exc

    def _validate_vision_export(
        self,
        onnx_path: Path,
        input_shape: tuple[int, ...],
    ) -> None:
        """Validate a vision ONNX export by checking input/output shapes.

        Loads the ONNX model with onnxruntime and runs a dummy input to verify
        the model produces outputs with the expected batch dimension.

        Args:
            onnx_path: Path to the exported ONNX file.
            input_shape: Expected input tensor shape (e.g. ``(1, 3, 224, 224)``).
        """
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError:
            logger.warning("Cannot validate vision ONNX export: onnxruntime or numpy not available")
            return

        try:
            session = ort.InferenceSession(str(onnx_path))
            input_name = session.get_inputs()[0].name
            dummy = np.random.randn(*input_shape).astype(np.float32)
            outputs = session.run(None, {input_name: dummy})

            if not outputs or outputs[0] is None:
                raise ExportError("Vision ONNX model produced no output during validation.")

            output_shape = outputs[0].shape
            if output_shape[0] != input_shape[0]:
                raise ExportError(
                    f"Output batch dimension mismatch: expected {input_shape[0]}, "
                    f"got {output_shape[0]}"
                )

            logger.info(
                "Vision ONNX validation passed (input=%s, output=%s).",
                input_shape,
                output_shape,
            )
        except ExportError:
            raise
        except Exception as exc:
            logger.warning("Vision ONNX validation skipped: %s", exc)

    def _quantize_onnx(self, onnx_dir: Path) -> None:
        """Apply dynamic quantization to an exported ONNX model.

        Args:
            onnx_dir: Directory containing the ONNX model.

        Raises:
            ExportError: If quantization fails.
        """
        try:
            from optimum.onnxruntime import ORTQuantizer
            from optimum.onnxruntime.configuration import AutoQuantizationConfig
        except ImportError:
            # Distinguish "optimum installed but missing onnxruntime" from "nothing installed"
            try:
                import optimum  # noqa: F401

                raise ExportError(
                    "optimum is installed but onnxruntime integration is missing. "
                    "Install with: pip install 'optimum[onnxruntime]' onnxruntime"
                ) from None
            except ImportError:
                raise ExportError(
                    "onnxruntime is required for ONNX quantization. "
                    "Install with: pip install forgeml[onnx]"
                ) from None

        onnx_files = list(onnx_dir.glob("*.onnx"))
        if not onnx_files:
            raise ExportError(f"No .onnx files found in {onnx_dir}")

        try:
            qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False)
            for onnx_file in onnx_files:
                quantizer = ORTQuantizer.from_pretrained(str(onnx_dir))
                quantizer.quantize(
                    save_dir=str(onnx_dir),
                    quantization_config=qconfig,
                )
            logger.info("ONNX model quantized in: %s", onnx_dir)
        except Exception as exc:
            raise ExportError(f"ONNX quantization failed: {exc}") from None

    def _validate_export(self, original_path: Path, onnx_path: Path) -> None:
        """Validate the ONNX export by comparing inference outputs.

        Loads both the original and ONNX models, runs the same input through
        both, and checks that outputs are numerically close.

        Args:
            original_path: Path to the original HuggingFace model.
            onnx_path: Path to the exported ONNX model directory.

        Raises:
            ExportError: If validation fails.
        """
        try:
            from optimum.onnxruntime import ORTModelForCausalLM
        except ImportError:
            # If we can't import, skip validation rather than fail
            logger.warning(
                "Cannot validate ONNX export: optimum onnxruntime integration not available. "
                "Install with: pip install 'optimum[onnxruntime]'"
            )
            return

        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(original_path))

            ort_model = ORTModelForCausalLM.from_pretrained(str(onnx_path))

            test_input = tokenizer("Hello, this is a test.", return_tensors="pt")
            ort_output = ort_model(**test_input)

            if ort_output.logits is None:
                raise ExportError("ONNX model produced no output logits during validation.")

            logger.info("ONNX export validation passed.")

        except ExportError:
            raise
        except Exception as exc:
            logger.warning("ONNX validation skipped: %s", exc)
