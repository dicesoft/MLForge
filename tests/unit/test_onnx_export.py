"""Unit tests for ONNX export — vision model extensions (Task #62)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from forgeml.exceptions import ExportError
from forgeml.export.onnx import ONNXExporter

# ---------------------------------------------------------------------------
# ONNXExporter base tests
# ---------------------------------------------------------------------------


class TestONNXExporter:
    """Basic ONNXExporter tests."""

    def test_name(self) -> None:
        exporter = ONNXExporter()
        assert exporter.name == "onnx"

    def test_export_vision_classification_callable(self) -> None:
        exporter = ONNXExporter()
        assert hasattr(exporter, "export_vision_classification")
        assert callable(exporter.export_vision_classification)

    def test_export_vision_detection_callable(self) -> None:
        exporter = ONNXExporter()
        assert hasattr(exporter, "export_vision_detection")
        assert callable(exporter.export_vision_detection)

    def test_export_callable(self) -> None:
        exporter = ONNXExporter()
        assert hasattr(exporter, "export")
        assert callable(exporter.export)


# ---------------------------------------------------------------------------
# Vision classification export tests
# ---------------------------------------------------------------------------


class TestONNXVisionClassificationExport:
    """Test export_vision_classification with mocked torch/transformers."""

    def test_export_vision_classification_success(self, tmp_path: Path) -> None:
        """Mock torch and transformers to verify export_vision_classification flow."""
        model_path = tmp_path / "model"
        model_path.mkdir()
        (model_path / "config.json").write_text("{}")
        output_path = tmp_path / "output" / "model.onnx"

        mock_model = MagicMock()
        mock_model.eval.return_value = None

        mock_processor = MagicMock()
        mock_processor.size = {"height": 224, "width": 224}

        mock_torch = MagicMock()
        mock_torch.randn.return_value = MagicMock()

        with (
            patch("forgeml.export.onnx.ONNXExporter._validate_vision_export") as mock_validate,
            patch.dict(
                "sys.modules",
                {
                    "torch": mock_torch,
                    "transformers": MagicMock(
                        AutoModelForImageClassification=MagicMock(
                            from_pretrained=MagicMock(return_value=mock_model)
                        ),
                        AutoImageProcessor=MagicMock(
                            from_pretrained=MagicMock(return_value=mock_processor)
                        ),
                    ),
                },
            ),
        ):
            exporter = ONNXExporter()
            result = exporter.export_vision_classification(str(model_path), str(output_path))

        assert result is not None
        mock_torch.onnx.export.assert_called_once()
        mock_validate.assert_called_once()

    def test_export_vision_classification_missing_deps(self, tmp_path: Path) -> None:
        """Should raise ExportError if torch/transformers are missing."""
        model_path = tmp_path / "model"
        model_path.mkdir()
        output_path = tmp_path / "output" / "model.onnx"

        exporter = ONNXExporter()

        with patch.dict("sys.modules", {"torch": None, "transformers": None}):
            with pytest.raises((ExportError, ImportError)):
                exporter.export_vision_classification(str(model_path), str(output_path))


# ---------------------------------------------------------------------------
# Vision detection export tests
# ---------------------------------------------------------------------------


class TestONNXVisionDetectionExport:
    """Test export_vision_detection with mocked ultralytics."""

    def test_export_vision_detection_missing_ultralytics(self, tmp_path: Path) -> None:
        """Should raise ExportError if ultralytics is missing."""
        model_path = tmp_path / "model"
        model_path.mkdir()
        (model_path / "best.pt").write_bytes(b"\x00")
        output_path = tmp_path / "output"

        exporter = ONNXExporter()

        with patch.dict("sys.modules", {"ultralytics": None}):
            with pytest.raises((ExportError, ImportError)):
                exporter.export_vision_detection(str(model_path), str(output_path))


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------


class TestONNXVisionValidation:
    """Test _validate_vision_export with mocked onnxruntime."""

    def test_validate_vision_export_success(self, tmp_path: Path) -> None:
        """Validation should pass when output shape matches."""
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"\x00")

        mock_session = MagicMock()
        mock_input = MagicMock()
        mock_input.name = "pixel_values"
        mock_session.get_inputs.return_value = [mock_input]

        import numpy as np

        mock_output = np.random.randn(1, 10).astype(np.float32)
        mock_session.run.return_value = [mock_output]

        mock_ort = MagicMock()
        mock_ort.InferenceSession.return_value = mock_session

        with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
            exporter = ONNXExporter()
            # Should not raise
            exporter._validate_vision_export(onnx_file, input_shape=(1, 3, 224, 224))

    def test_validate_vision_export_batch_mismatch(self, tmp_path: Path) -> None:
        """Validation should raise when batch dimension doesn't match."""
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"\x00")

        mock_session = MagicMock()
        mock_input = MagicMock()
        mock_input.name = "pixel_values"
        mock_session.get_inputs.return_value = [mock_input]

        import numpy as np

        # Output batch=2, input batch=1 -> mismatch
        mock_output = np.random.randn(2, 10).astype(np.float32)
        mock_session.run.return_value = [mock_output]

        mock_ort = MagicMock()
        mock_ort.InferenceSession.return_value = mock_session

        with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
            exporter = ONNXExporter()
            with pytest.raises(ExportError, match="batch dimension mismatch"):
                exporter._validate_vision_export(onnx_file, input_shape=(1, 3, 224, 224))
