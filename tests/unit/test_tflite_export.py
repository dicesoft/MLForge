"""Unit tests for TFLite export (Task 4B.2)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from forgeml.exceptions import ExportError
from forgeml.export.tflite import TFLiteExporter

# ---------------------------------------------------------------------------
# TFLiteExporter basic tests
# ---------------------------------------------------------------------------


class TestTFLiteExporter:
    """Basic TFLiteExporter tests."""

    def test_name(self) -> None:
        exporter = TFLiteExporter()
        assert exporter.name == "tflite"

    def test_export_callable(self) -> None:
        exporter = TFLiteExporter()
        assert hasattr(exporter, "export")
        assert callable(exporter.export)

    def test_validate_callable(self) -> None:
        exporter = TFLiteExporter()
        assert hasattr(exporter, "validate")
        assert callable(exporter.validate)


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------


class TestTFLiteValidation:
    """Test validate() method."""

    def test_validate_nonexistent_path(self, tmp_path: Path) -> None:
        exporter = TFLiteExporter()
        assert exporter.validate(tmp_path / "nonexistent") is False

    def test_validate_non_directory(self, tmp_path: Path) -> None:
        f = tmp_path / "file.txt"
        f.write_text("hi")
        exporter = TFLiteExporter()
        assert exporter.validate(f) is False

    def test_validate_empty_directory(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        exporter = TFLiteExporter()
        assert exporter.validate(model_dir) is False

    def test_validate_valid_model_directory(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        exporter = TFLiteExporter()
        assert exporter.validate(model_dir) is True

    def test_validate_safetensors(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "model.safetensors").write_bytes(b"\x00")
        exporter = TFLiteExporter()
        assert exporter.validate(model_dir) is True

    def test_validate_pytorch_model_bin(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "pytorch_model.bin").write_bytes(b"\x00")
        exporter = TFLiteExporter()
        assert exporter.validate(model_dir) is True


# ---------------------------------------------------------------------------
# Export parameter validation tests
# ---------------------------------------------------------------------------


class TestTFLiteExportParams:
    """Test export parameter validation."""

    def test_invalid_quantize_option(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        output = tmp_path / "output"

        exporter = TFLiteExporter()
        with pytest.raises(ExportError, match="Invalid quantize option"):
            exporter.export(model_dir, output, quantize="int4")

    def test_invalid_delegate_option(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        output = tmp_path / "output"

        exporter = TFLiteExporter()
        with pytest.raises(ExportError, match="Invalid delegate"):
            exporter.export(model_dir, output, delegate="tpu")

    def test_valid_quantize_options(self) -> None:
        from forgeml.export.tflite import _VALID_QUANTIZE_OPTIONS

        assert "none" in _VALID_QUANTIZE_OPTIONS
        assert "float16" in _VALID_QUANTIZE_OPTIONS
        assert "int8" in _VALID_QUANTIZE_OPTIONS

    def test_valid_delegate_options(self) -> None:
        from forgeml.export.tflite import _VALID_DELEGATES

        assert "cpu" in _VALID_DELEGATES
        assert "gpu" in _VALID_DELEGATES
        assert "npu" in _VALID_DELEGATES


# ---------------------------------------------------------------------------
# Export tests (mocked)
# ---------------------------------------------------------------------------


class TestTFLiteExport:
    """Test export() with mocked dependencies."""

    def test_export_missing_onnx2tf(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        output = tmp_path / "output"

        with patch.dict("sys.modules", {"onnx2tf": None}):
            exporter = TFLiteExporter()
            with pytest.raises((ExportError, ImportError), match="onnx2tf"):
                exporter.export(model_dir, output)

    def test_export_missing_tensorflow(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        output = tmp_path / "output"

        mock_onnx2tf = MagicMock()
        with patch.dict("sys.modules", {"onnx2tf": mock_onnx2tf, "tensorflow": None}):
            exporter = TFLiteExporter()
            with pytest.raises((ExportError, ImportError), match="tensorflow"):
                exporter.export(model_dir, output)

    def test_export_invalid_model(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "empty_model"
        model_dir.mkdir()
        output = tmp_path / "output"

        mock_onnx2tf = MagicMock()
        mock_tf = MagicMock()
        with patch.dict("sys.modules", {"onnx2tf": mock_onnx2tf, "tensorflow": mock_tf}):
            exporter = TFLiteExporter()
            with pytest.raises(ExportError, match="Cannot export"):
                exporter.export(model_dir, output)

    def test_export_success_flow(self, tmp_path: Path) -> None:
        """Verify the full export flow with mocked onnx2tf and tensorflow."""
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        output = tmp_path / "output" / "model.tflite"

        mock_onnx2tf = MagicMock()
        mock_tf = MagicMock()

        # Simulate onnx2tf.convert creating a .tflite file
        def fake_convert(**kwargs: object) -> None:
            out_dir = Path(str(kwargs["output_folder_path"]))
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "model_float32.tflite").write_bytes(b"\x00fake_tflite")

        mock_onnx2tf.convert.side_effect = fake_convert

        # Simulate optimum ONNX export creating an .onnx file
        mock_optimum = MagicMock()

        def fake_main_export(**kwargs: object) -> None:
            out = Path(str(kwargs["output"]))
            out.mkdir(parents=True, exist_ok=True)
            (out / "model.onnx").write_bytes(b"\x00fake_onnx")

        mock_optimum.main_export = fake_main_export

        with patch.dict(
            "sys.modules",
            {
                "onnx2tf": mock_onnx2tf,
                "tensorflow": mock_tf,
                "optimum": MagicMock(),
                "optimum.exporters": MagicMock(),
                "optimum.exporters.onnx": mock_optimum,
            },
        ):
            exporter = TFLiteExporter()
            result = exporter.export(model_dir, output, quantize="none", delegate="cpu")

        assert result is not None
        assert result.suffix == ".tflite"
        assert result.exists()


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------


class TestTFLiteCLI:
    """Test the forge convert tflite CLI command."""

    def test_convert_tflite_command_exists(self) -> None:
        from forgeml.cli.convert import convert_app

        command_names = [cmd.name for cmd in convert_app.registered_commands]
        assert "tflite" in command_names

    def test_convert_tflite_nonexistent_model(self) -> None:
        from typer.testing import CliRunner

        from forgeml.cli.convert import convert_app

        runner = CliRunner()
        result = runner.invoke(convert_app, ["tflite", "--model", "/nonexistent/path"])
        assert result.exit_code != 0

    def test_convert_tflite_not_a_directory(self, tmp_path: Path) -> None:
        f = tmp_path / "file.txt"
        f.write_text("hi")

        from typer.testing import CliRunner

        from forgeml.cli.convert import convert_app

        runner = CliRunner()
        result = runner.invoke(convert_app, ["tflite", "--model", str(f)])
        assert result.exit_code != 0
