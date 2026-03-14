"""Unit tests for CoreML export (Task 4B.1)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from forgeml.exceptions import ExportError
from forgeml.export.coreml import CoreMLExporter, _check_platform

# ---------------------------------------------------------------------------
# Platform check tests
# ---------------------------------------------------------------------------


class TestPlatformCheck:
    """Test macOS-only platform requirement."""

    def test_check_platform_linux_raises(self) -> None:
        with patch("forgeml.export.coreml.sys") as mock_sys:
            mock_sys.platform = "linux"
            with pytest.raises(ExportError, match="only supported on macOS"):
                _check_platform()

    def test_check_platform_windows_raises(self) -> None:
        with patch("forgeml.export.coreml.sys") as mock_sys:
            mock_sys.platform = "win32"
            with pytest.raises(ExportError, match="only supported on macOS"):
                _check_platform()

    def test_check_platform_macos_ok(self) -> None:
        with patch("forgeml.export.coreml.sys") as mock_sys:
            mock_sys.platform = "darwin"
            # Should not raise
            _check_platform()

    def test_error_message_suggests_alternatives(self) -> None:
        with patch("forgeml.export.coreml.sys") as mock_sys:
            mock_sys.platform = "linux"
            with pytest.raises(ExportError, match="ONNX") as exc_info:
                _check_platform()
            msg = str(exc_info.value)
            assert "TFLite" in msg
            assert "GGUF" in msg


# ---------------------------------------------------------------------------
# CoreMLExporter basic tests
# ---------------------------------------------------------------------------


class TestCoreMLExporter:
    """Basic CoreMLExporter tests."""

    def test_name(self) -> None:
        exporter = CoreMLExporter()
        assert exporter.name == "coreml"

    def test_export_callable(self) -> None:
        exporter = CoreMLExporter()
        assert hasattr(exporter, "export")
        assert callable(exporter.export)

    def test_validate_callable(self) -> None:
        exporter = CoreMLExporter()
        assert hasattr(exporter, "validate")
        assert callable(exporter.validate)


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------


class TestCoreMLValidation:
    """Test validate() method."""

    def test_validate_nonexistent_path(self, tmp_path: Path) -> None:
        with patch("forgeml.export.coreml.sys") as mock_sys:
            mock_sys.platform = "darwin"
            exporter = CoreMLExporter()
            assert exporter.validate(tmp_path / "nonexistent") is False

    def test_validate_non_directory(self, tmp_path: Path) -> None:
        f = tmp_path / "file.txt"
        f.write_text("hi")
        with patch("forgeml.export.coreml.sys") as mock_sys:
            mock_sys.platform = "darwin"
            exporter = CoreMLExporter()
            assert exporter.validate(f) is False

    def test_validate_empty_directory(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        with patch("forgeml.export.coreml.sys") as mock_sys:
            mock_sys.platform = "darwin"
            exporter = CoreMLExporter()
            assert exporter.validate(model_dir) is False

    def test_validate_valid_model_directory(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        with patch("forgeml.export.coreml.sys") as mock_sys:
            mock_sys.platform = "darwin"
            exporter = CoreMLExporter()
            assert exporter.validate(model_dir) is True

    def test_validate_safetensors(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "model.safetensors").write_bytes(b"\x00")
        with patch("forgeml.export.coreml.sys") as mock_sys:
            mock_sys.platform = "darwin"
            exporter = CoreMLExporter()
            assert exporter.validate(model_dir) is True

    def test_validate_returns_false_on_wrong_platform(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        with patch("forgeml.export.coreml.sys") as mock_sys:
            mock_sys.platform = "linux"
            exporter = CoreMLExporter()
            assert exporter.validate(model_dir) is False


# ---------------------------------------------------------------------------
# Export tests (mocked)
# ---------------------------------------------------------------------------


class TestCoreMLExport:
    """Test export() with mocked dependencies."""

    def test_export_raises_on_wrong_platform(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        output = tmp_path / "output"

        with patch("forgeml.export.coreml.sys") as mock_sys:
            mock_sys.platform = "win32"
            exporter = CoreMLExporter()
            with pytest.raises(ExportError, match="only supported on macOS"):
                exporter.export(model_dir, output)

    def test_export_missing_coremltools(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        output = tmp_path / "output"

        with (
            patch("forgeml.export.coreml.sys") as mock_sys,
            patch.dict("sys.modules", {"coremltools": None, "torch": MagicMock()}),
        ):
            mock_sys.platform = "darwin"
            exporter = CoreMLExporter()
            with pytest.raises((ExportError, ImportError)):
                exporter.export(model_dir, output)

    def test_export_invalid_model(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "empty_model"
        model_dir.mkdir()
        output = tmp_path / "output"

        mock_ct = MagicMock()
        mock_torch = MagicMock()

        with (
            patch("forgeml.export.coreml.sys") as mock_sys,
            patch.dict("sys.modules", {"coremltools": mock_ct, "torch": mock_torch}),
        ):
            mock_sys.platform = "darwin"
            exporter = CoreMLExporter()
            with pytest.raises(ExportError, match="Cannot export"):
                exporter.export(model_dir, output)

    def test_export_success_flow(self, tmp_path: Path) -> None:
        """Verify the full export flow with mocked coremltools and torch."""
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        output = tmp_path / "output" / "model.mlpackage"

        mock_ct = MagicMock()
        mock_ct.precision.FLOAT16 = "FLOAT16"
        mock_ct.precision.FLOAT32 = "FLOAT32"
        mock_ct.TensorType.return_value = "tensor_type"
        mock_mlmodel = MagicMock()
        mock_ct.convert.return_value = mock_mlmodel

        mock_torch = MagicMock()
        mock_torch.no_grad.return_value.__enter__ = MagicMock()
        mock_torch.no_grad.return_value.__exit__ = MagicMock()
        mock_torch.jit.trace.return_value = MagicMock()

        mock_config = MagicMock()
        mock_config.model_type = "bert"
        mock_config.max_position_embeddings = 512

        mock_model = MagicMock()
        mock_model.eval.return_value = None

        mock_dummy = MagicMock()
        mock_dummy.shape = (1, 128)
        mock_torch.randint.return_value = mock_dummy

        with (
            patch("forgeml.export.coreml.sys") as mock_sys,
            patch.dict(
                "sys.modules",
                {
                    "coremltools": mock_ct,
                    "torch": mock_torch,
                    "transformers": MagicMock(
                        AutoConfig=MagicMock(from_pretrained=MagicMock(return_value=mock_config)),
                        AutoModel=MagicMock(from_pretrained=MagicMock(return_value=mock_model)),
                    ),
                },
            ),
        ):
            mock_sys.platform = "darwin"
            exporter = CoreMLExporter()
            result = exporter.export(model_dir, output, precision="float16")

        assert result is not None
        mock_ct.convert.assert_called_once()
        mock_mlmodel.save.assert_called_once()


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------


class TestCoreMLCLI:
    """Test the forge convert coreml CLI command."""

    def test_convert_coreml_command_exists(self) -> None:
        from forgeml.cli.convert import convert_app

        command_names = [cmd.name for cmd in convert_app.registered_commands]
        assert "coreml" in command_names

    def test_convert_coreml_nonexistent_model(self) -> None:
        from typer.testing import CliRunner

        from forgeml.cli.convert import convert_app

        runner = CliRunner()
        result = runner.invoke(convert_app, ["coreml", "--model", "/nonexistent/path"])
        assert result.exit_code != 0

    def test_convert_coreml_invalid_precision(self, tmp_path: Path) -> None:
        from typer.testing import CliRunner

        from forgeml.cli.convert import convert_app

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")

        runner = CliRunner()
        result = runner.invoke(
            convert_app,
            ["coreml", "--model", str(model_dir), "--precision", "int8"],
        )
        assert result.exit_code != 0
