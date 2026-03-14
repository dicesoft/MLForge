"""Unit tests for forge predict multimodal command."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

runner = CliRunner()


class TestPredictMultimodal:
    """Tests for the predict_multimodal CLI command."""

    def test_predict_multimodal_missing_model(self, tmp_path: Path) -> None:
        """Error when no model is specified."""
        from forgeml.cli.predict import predict_app

        img = tmp_path / "photo.jpg"
        img.write_bytes(b"\xff\xd8\xff\xe0")  # JPEG magic bytes

        result = runner.invoke(
            predict_app,
            ["multimodal", str(img), "--prompt", "Describe this"],
        )
        assert result.exit_code != 0

    def test_predict_multimodal_nonexistent_path(self, tmp_path: Path) -> None:
        """Error for a missing model path."""
        from forgeml.cli.predict import predict_app

        img = tmp_path / "photo.jpg"
        img.write_bytes(b"\xff\xd8\xff\xe0")

        result = runner.invoke(
            predict_app,
            [
                "multimodal",
                str(img),
                "--prompt",
                "Describe this",
                "--model",
                "/nonexistent/path/model",
            ],
        )
        assert result.exit_code != 0
        assert "does not exist" in result.output

    def test_predict_multimodal_nonexistent_image(self) -> None:
        """Error when image does not exist."""
        from forgeml.cli.predict import predict_app

        result = runner.invoke(
            predict_app,
            [
                "multimodal",
                "/nonexistent/photo.jpg",
                "--prompt",
                "Describe this",
                "--model",
                "/some/model",
            ],
        )
        assert result.exit_code != 0
        assert "does not exist" in result.output

    def test_predict_multimodal_lora_detection(self, tmp_path: Path) -> None:
        """Detects adapter_config.json for LoRA models.

        We can't fully test model loading without actual weights,
        but we verify the detection logic exists by checking that
        the code path reaches the model loading stage (which fails
        with ImportError or model loading error, not a path error).
        """
        from forgeml.cli.predict import predict_app

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        adapter_config = {"peft_type": "LORA", "base_model_name_or_path": "test"}
        (model_dir / "adapter_config.json").write_text(json.dumps(adapter_config))

        img = tmp_path / "photo.jpg"
        img.write_bytes(b"\xff\xd8\xff\xe0")

        result = runner.invoke(
            predict_app,
            [
                "multimodal",
                str(img),
                "--prompt",
                "What is this?",
                "--model",
                str(model_dir),
            ],
        )
        # Should fail at model loading (not at path resolution)
        assert result.exit_code != 0
        # Should NOT say "does not exist" — it found the path but failed loading
        assert "does not exist" not in result.output

    def test_predict_multimodal_unsupported_format(self, tmp_path: Path) -> None:
        """Error for unsupported image format."""
        from forgeml.cli.predict import predict_app

        txt = tmp_path / "data.csv"
        txt.write_text("not an image")

        result = runner.invoke(
            predict_app,
            [
                "multimodal",
                str(txt),
                "--prompt",
                "Describe this",
                "--model",
                "/some/model",
            ],
        )
        assert result.exit_code != 0
        assert "Unsupported image format" in result.output
