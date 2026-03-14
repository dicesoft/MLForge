"""Unit tests for forge predict llm command."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

runner = CliRunner()


class TestPredictLlm:
    """Tests for the predict_llm CLI command."""

    def test_predict_llm_missing_model(self) -> None:
        """Error when no model is specified."""
        from forgeml.cli.predict import predict_app

        result = runner.invoke(predict_app, ["llm", "--prompt", "hello"])
        assert result.exit_code != 0

    def test_predict_llm_nonexistent_path(self) -> None:
        """Error for a missing model path."""
        from forgeml.cli.predict import predict_app

        result = runner.invoke(
            predict_app,
            ["llm", "--prompt", "hello", "--model", "/nonexistent/path/model"],
        )
        assert result.exit_code != 0
        assert "does not exist" in result.output

    def test_predict_llm_gguf_rejected(self, tmp_path: Path) -> None:
        """GGUF files are rejected with guidance to use forge chat."""
        from forgeml.cli.predict import predict_app

        gguf = tmp_path / "model.gguf"
        gguf.write_text("fake")

        result = runner.invoke(
            predict_app,
            ["llm", "--prompt", "hello", "--model", str(gguf)],
        )
        assert result.exit_code != 0
        assert "forge chat" in result.output
