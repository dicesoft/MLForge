"""Unit tests for ForgeML CLI (Stage 3)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from forgeml.cli import app

runner = CliRunner()


# ---------------------------------------------------------------------------
# Root app
# ---------------------------------------------------------------------------


class TestRootApp:
    """Tests for the root CLI app."""

    def test_help(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "ForgeML" in result.output

    def test_no_args_shows_help(self) -> None:
        result = runner.invoke(app, [])
        # Typer exits with code 0 or 2 for no-args-is-help depending on version
        assert result.exit_code in (0, 2)
        assert "Usage" in result.output or "forge" in result.output

    def test_version(self) -> None:
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert "forgeml" in result.output

    def test_version_short(self) -> None:
        result = runner.invoke(app, ["-V"])
        assert result.exit_code == 0
        assert "forgeml" in result.output

    def test_verbose_flag(self) -> None:
        result = runner.invoke(app, ["-v", "--help"])
        assert result.exit_code == 0

    def test_quiet_flag(self) -> None:
        result = runner.invoke(app, ["--quiet", "--help"])
        assert result.exit_code == 0

    def test_no_color_flag(self) -> None:
        result = runner.invoke(app, ["--no-color", "--help"])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# Sub-command help
# ---------------------------------------------------------------------------


class TestSubcommandHelp:
    """Test --help on all sub-commands."""

    def test_train_help(self) -> None:
        result = runner.invoke(app, ["train", "--help"])
        assert result.exit_code == 0
        assert "train" in result.output.lower() or "Train" in result.output

    def test_hardware_help(self) -> None:
        result = runner.invoke(app, ["hardware", "--help"])
        assert result.exit_code == 0
        assert "hardware" in result.output.lower() or "Hardware" in result.output

    def test_init_help(self) -> None:
        result = runner.invoke(app, ["init", "--help"])
        assert result.exit_code == 0
        assert "init" in result.output.lower() or "Init" in result.output

    def test_convert_help(self) -> None:
        result = runner.invoke(app, ["convert", "--help"])
        assert result.exit_code == 0

    def test_serve_help(self) -> None:
        result = runner.invoke(app, ["serve", "--help"])
        assert result.exit_code == 0

    def test_train_llm_help(self) -> None:
        result = runner.invoke(app, ["train", "llm", "--help"])
        assert result.exit_code == 0
        assert "config" in result.output.lower()


# ---------------------------------------------------------------------------
# forge init
# ---------------------------------------------------------------------------


class TestInitCommand:
    """Tests for the forge init command."""

    def test_init_no_interactive(self, tmp_path: Path) -> None:
        project = tmp_path / "test-project"
        result = runner.invoke(app, ["init", str(project), "--no-interactive"])
        assert result.exit_code == 0
        assert project.exists()
        assert (project / "forge.yaml").exists()
        assert (project / ".gitignore").exists()
        assert (project / "data").is_dir()

    def test_init_with_template_chat(self, tmp_path: Path) -> None:
        project = tmp_path / "chat-project"
        result = runner.invoke(
            app, ["init", str(project), "--template", "text/chat", "--no-interactive"]
        )
        assert result.exit_code == 0
        config = (project / "forge.yaml").read_text()
        assert "text/chat" in config

    def test_init_with_template_instruction(self, tmp_path: Path) -> None:
        project = tmp_path / "inst-project"
        result = runner.invoke(
            app,
            ["init", str(project), "--template", "text/instruction", "--no-interactive"],
        )
        assert result.exit_code == 0
        config = (project / "forge.yaml").read_text()
        assert "text/instruction" in config

    def test_init_with_template_dpo(self, tmp_path: Path) -> None:
        project = tmp_path / "dpo-project"
        result = runner.invoke(
            app, ["init", str(project), "--template", "text/dpo", "--no-interactive"]
        )
        assert result.exit_code == 0
        config = (project / "forge.yaml").read_text()
        assert "text/dpo" in config

    def test_init_invalid_template(self, tmp_path: Path) -> None:
        project = tmp_path / "bad-project"
        result = runner.invoke(
            app, ["init", str(project), "--template", "invalid/type", "--no-interactive"]
        )
        assert result.exit_code != 0

    def test_init_directory_already_exists(self, tmp_path: Path) -> None:
        project = tmp_path / "existing"
        project.mkdir()
        result = runner.invoke(app, ["init", str(project), "--no-interactive"])
        assert result.exit_code != 0

    def test_init_gitignore_content(self, tmp_path: Path) -> None:
        project = tmp_path / "gi-project"
        runner.invoke(app, ["init", str(project), "--no-interactive"])
        gitignore = (project / ".gitignore").read_text()
        assert ".forgeml/" in gitignore
        assert "__pycache__/" in gitignore
        assert "*.gguf" in gitignore

    def test_init_config_is_valid_yaml(self, tmp_path: Path) -> None:
        import yaml

        project = tmp_path / "yaml-project"
        runner.invoke(app, ["init", str(project), "--no-interactive"])
        config_text = (project / "forge.yaml").read_text()
        config = yaml.safe_load(config_text)
        assert isinstance(config, dict)
        assert "task" in config
        assert "model" in config

    def test_init_shows_next_steps(self, tmp_path: Path) -> None:
        project = tmp_path / "steps-project"
        result = runner.invoke(app, ["init", str(project), "--no-interactive"])
        assert "Next steps" in result.output


# ---------------------------------------------------------------------------
# forge train llm
# ---------------------------------------------------------------------------


class TestTrainLlmCommand:
    """Tests for the forge train llm command."""

    def test_missing_config(self) -> None:
        result = runner.invoke(app, ["train", "llm", "--config", "nonexistent.yaml"])
        assert result.exit_code != 0

    def test_invalid_yaml(self, tmp_path: Path) -> None:
        config = tmp_path / "bad.yaml"
        config.write_text("{{invalid yaml", encoding="utf-8")
        result = runner.invoke(app, ["train", "llm", "--config", str(config)])
        assert result.exit_code != 0

    def test_valid_config_shows_summary(self, tmp_path: Path) -> None:
        """A valid config loads and shows training summary, even if backend fails."""
        config = tmp_path / "forge.yaml"
        config.write_text(
            "task:\n  type: text/chat\nmodel:\n  name: my-llm\n"
            "dataset:\n  path: ./data.jsonl\n"
            "training:\n  epochs: 3\n  batch_size: 4\n  learning_rate: 0.0002\n",
            encoding="utf-8",
        )
        result = runner.invoke(app, ["train", "llm", "--config", str(config)])
        # The config should load and show summary (model name visible)
        # even if it eventually exits due to backend not being available
        assert "my-llm" in result.output or "Training Summary" in result.output


# ---------------------------------------------------------------------------
# Phase 2a CLI help tests (Task #40)
# ---------------------------------------------------------------------------


class TestPhase2CLIHelp:
    """Tests for new Phase 2a CLI command help output.

    These tests must NOT import heavy packages (torch, transformers, etc).
    They only test that CLI help text is produced correctly.
    """

    def test_eval_help(self) -> None:
        result = runner.invoke(app, ["eval", "--help"])
        assert result.exit_code == 0
        assert "eval" in result.output.lower() or "Evaluate" in result.output

    def test_eval_llm_help(self) -> None:
        result = runner.invoke(app, ["eval", "llm", "--help"])
        assert result.exit_code == 0
        assert "--model" in result.output
        assert "--tasks" in result.output

    def test_eval_gguf_perplexity_help(self) -> None:
        result = runner.invoke(app, ["eval", "gguf-perplexity", "--help"])
        assert result.exit_code == 0
        assert "--model" in result.output

    def test_eval_gguf_compare_help(self) -> None:
        result = runner.invoke(app, ["eval", "gguf-compare", "--help"])
        assert result.exit_code == 0
        assert "--models" in result.output

    def test_eval_gguf_benchmark_help(self) -> None:
        result = runner.invoke(app, ["eval", "gguf-benchmark", "--help"])
        assert result.exit_code == 0
        assert "--model" in result.output

    def test_publish_help(self) -> None:
        result = runner.invoke(app, ["publish", "--help"])
        assert result.exit_code == 0
        assert "publish" in result.output.lower() or "Publish" in result.output

    def test_publish_hf_help(self) -> None:
        result = runner.invoke(app, ["publish", "hf", "--help"])
        assert result.exit_code == 0
        assert "--model" in result.output
        assert "--repo-id" in result.output

    def test_convert_onnx_help(self) -> None:
        result = runner.invoke(app, ["convert", "onnx", "--help"])
        assert result.exit_code == 0
        assert "--model" in result.output
        assert "ONNX" in result.output or "onnx" in result.output.lower()


# ---------------------------------------------------------------------------
# Phase 2b Vision CLI help tests (Task #61)
# ---------------------------------------------------------------------------


class TestPhase2bVisionCLIHelp:
    """Tests for Phase 2b vision CLI command help output.

    These tests must NOT import heavy packages (torch, transformers, etc).
    They only test that CLI help text is produced correctly.
    """

    def test_train_vision_help(self) -> None:
        result = runner.invoke(app, ["train", "vision", "--help"])
        assert result.exit_code == 0
        assert "--config" in result.output

    def test_train_vision_help_shows_subcommand(self) -> None:
        result = runner.invoke(app, ["train", "--help"])
        assert result.exit_code == 0
        assert "vision" in result.output.lower()
