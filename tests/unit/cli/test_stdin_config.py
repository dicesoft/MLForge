"""Tests for stdin config support (--config -)."""

from __future__ import annotations

from io import StringIO
from unittest.mock import patch

import pytest

from forgeml.config.loader import load_config
from forgeml.exceptions import ConfigError


class TestStdinConfig:
    """Tests for reading config from stdin."""

    def test_stdin_yaml(self):
        """YAML from stdin is parsed correctly."""
        yaml_content = "task:\n  type: text/chat\nmodel:\n  name: test-model\n"
        with patch("sys.stdin", StringIO(yaml_content)):
            cfg = load_config("-")

        assert cfg.task.type == "text/chat"
        assert cfg.model.name == "test-model"

    def test_stdin_json(self):
        """JSON from stdin is parsed correctly (yaml.safe_load handles JSON)."""
        import json

        json_content = json.dumps(
            {
                "task": {"type": "text/chat"},
                "model": {"name": "json-model"},
            }
        )
        with patch("sys.stdin", StringIO(json_content)):
            cfg = load_config("-")

        assert cfg.task.type == "text/chat"
        assert cfg.model.name == "json-model"

    def test_stdin_empty_raises(self):
        """Empty stdin raises ConfigError."""
        with patch("sys.stdin", StringIO("")):
            with pytest.raises(ConfigError, match="Empty input"):
                load_config("-")

    def test_stdin_whitespace_only_raises(self):
        """Whitespace-only stdin raises ConfigError."""
        with patch("sys.stdin", StringIO("   \n  \n  ")):
            with pytest.raises(ConfigError, match="Empty input"):
                load_config("-")

    def test_stdin_invalid_yaml_raises(self):
        """Invalid YAML from stdin raises ConfigError."""
        with patch("sys.stdin", StringIO("{{invalid: yaml: content}}")):
            with pytest.raises(ConfigError, match="Invalid YAML"):
                load_config("-")

    def test_stdin_sets_non_interactive(self):
        """Reading from stdin auto-enables non_interactive mode."""
        from forgeml.cli import callbacks

        callbacks.non_interactive = False

        yaml_content = "task:\n  type: text/chat\nmodel:\n  name: test-model\n"
        with patch("sys.stdin", StringIO(yaml_content)):
            load_config("-")

        assert callbacks.non_interactive is True

    def test_stdin_with_overrides(self):
        """Overrides are applied on top of stdin config."""
        yaml_content = (
            "task:\n  type: text/chat\nmodel:\n  name: original-model\ntraining:\n  epochs: 10\n"
        )
        with patch("sys.stdin", StringIO(yaml_content)):
            cfg = load_config("-", overrides={"training": {"epochs": 1}})

        assert cfg.training.epochs == 1

    def test_file_path_still_works(self, tmp_path):
        """Normal file paths still work after stdin support."""
        config_file = tmp_path / "forge.yaml"
        config_file.write_text(
            "task:\n  type: text/chat\nmodel:\n  name: file-model\n",
            encoding="utf-8",
        )
        cfg = load_config(str(config_file))
        assert cfg.model.name == "file-model"

    def test_stdin_not_a_dict_raises(self):
        """Non-mapping YAML from stdin raises ConfigError."""
        with patch("sys.stdin", StringIO("- item1\n- item2\n")):
            with pytest.raises(ConfigError, match="YAML mapping"):
                load_config("-")
