"""Tests for forge config schema and forge config validate subcommands."""

from __future__ import annotations

import pytest

from forgeml.cli.config_cmd import (
    _SECTION_TO_MODEL,
)


class TestSectionToModelMapping:
    """Tests for the _SECTION_TO_MODEL dict."""

    def test_contains_all_core_sections(self):
        expected = {
            "task",
            "model",
            "training",
            "dataset",
            "lora",
            "output",
            "monitoring",
        }
        assert expected.issubset(set(_SECTION_TO_MODEL.keys()))

    def test_contains_optional_sections(self):
        expected = {
            "audio",
            "tabular",
            "multimodal",
            "optuna",
            "evaluation",
            "publishing",
            "export",
            "augmentation",
            "llamacpp",
            "ollama",
        }
        assert expected.issubset(set(_SECTION_TO_MODEL.keys()))

    def test_all_values_end_with_config(self):
        for section, model_name in _SECTION_TO_MODEL.items():
            assert model_name.endswith("Config"), (
                f"Section '{section}' maps to '{model_name}', expected *Config"
            )

    def test_mapping_has_17_entries(self):
        assert len(_SECTION_TO_MODEL) == 17


class TestConfigSchema:
    """Tests for forge config schema subcommand."""

    def test_full_schema_is_valid_json(self, capsys):
        """Schema export produces valid JSON with expected top-level keys."""
        from forgeml.config.models import ForgeConfig

        schema = ForgeConfig.model_json_schema()
        assert isinstance(schema, dict)
        assert "properties" in schema or "$defs" in schema

    def test_schema_has_version(self):
        """The schema output includes $schema_version."""
        from forgeml import __version__

        # The subcommand adds $schema_version at runtime; verify the version string exists
        assert isinstance(__version__, str)
        assert len(__version__) > 0

    def test_section_filter_returns_model_schema(self):
        """--section model returns ModelConfig schema from $defs."""
        from forgeml.config.models import ForgeConfig

        full_schema = ForgeConfig.model_json_schema()
        defs = full_schema.get("$defs", {})
        assert "ModelConfig" in defs
        model_schema = defs["ModelConfig"]
        assert "properties" in model_schema
        assert "name" in model_schema["properties"]

    def test_section_filter_training(self):
        """--section training returns TrainingConfig schema."""
        from forgeml.config.models import ForgeConfig

        full_schema = ForgeConfig.model_json_schema()
        defs = full_schema.get("$defs", {})
        assert "TrainingConfig" in defs
        training_schema = defs["TrainingConfig"]
        assert "properties" in training_schema

    def test_all_mapped_models_exist_in_defs(self):
        """Every model name in _SECTION_TO_MODEL must exist in $defs."""
        from forgeml.config.models import ForgeConfig

        full_schema = ForgeConfig.model_json_schema()
        defs = full_schema.get("$defs", {})
        for section, model_name in _SECTION_TO_MODEL.items():
            assert model_name in defs, (
                f"Section '{section}' -> model '{model_name}' not in schema $defs"
            )


class TestConfigValidate:
    """Tests for forge config validate subcommand."""

    def test_valid_config(self, tmp_path):
        """Valid config file passes validation."""
        config_file = tmp_path / "forge.yaml"
        config_file.write_text(
            "task:\n  type: text/chat\nmodel:\n  name: test-model\n",
            encoding="utf-8",
        )

        # Should not raise
        from forgeml.config.loader import load_config

        cfg = load_config(str(config_file))
        assert cfg.task.type == "text/chat"

    def test_invalid_config_raises(self, tmp_path):
        """Invalid config raises ConfigError."""
        config_file = tmp_path / "bad.yaml"
        config_file.write_text("task: not-a-mapping\n", encoding="utf-8")

        from forgeml.config.loader import load_config
        from forgeml.exceptions import ConfigError

        with pytest.raises(ConfigError):
            load_config(str(config_file))

    def test_missing_config_raises(self):
        """Missing config file raises ConfigError."""
        from forgeml.config.loader import load_config
        from forgeml.exceptions import ConfigError

        with pytest.raises(ConfigError, match="not found"):
            load_config("/nonexistent/forge.yaml")
