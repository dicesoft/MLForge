"""Unit tests for forge config interactive editor command."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from forgeml.cli import app

runner = CliRunner()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_VALID_CONFIG = {
    "task": {"type": "text/chat"},
    "backend": "auto",
    "model": {"name": "unsloth/Llama-3.2-3B"},
    "training": {
        "epochs": 3,
        "batch_size": 4,
        "learning_rate": 2e-4,
        "max_seq_length": 2048,
        "gradient_accumulation_steps": 4,
        "warmup_steps": 10,
        "weight_decay": 0.01,
        "lr_scheduler": "cosine",
        "seed": 42,
    },
    "dataset": {
        "name": "philschmid/dolly-15k-oai-style",
        "split": "train",
    },
    "output": {
        "dir": "./output",
        "save_steps": 100,
        "save_total_limit": 3,
    },
    "monitoring": {
        "tensorboard": True,
        "log_steps": 10,
    },
}


@pytest.fixture()
def config_file(tmp_path: Path) -> Path:
    """Create a temporary forge.yaml with valid config."""
    path = tmp_path / "forge.yaml"
    path.write_text(
        yaml.dump(_VALID_CONFIG, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )
    return path


@pytest.fixture()
def minimal_config_file(tmp_path: Path) -> Path:
    """Create a minimal config with only required fields."""
    data = {
        "task": {"type": "text/chat"},
        "model": {"name": "test-model"},
    }
    path = tmp_path / "forge.yaml"
    path.write_text(
        yaml.dump(data, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# CLI help + missing file
# ---------------------------------------------------------------------------


class TestConfigHelp:
    """Test the config command help and error handling."""

    def test_config_help(self) -> None:
        result = runner.invoke(app, ["config", "--help"])
        assert result.exit_code == 0
        assert "config" in result.output.lower() or "Config" in result.output

    def test_config_missing_file(self, tmp_path: Path) -> None:
        """Missing config file should show an error."""
        missing = tmp_path / "nonexistent.yaml"
        result = runner.invoke(app, ["config", "--config", str(missing)])
        assert result.exit_code == 2
        assert "not found" in result.output.lower() or "Config file" in result.output

    def test_config_invalid_section(self, config_file: Path) -> None:
        """Invalid --section value should show an error."""
        result = runner.invoke(
            app, ["config", "--config", str(config_file), "--section", "nonexistent"]
        )
        assert result.exit_code == 2
        assert "Unknown section" in result.output or "unknown" in result.output.lower()


# ---------------------------------------------------------------------------
# Summary display
# ---------------------------------------------------------------------------


class TestShowSummary:
    """Test the config summary panel rendering."""

    def test_show_summary_renders(self, capsys: pytest.CaptureFixture[str]) -> None:
        """_show_summary should render without errors."""
        from forgeml.cli.config_cmd import _show_summary

        _show_summary(_VALID_CONFIG)
        # No assertion on exact output — just verify it doesn't raise

    def test_show_summary_empty_data(self, capsys: pytest.CaptureFixture[str]) -> None:
        """_show_summary should handle empty/minimal data gracefully."""
        from forgeml.cli.config_cmd import _show_summary

        _show_summary({})

    def test_show_summary_with_lora(self, capsys: pytest.CaptureFixture[str]) -> None:
        """_show_summary should display LoRA rank when enabled."""
        from forgeml.cli.config_cmd import _show_summary

        data = dict(_VALID_CONFIG)
        data["lora"] = {"enabled": True, "rank": 16}
        _show_summary(data)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidateConfig:
    """Test config validation."""

    def test_validate_config_valid(self) -> None:
        """Valid config should return no errors."""
        from forgeml.cli.config_cmd import _validate_config

        errors = _validate_config(_VALID_CONFIG)
        assert errors == []

    def test_validate_config_missing_task(self) -> None:
        """Missing task section should produce validation errors."""
        from forgeml.cli.config_cmd import _validate_config

        data = dict(_VALID_CONFIG)
        del data["task"]
        errors = _validate_config(data)
        assert len(errors) > 0

    def test_validate_config_invalid_task_type(self) -> None:
        """Invalid task type format should produce errors."""
        from forgeml.cli.config_cmd import _validate_config

        data = dict(_VALID_CONFIG)
        data["task"] = {"type": "invalid_no_slash"}
        errors = _validate_config(data)
        assert len(errors) > 0

    def test_validate_config_missing_model(self) -> None:
        """Missing model section should produce errors."""
        from forgeml.cli.config_cmd import _validate_config

        data = dict(_VALID_CONFIG)
        del data["model"]
        errors = _validate_config(data)
        assert len(errors) > 0


# ---------------------------------------------------------------------------
# Save and reload roundtrip
# ---------------------------------------------------------------------------


class TestSaveConfig:
    """Test config save and roundtrip."""

    def test_save_config_roundtrip(self, tmp_path: Path) -> None:
        """Saved config should reload to the same data (modulo path resolution)."""
        from forgeml.cli.config_cmd import _save_config

        path = tmp_path / "roundtrip.yaml"
        _save_config(_VALID_CONFIG, path)

        assert path.exists()
        reloaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(reloaded, dict)

        # Core fields should survive the roundtrip
        assert reloaded["task"] == _VALID_CONFIG["task"]
        assert reloaded["model"] == _VALID_CONFIG["model"]
        assert reloaded["backend"] == _VALID_CONFIG["backend"]
        assert reloaded["training"]["epochs"] == _VALID_CONFIG["training"]["epochs"]
        assert reloaded["training"]["batch_size"] == _VALID_CONFIG["training"]["batch_size"]
        assert reloaded["dataset"]["name"] == _VALID_CONFIG["dataset"]["name"]

    def test_save_config_removes_none(self, tmp_path: Path) -> None:
        """None values should be stripped from saved output."""
        from forgeml.cli.config_cmd import _save_config

        data = dict(_VALID_CONFIG)
        data["evaluation"] = None
        data["export"] = None

        path = tmp_path / "no_none.yaml"
        _save_config(data, path)

        reloaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert "evaluation" not in reloaded
        assert "export" not in reloaded

    def test_save_config_strips_none_fields(self, tmp_path: Path) -> None:
        """None-valued fields inside sections should be stripped."""
        from forgeml.cli.config_cmd import _save_config

        data = dict(_VALID_CONFIG)
        data["model"] = {"name": "test-model", "quantization": None, "dtype": None}

        path = tmp_path / "stripped.yaml"
        _save_config(data, path)

        reloaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert reloaded["model"] == {"name": "test-model"}

    def test_save_config_sort_keys_false(self, tmp_path: Path) -> None:
        """Saved config should not alphabetically sort keys."""
        from forgeml.cli.config_cmd import _save_config

        path = tmp_path / "order.yaml"
        _save_config(_VALID_CONFIG, path)

        text = path.read_text(encoding="utf-8")
        # 'task' should appear before 'backend' (preserving insertion order)
        task_pos = text.find("task:")
        backend_pos = text.find("backend:")
        assert task_pos < backend_pos


# ---------------------------------------------------------------------------
# Section menu builder
# ---------------------------------------------------------------------------


class TestBuildSectionMenu:
    """Test section menu building."""

    def test_build_section_menu_core_sections(self) -> None:
        """Core sections should always appear in the menu."""
        from forgeml.cli.config_cmd import _build_section_menu

        items = _build_section_menu(_VALID_CONFIG, "text/chat")
        section_keys = [k for k, _ in items if k is not None]

        for core in ("task", "model", "training", "dataset", "output", "monitoring"):
            assert core in section_keys, f"Core section '{core}' missing from menu"

    def test_build_section_menu_has_save_discard(self) -> None:
        """Menu should end with save and discard actions."""
        from forgeml.cli.config_cmd import _build_section_menu

        items = _build_section_menu(_VALID_CONFIG, "text/chat")
        keys = [k for k, _ in items]
        assert "__save__" in keys
        assert "__discard__" in keys

    def test_build_section_menu_lora_for_text(self) -> None:
        """LoRA section should appear for text tasks."""
        from forgeml.cli.config_cmd import _build_section_menu

        items = _build_section_menu(_VALID_CONFIG, "text/chat")
        keys = [k for k, _ in items if k is not None]
        assert "lora" in keys

    def test_build_section_menu_tabular_for_tabular(self) -> None:
        """Tabular section should appear for tabular tasks."""
        from forgeml.cli.config_cmd import _build_section_menu

        data = dict(_VALID_CONFIG)
        data["task"] = {"type": "tabular/classification"}
        items = _build_section_menu(data, "tabular/classification")
        keys = [k for k, _ in items if k is not None]
        assert "tabular" in keys

    def test_build_section_menu_audio_for_audio(self) -> None:
        """Audio section should appear for audio tasks."""
        from forgeml.cli.config_cmd import _build_section_menu

        data = dict(_VALID_CONFIG)
        data["task"] = {"type": "audio/asr"}
        items = _build_section_menu(data, "audio/asr")
        keys = [k for k, _ in items if k is not None]
        assert "audio" in keys

    def test_build_section_menu_optional_add(self) -> None:
        """Optional sections not in data should show as '+ Add ...'."""
        from forgeml.cli.config_cmd import _build_section_menu

        items = _build_section_menu(_VALID_CONFIG, "text/chat")
        labels = [label for _, label in items]
        add_labels = [lbl for lbl in labels if "+ Add" in lbl]
        assert len(add_labels) > 0, "Expected at least one '+ Add ...' entry"


# ---------------------------------------------------------------------------
# Field metadata
# ---------------------------------------------------------------------------


class TestFieldChoices:
    """Test that field choices metadata is correct."""

    def test_task_type_choices_use_valid_templates(self) -> None:
        """Task type editing should use VALID_TEMPLATES from init_cmd."""
        # task/type is handled as a special case in _edit_field,
        # not in _FIELD_CHOICES. Verify the special path exists.
        from forgeml.cli.config_cmd import _SECTION_FIELDS

        task_fields = _SECTION_FIELDS.get("task", [])
        field_names = [f[0] for f in task_fields]
        assert "type" in field_names

    def test_training_method_choices(self) -> None:
        """Training method should have the expected choices."""
        from forgeml.cli.config_cmd import _FIELD_CHOICES

        choices = _FIELD_CHOICES.get(("training", "method"))
        assert choices is not None
        assert "auto" in choices
        assert "sft" in choices
        assert "dpo" in choices

    def test_export_format_choices(self) -> None:
        """Export format should have onnx, coreml, tflite."""
        from forgeml.cli.config_cmd import _FIELD_CHOICES

        choices = _FIELD_CHOICES.get(("export", "format"))
        assert choices is not None
        assert "onnx" in choices
        assert "coreml" in choices
        assert "tflite" in choices


# ---------------------------------------------------------------------------
# Section preview
# ---------------------------------------------------------------------------


class TestSectionPreview:
    """Test section preview string generation."""

    def test_task_preview(self) -> None:
        from forgeml.cli.config_cmd import _section_preview

        preview = _section_preview(_VALID_CONFIG, "task")
        assert "text/chat" in preview

    def test_model_preview(self) -> None:
        from forgeml.cli.config_cmd import _section_preview

        preview = _section_preview(_VALID_CONFIG, "model")
        assert "Llama" in preview

    def test_dataset_preview(self) -> None:
        from forgeml.cli.config_cmd import _section_preview

        preview = _section_preview(_VALID_CONFIG, "dataset")
        assert "dolly" in preview

    def test_training_preview(self) -> None:
        from forgeml.cli.config_cmd import _section_preview

        preview = _section_preview(_VALID_CONFIG, "training")
        assert "field" in preview  # "(N fields set)"


# ---------------------------------------------------------------------------
# ESC-to-go-back navigation
# ---------------------------------------------------------------------------


class TestEscapeBack:
    """Test ESC-to-go-back navigation."""

    def test_escape_back_is_unique_sentinel(self) -> None:
        from forgeml.cli.config_cmd import _ESCAPE_BACK
        assert _ESCAPE_BACK is not None
        assert _ESCAPE_BACK is not False
        assert _ESCAPE_BACK != 0

    def test_edit_choice_field_returns_escape_back_on_none(self) -> None:
        from unittest.mock import patch
        from forgeml.cli.config_cmd import _ESCAPE_BACK, _edit_choice_field
        with patch("beaupy.select", return_value=None):
            result = _edit_choice_field("test", "current", ["a", "b"], "desc")
        assert result is _ESCAPE_BACK

    def test_edit_choice_field_returns_value_on_selection(self) -> None:
        from unittest.mock import patch
        from forgeml.cli.config_cmd import _ESCAPE_BACK, _edit_choice_field
        with patch("beaupy.select", return_value=1):
            result = _edit_choice_field("test", "a", ["a", "b", "c"], "desc")
        assert result == "b"
        assert result is not _ESCAPE_BACK

    def test_edit_list_field_returns_escape_back_on_esc(self) -> None:
        from unittest.mock import patch
        from forgeml.cli.config_cmd import _ESCAPE_BACK, _edit_list_field
        with patch("beaupy.select", return_value=None):
            result = _edit_list_field("test", ["a", "b"], "desc")
        assert result is _ESCAPE_BACK


# ---------------------------------------------------------------------------
# New fields and choices
# ---------------------------------------------------------------------------


class TestNewFields:
    """Test that new fields and choices are present."""

    def test_model_has_classifier_dropout(self) -> None:
        from forgeml.cli.config_cmd import _SECTION_FIELDS
        field_names = [f[0] for f in _SECTION_FIELDS["model"]]
        assert "classifier_dropout" in field_names

    def test_model_has_vae(self) -> None:
        from forgeml.cli.config_cmd import _SECTION_FIELDS
        field_names = [f[0] for f in _SECTION_FIELDS["model"]]
        assert "vae" in field_names

    def test_model_has_freeze_vision(self) -> None:
        from forgeml.cli.config_cmd import _SECTION_FIELDS
        field_names = [f[0] for f in _SECTION_FIELDS["model"]]
        assert "freeze_vision" in field_names

    def test_training_has_beta(self) -> None:
        from forgeml.cli.config_cmd import _SECTION_FIELDS
        field_names = [f[0] for f in _SECTION_FIELDS["training"]]
        assert "beta" in field_names

    def test_training_has_mixed_precision(self) -> None:
        from forgeml.cli.config_cmd import _SECTION_FIELDS
        field_names = [f[0] for f in _SECTION_FIELDS["training"]]
        assert "mixed_precision" in field_names

    def test_training_has_max_target_length(self) -> None:
        from forgeml.cli.config_cmd import _SECTION_FIELDS
        field_names = [f[0] for f in _SECTION_FIELDS["training"]]
        assert "max_target_length" in field_names

    def test_dataset_has_trust_remote_code(self) -> None:
        from forgeml.cli.config_cmd import _SECTION_FIELDS
        field_names = [f[0] for f in _SECTION_FIELDS["dataset"]]
        assert "trust_remote_code" in field_names

    def test_dataset_has_test_split(self) -> None:
        from forgeml.cli.config_cmd import _SECTION_FIELDS
        field_names = [f[0] for f in _SECTION_FIELDS["dataset"]]
        assert "test_split" in field_names

    def test_field_choices_llamacpp_convert_type(self) -> None:
        from forgeml.cli.config_cmd import _FIELD_CHOICES
        choices = _FIELD_CHOICES.get(("llamacpp", "convert_type"))
        assert choices is not None
        assert "f16" in choices

    def test_field_choices_llamacpp_quant_type(self) -> None:
        from forgeml.cli.config_cmd import _FIELD_CHOICES
        choices = _FIELD_CHOICES.get(("llamacpp", "quant_type"))
        assert choices is not None
        assert "q4_k_m" in choices
        assert len(choices) >= 10

    def test_field_choices_mixed_precision(self) -> None:
        from forgeml.cli.config_cmd import _FIELD_CHOICES
        choices = _FIELD_CHOICES.get(("training", "mixed_precision"))
        assert choices is not None
        assert "fp16" in choices
        assert "bf16" in choices

    def test_field_choices_dataset_format(self) -> None:
        from forgeml.cli.config_cmd import _FIELD_CHOICES
        choices = _FIELD_CHOICES.get(("dataset", "format"))
        assert choices is not None
        assert "chatml" in choices
        assert "alpaca" in choices


# ---------------------------------------------------------------------------
# _format_field_value helper
# ---------------------------------------------------------------------------


class TestFormatFieldValue:
    """Test _format_field_value helper."""

    def test_none_value(self) -> None:
        from forgeml.cli.config_cmd import _format_field_value
        assert _format_field_value(None) == "(not set)"

    def test_string_value(self) -> None:
        from forgeml.cli.config_cmd import _format_field_value
        assert _format_field_value("hello") == "hello"

    def test_int_value(self) -> None:
        from forgeml.cli.config_cmd import _format_field_value
        assert _format_field_value(42) == "42"

    def test_bool_true(self) -> None:
        from forgeml.cli.config_cmd import _format_field_value
        assert _format_field_value(True) == "yes"

    def test_bool_false(self) -> None:
        from forgeml.cli.config_cmd import _format_field_value
        assert _format_field_value(False) == "no"

    def test_list_value(self) -> None:
        from forgeml.cli.config_cmd import _format_field_value
        assert _format_field_value(["a", "b", "c"]) == "a, b, c"

    def test_long_string_truncated(self) -> None:
        from forgeml.cli.config_cmd import _format_field_value
        result = _format_field_value("a" * 50, max_len=30)
        assert len(result) == 30
        assert result.endswith("...")

    def test_long_list_truncated(self) -> None:
        from forgeml.cli.config_cmd import _format_field_value
        result = _format_field_value(["item1", "item2", "item3", "item4", "item5"], max_len=20)
        assert result.endswith("...")


# ---------------------------------------------------------------------------
# Optuna metric presets
# ---------------------------------------------------------------------------


class TestOptunaMetricPresets:
    """Test optuna metric presets with (custom) option."""

    def test_optuna_metric_choices_exist(self) -> None:
        from forgeml.cli.config_cmd import _FIELD_CHOICES
        choices = _FIELD_CHOICES.get(("optuna", "metric"))
        assert choices is not None
        assert "eval_loss" in choices
        assert "(custom)" in choices

    def test_optuna_metric_custom_option(self) -> None:
        """Selecting (custom) should prompt for custom string."""
        from unittest.mock import patch
        from forgeml.cli.config_cmd import _edit_choice_field

        # Simulate selecting the (custom) option (last item index)
        choices = ["eval_loss", "eval_accuracy", "eval_f1", "accuracy", "f1", "rmse", "(custom)"]
        custom_idx = choices.index("(custom)")

        with patch("beaupy.select", return_value=custom_idx), \
             patch("typer.prompt", return_value="my_custom_metric"):
            result = _edit_choice_field("metric", None, choices, "Optimization metric")
        assert result == "my_custom_metric"

    def test_optuna_metric_custom_empty_returns_escape(self) -> None:
        """Empty custom input should return _ESCAPE_BACK."""
        from unittest.mock import patch
        from forgeml.cli.config_cmd import _ESCAPE_BACK, _edit_choice_field

        choices = ["eval_loss", "(custom)"]
        custom_idx = 1

        with patch("beaupy.select", return_value=custom_idx), \
             patch("typer.prompt", return_value=""):
            result = _edit_choice_field("metric", None, choices, "Optimization metric")
        assert result is _ESCAPE_BACK


# ---------------------------------------------------------------------------
# Evaluation task presets
# ---------------------------------------------------------------------------


class TestEvalTaskPresets:
    """Test evaluation task presets."""

    def test_eval_task_presets_exist(self) -> None:
        from forgeml.cli.config_cmd import _EVAL_TASK_PRESETS
        assert len(_EVAL_TASK_PRESETS) >= 5
        assert "arc_challenge" in _EVAL_TASK_PRESETS
        assert "hellaswag" in _EVAL_TASK_PRESETS
        assert "mmlu" in _EVAL_TASK_PRESETS


# ---------------------------------------------------------------------------
# Optuna search_space editor
# ---------------------------------------------------------------------------


class TestOptunaSearchSpace:
    """Test optuna search_space field and editor."""

    def test_optuna_section_has_search_space_field(self) -> None:
        """search_space should be in _SECTION_FIELDS['optuna']."""
        from forgeml.cli.config_cmd import _SECTION_FIELDS

        field_names = [f[0] for f in _SECTION_FIELDS["optuna"]]
        assert "search_space" in field_names

    def test_optuna_metric_choices_include_ml_metrics(self) -> None:
        """Optuna metric choices should include ML-backend metrics."""
        from forgeml.cli.config_cmd import _FIELD_CHOICES

        choices = _FIELD_CHOICES[("optuna", "metric")]
        assert "val_accuracy" in choices
        assert "val_r2" in choices
        assert "val_f1" in choices
        assert "cv_accuracy_mean" in choices
        assert "cv_r2_mean" in choices
        assert "train_accuracy" in choices
        assert "train_r2" in choices

    def test_edit_search_space_add_float_param(self) -> None:
        """Adding a float param via the search_space editor."""
        from unittest.mock import patch, call
        from forgeml.cli.config_cmd import _edit_search_space, _SEARCH_SPACE_PARAMS

        lr_idx = _SEARCH_SPACE_PARAMS.index("learning_rate")

        # Sequence: select "Add parameter", pick "learning_rate", pick "float",
        # enter low/high/log, then select "Done"
        select_returns = iter([
            0,       # "Add parameter"
            lr_idx,  # "learning_rate"
            0,       # "float"
            2,       # "Done" (actions=[Add, Remove, Done])
        ])
        prompt_returns = iter([
            "0.0001",  # low
            "0.3",     # high
        ])

        with patch("beaupy.select", side_effect=lambda *a, **kw: next(select_returns)), \
             patch("typer.prompt", side_effect=lambda *a, **kw: next(prompt_returns)), \
             patch("typer.confirm", return_value=True):  # log=True
            result = _edit_search_space(None)

        assert isinstance(result, dict)
        assert "learning_rate" in result
        spec = result["learning_rate"]
        assert spec["type"] == "float"
        assert spec["low"] == 0.0001
        assert spec["high"] == 0.3
        assert spec.get("log") is True

    def test_edit_search_space_add_categorical_param(self) -> None:
        """Adding a categorical param via the search_space editor."""
        from unittest.mock import patch
        from forgeml.cli.config_cmd import _edit_search_space, _SEARCH_SPACE_PARAMS

        sched_idx = _SEARCH_SPACE_PARAMS.index("lr_scheduler")

        select_returns = iter([
            0,          # "Add parameter"
            sched_idx,  # "lr_scheduler"
            2,          # "categorical"
            2,          # "Done" (actions=[Add, Remove, Done])
        ])
        prompt_returns = iter([
            "cosine, linear, constant",  # choices
        ])

        with patch("beaupy.select", side_effect=lambda *a, **kw: next(select_returns)), \
             patch("typer.prompt", side_effect=lambda *a, **kw: next(prompt_returns)):
            result = _edit_search_space(None)

        assert isinstance(result, dict)
        assert "lr_scheduler" in result
        spec = result["lr_scheduler"]
        assert spec["type"] == "categorical"
        assert spec["choices"] == ["cosine", "linear", "constant"]

    def test_edit_search_space_remove_param(self) -> None:
        """Removing a param from the search_space editor."""
        from unittest.mock import patch
        from forgeml.cli.config_cmd import _edit_search_space

        existing = {
            "learning_rate": {"type": "float", "low": 0.001, "high": 0.1},
            "epochs": {"type": "int", "low": 1, "high": 10},
        }

        select_returns = iter([
            1,  # "Remove parameter" (actions=[Add, Remove, Done])
            0,  # pick first param ("learning_rate")
            2,  # "Done" (actions=[Add, Remove, Done], space still has "epochs")
        ])

        with patch("beaupy.select", side_effect=lambda *a, **kw: next(select_returns)):
            result = _edit_search_space(existing)

        assert isinstance(result, dict)
        assert "learning_rate" not in result
        assert "epochs" in result

    def test_edit_search_space_escape_returns_back(self) -> None:
        """ESC on the action menu should return _ESCAPE_BACK."""
        from unittest.mock import patch
        from forgeml.cli.config_cmd import _ESCAPE_BACK, _edit_search_space

        with patch("beaupy.select", return_value=None):
            result = _edit_search_space(None)
        assert result is _ESCAPE_BACK
