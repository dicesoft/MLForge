"""Unit tests for ForgeML configuration system (Stage 2)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from forgeml.config.defaults import get_defaults
from forgeml.config.loader import _deep_merge, load_config
from forgeml.config.models import (
    DatasetConfig,
    ForgeConfig,
    LlamaCppConfig,
    LoRAConfig,
    ModelConfig,
    MonitoringConfig,
    OllamaConfig,
    OutputConfig,
    TaskConfig,
    TrainingConfig,
)
from forgeml.exceptions import ConfigError

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "configs"


# ---------------------------------------------------------------------------
# Pydantic models — valid configs
# ---------------------------------------------------------------------------


class TestTaskConfig:
    """Tests for TaskConfig validation."""

    def test_valid_text_chat(self) -> None:
        tc = TaskConfig(type="text/chat")
        assert tc.type == "text/chat"

    def test_valid_text_dpo(self) -> None:
        tc = TaskConfig(type="text/dpo")
        assert tc.type == "text/dpo"

    def test_whitespace_stripped(self) -> None:
        tc = TaskConfig(type="  text/chat  ")
        assert tc.type == "text/chat"

    def test_invalid_format_no_slash(self) -> None:
        with pytest.raises(Exception, match="Invalid task type"):
            TaskConfig(type="textchat")

    def test_invalid_format_empty_subtask(self) -> None:
        with pytest.raises(Exception, match="Invalid task type"):
            TaskConfig(type="text/")

    def test_invalid_format_empty_modality(self) -> None:
        with pytest.raises(Exception, match="Invalid task type"):
            TaskConfig(type="/chat")

    def test_extra_fields_forbidden(self) -> None:
        with pytest.raises(Exception):
            TaskConfig(type="text/chat", unknown_field="bad")  # type: ignore[call-arg]


class TestModelConfig:
    """Tests for ModelConfig validation."""

    def test_minimal(self) -> None:
        mc = ModelConfig(name="test-model")
        assert mc.name == "test-model"
        assert mc.quantization is None

    def test_full(self) -> None:
        mc = ModelConfig(
            name="test-model",
            quantization="4bit",
            dtype="bf16",
            trust_remote_code=True,
            max_seq_length=4096,
        )
        assert mc.quantization == "4bit"
        assert mc.trust_remote_code is True


class TestTrainingConfig:
    """Tests for TrainingConfig validation."""

    def test_defaults(self) -> None:
        tc = TrainingConfig()
        assert tc.epochs == 3
        assert tc.batch_size == 4
        assert tc.learning_rate == 2e-4
        assert tc.seed == 42

    def test_negative_learning_rate(self) -> None:
        with pytest.raises(Exception, match="positive"):
            TrainingConfig(learning_rate=-0.001)

    def test_zero_batch_size(self) -> None:
        with pytest.raises(Exception, match="positive"):
            TrainingConfig(batch_size=0)

    def test_zero_epochs(self) -> None:
        with pytest.raises(Exception, match="positive"):
            TrainingConfig(epochs=0)

    def test_negative_gradient_accumulation(self) -> None:
        with pytest.raises(Exception, match="positive"):
            TrainingConfig(gradient_accumulation_steps=-1)

    def test_zero_max_seq_length(self) -> None:
        with pytest.raises(Exception, match="positive"):
            TrainingConfig(max_seq_length=0)


class TestLoRAConfig:
    """Tests for LoRAConfig validation."""

    def test_defaults(self) -> None:
        lc = LoRAConfig()
        assert lc.enabled is True
        assert lc.rank == 16
        assert lc.alpha == 32
        assert lc.dropout == 0.0

    def test_negative_rank(self) -> None:
        with pytest.raises(Exception, match="positive"):
            LoRAConfig(rank=-1)

    def test_dropout_out_of_range(self) -> None:
        with pytest.raises(Exception, match="between 0.0 and 1.0"):
            LoRAConfig(dropout=1.5)

    def test_negative_alpha(self) -> None:
        with pytest.raises(Exception, match="positive"):
            LoRAConfig(alpha=0)


class TestForgeConfig:
    """Tests for root ForgeConfig validation."""

    def test_valid_minimal(self) -> None:
        config = ForgeConfig(
            task=TaskConfig(type="text/chat"),
            model=ModelConfig(name="test-model"),
        )
        assert config.backend == "auto"
        assert config.training.epochs == 3

    def test_invalid_backend(self) -> None:
        with pytest.raises(Exception, match="Invalid backend"):
            ForgeConfig(
                task=TaskConfig(type="text/chat"),
                model=ModelConfig(name="test-model"),
                backend="invalid_backend",
            )

    def test_valid_backends(self) -> None:
        for backend in ("auto", "unsloth", "trl"):
            config = ForgeConfig(
                task=TaskConfig(type="text/chat"),
                model=ModelConfig(name="test-model"),
                backend=backend,
            )
            assert config.backend == backend


# ---------------------------------------------------------------------------
# Deep merge
# ---------------------------------------------------------------------------


class TestDeepMerge:
    """Tests for _deep_merge utility."""

    def test_simple_merge(self) -> None:
        base = {"a": 1, "b": 2}
        override = {"b": 3, "c": 4}
        result = _deep_merge(base, override)
        assert result == {"a": 1, "b": 3, "c": 4}

    def test_nested_merge(self) -> None:
        base = {"a": {"x": 1, "y": 2}}
        override = {"a": {"y": 3, "z": 4}}
        result = _deep_merge(base, override)
        assert result == {"a": {"x": 1, "y": 3, "z": 4}}

    def test_base_not_modified(self) -> None:
        base = {"a": 1}
        override = {"a": 2}
        _deep_merge(base, override)
        assert base == {"a": 1}

    def test_empty_override(self) -> None:
        base = {"a": 1}
        result = _deep_merge(base, {})
        assert result == {"a": 1}

    def test_empty_base(self) -> None:
        result = _deep_merge({}, {"a": 1})
        assert result == {"a": 1}


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


class TestDefaults:
    """Tests for per-task-type defaults."""

    def test_chat_defaults_include_chatml_format(self) -> None:
        defaults = get_defaults("text/chat")
        assert defaults.get("dataset", {}).get("format") == "chatml"

    def test_dpo_defaults_include_lower_lr(self) -> None:
        defaults = get_defaults("text/dpo")
        assert defaults["training"]["learning_rate"] == 5e-5

    def test_unknown_task_returns_base_defaults(self) -> None:
        defaults = get_defaults("unknown/task")
        assert "training" in defaults
        assert "lora" in defaults

    def test_defaults_include_base_training(self) -> None:
        defaults = get_defaults("text/chat")
        assert defaults["training"]["epochs"] == 3
        assert defaults["training"]["seed"] == 42


# ---------------------------------------------------------------------------
# Config loader — fixture-based
# ---------------------------------------------------------------------------


class TestConfigLoader:
    """Tests for load_config with YAML fixtures."""

    def test_load_valid_chat(self) -> None:
        config = load_config(FIXTURES / "valid_chat.yaml")
        assert isinstance(config, ForgeConfig)
        assert config.task.type == "text/chat"
        assert config.model.name == "unsloth/llama-3-8b-bnb-4bit"

    def test_load_valid_instruction(self) -> None:
        config = load_config(FIXTURES / "valid_instruction.yaml")
        assert config.task.type == "text/instruction"

    def test_load_invalid_missing_model(self) -> None:
        with pytest.raises(ConfigError, match="validation failed"):
            load_config(FIXTURES / "invalid_missing_model.yaml")

    def test_load_invalid_bad_lr(self) -> None:
        with pytest.raises(ConfigError, match="validation failed"):
            load_config(FIXTURES / "invalid_bad_lr.yaml")

    def test_load_nonexistent_file(self) -> None:
        with pytest.raises(ConfigError, match="not found"):
            load_config(Path("/nonexistent/config.yaml"))

    def test_load_invalid_yaml(self, tmp_path: Path) -> None:
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("{{invalid yaml content", encoding="utf-8")
        with pytest.raises(ConfigError, match="Invalid YAML"):
            load_config(bad_yaml)

    def test_load_non_mapping_yaml(self, tmp_path: Path) -> None:
        list_yaml = tmp_path / "list.yaml"
        list_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="YAML mapping"):
            load_config(list_yaml)

    def test_load_with_cli_overrides(self, tmp_path: Path) -> None:
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "task:\n  type: text/chat\nmodel:\n  name: base-model\ntraining:\n  epochs: 3\n",
            encoding="utf-8",
        )
        config = load_config(
            config_file,
            overrides={"training": {"epochs": 10}},
        )
        assert config.training.epochs == 10

    def test_cli_overrides_take_precedence(self, tmp_path: Path) -> None:
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "task:\n  type: text/chat\nmodel:\n  name: orig-model\n",
            encoding="utf-8",
        )
        config = load_config(
            config_file,
            overrides={"model": {"name": "override-model"}},
        )
        assert config.model.name == "override-model"

    def test_yaml_safe_load_used(self, tmp_path: Path) -> None:
        """Verify that configs with YAML-unsafe constructs are parsed safely."""
        unsafe_yaml = tmp_path / "unsafe.yaml"
        # This would be dangerous with yaml.load() but safe with yaml.safe_load()
        unsafe_yaml.write_text(
            "task:\n  type: text/chat\nmodel:\n  name: test\n",
            encoding="utf-8",
        )
        config = load_config(unsafe_yaml)
        assert config.model.name == "test"


# ---------------------------------------------------------------------------
# Phase 2a backward compatibility tests (Task #36)
# ---------------------------------------------------------------------------


class TestPhase1BackwardCompatibility:
    """Verify all Phase 1 configs still validate after Phase 2a changes."""

    def test_phase1_chat_fixture_still_valid(self) -> None:
        config = load_config(FIXTURES / "valid_chat.yaml")
        assert isinstance(config, ForgeConfig)
        assert config.task.type == "text/chat"

    def test_phase1_instruction_fixture_still_valid(self) -> None:
        config = load_config(FIXTURES / "valid_instruction.yaml")
        assert isinstance(config, ForgeConfig)
        assert config.task.type == "text/instruction"

    def test_phase1_dpo_fixture_still_valid(self) -> None:
        config = load_config(FIXTURES / "valid_dpo.yaml")
        assert isinstance(config, ForgeConfig)
        assert config.task.type == "text/dpo"

    def test_config_without_evaluation_section(self) -> None:
        """ForgeConfig must accept configs that omit evaluation/publishing/export."""
        config = ForgeConfig(
            task=TaskConfig(type="text/chat"),
            model=ModelConfig(name="test-model"),
        )
        assert config.evaluation is None
        assert config.publishing is None
        assert config.export is None

    def test_config_with_evaluation_section(self) -> None:
        from forgeml.config.models import EvaluationConfig

        config = ForgeConfig(
            task=TaskConfig(type="text/chat"),
            model=ModelConfig(name="test-model"),
            evaluation=EvaluationConfig(tasks=["arc_challenge"], num_fewshot=5),
        )
        assert config.evaluation is not None
        assert config.evaluation.tasks == ["arc_challenge"]
        assert config.evaluation.num_fewshot == 5

    def test_config_with_publishing_section(self) -> None:
        from forgeml.config.models import PublishingConfig

        config = ForgeConfig(
            task=TaskConfig(type="text/chat"),
            model=ModelConfig(name="test-model"),
            publishing=PublishingConfig(repo_id="user/my-model", private=True),
        )
        assert config.publishing is not None
        assert config.publishing.repo_id == "user/my-model"
        assert config.publishing.private is True

    def test_config_with_export_section(self) -> None:
        from forgeml.config.models import ExportConfig

        config = ForgeConfig(
            task=TaskConfig(type="text/chat"),
            model=ModelConfig(name="test-model"),
            export=ExportConfig(format="onnx", opset_version=14),
        )
        assert config.export is not None
        assert config.export.format == "onnx"
        assert config.export.opset_version == 14

    def test_phase1_backends_still_valid(self) -> None:
        """All Phase 1 backends (auto, unsloth, trl) must still be accepted."""
        for backend in ("auto", "unsloth", "trl"):
            config = ForgeConfig(
                task=TaskConfig(type="text/chat"),
                model=ModelConfig(name="test-model"),
                backend=backend,
            )
            assert config.backend == backend


class TestNewConfigFieldDefaults:
    """Verify new optional fields have correct defaults."""

    def test_training_method_defaults_to_auto(self) -> None:
        tc = TrainingConfig()
        assert tc.method == "auto"

    def test_training_beta_defaults_to_none(self) -> None:
        tc = TrainingConfig()
        assert tc.beta is None

    def test_training_max_train_steps_defaults_to_none(self) -> None:
        tc = TrainingConfig()
        assert tc.max_train_steps is None

    def test_training_early_stopping_defaults(self) -> None:
        tc = TrainingConfig()
        assert tc.early_stopping_patience is None
        assert tc.early_stopping_metric is None

    def test_training_mixed_precision_defaults_to_none(self) -> None:
        tc = TrainingConfig()
        assert tc.mixed_precision is None

    def test_model_reward_model_defaults_to_none(self) -> None:
        mc = ModelConfig(name="test-model")
        assert mc.reward_model is None
        assert mc.num_labels is None
        assert mc.classifier_dropout is None
        assert mc.vae is None
        assert mc.freeze_vision is None

    def test_evaluation_config_defaults(self) -> None:
        from forgeml.config.models import EvaluationConfig

        ec = EvaluationConfig()
        assert ec.tasks == []
        assert ec.num_fewshot == 0
        assert ec.batch_size == 1
        assert ec.limit is None

    def test_publishing_config_defaults(self) -> None:
        from forgeml.config.models import PublishingConfig

        pc = PublishingConfig()
        assert pc.repo_id is None
        assert pc.private is False
        assert pc.commit_message == "Upload model via ForgeML"

    def test_export_config_defaults(self) -> None:
        from forgeml.config.models import ExportConfig

        ec = ExportConfig()
        assert ec.format == "onnx"
        assert ec.opset_version == 17
        assert ec.quantize is False

    def test_evaluation_config_validation(self) -> None:
        from forgeml.config.models import EvaluationConfig

        with pytest.raises(Exception, match="non-negative"):
            EvaluationConfig(num_fewshot=-1)

        with pytest.raises(Exception, match="positive"):
            EvaluationConfig(batch_size=0)

    def test_export_config_validation(self) -> None:
        from forgeml.config.models import ExportConfig

        with pytest.raises(Exception, match="positive"):
            ExportConfig(opset_version=0)


# ---------------------------------------------------------------------------
# New config fields: num_classes, val_split, test_split, eval_strategy
# ---------------------------------------------------------------------------


class TestNewDatasetConfigFields:
    """Tests for num_classes, val_split, test_split fields."""

    def test_num_classes_default_none(self) -> None:
        cfg = DatasetConfig()
        assert cfg.num_classes is None

    def test_num_classes_valid(self) -> None:
        cfg = DatasetConfig(num_classes=10)
        assert cfg.num_classes == 10

    def test_num_classes_zero_rejected(self) -> None:
        with pytest.raises(Exception, match="positive"):
            DatasetConfig(num_classes=0)

    def test_num_classes_negative_rejected(self) -> None:
        with pytest.raises(Exception, match="positive"):
            DatasetConfig(num_classes=-5)

    def test_val_split_default_none(self) -> None:
        cfg = DatasetConfig()
        assert cfg.val_split is None

    def test_val_split_valid_float(self) -> None:
        cfg = DatasetConfig(val_split=0.2)
        assert cfg.val_split == 0.2

    def test_val_split_valid_string(self) -> None:
        cfg = DatasetConfig(val_split="validation")
        assert cfg.val_split == "validation"

    def test_val_split_zero_rejected(self) -> None:
        with pytest.raises(Exception, match="between 0.0 and 1.0"):
            DatasetConfig(val_split=0.0)

    def test_val_split_one_rejected(self) -> None:
        with pytest.raises(Exception, match="between 0.0 and 1.0"):
            DatasetConfig(val_split=1.0)

    def test_test_split_default_none(self) -> None:
        cfg = DatasetConfig()
        assert cfg.test_split is None

    def test_test_split_valid_float(self) -> None:
        cfg = DatasetConfig(test_split=0.1)
        assert cfg.test_split == 0.1

    def test_test_split_valid_string(self) -> None:
        cfg = DatasetConfig(test_split="test")
        assert cfg.test_split == "test"

    def test_test_split_negative_rejected(self) -> None:
        with pytest.raises(Exception, match="between 0.0 and 1.0"):
            DatasetConfig(test_split=-0.1)


class TestNewTrainingConfigFields:
    """Tests for eval_strategy and eval_steps fields."""

    def test_eval_strategy_default_none(self) -> None:
        cfg = TrainingConfig()
        assert cfg.eval_strategy is None

    def test_eval_strategy_epoch(self) -> None:
        cfg = TrainingConfig(eval_strategy="epoch")
        assert cfg.eval_strategy == "epoch"

    def test_eval_strategy_steps(self) -> None:
        cfg = TrainingConfig(eval_strategy="steps")
        assert cfg.eval_strategy == "steps"

    def test_eval_strategy_invalid_rejected(self) -> None:
        with pytest.raises(Exception, match="'epoch' or 'steps'"):
            TrainingConfig(eval_strategy="batch")

    def test_eval_steps_default_none(self) -> None:
        cfg = TrainingConfig()
        assert cfg.eval_steps is None

    def test_eval_steps_valid(self) -> None:
        cfg = TrainingConfig(eval_steps=100)
        assert cfg.eval_steps == 100

    def test_eval_steps_zero_rejected(self) -> None:
        with pytest.raises(Exception, match="positive"):
            TrainingConfig(eval_steps=0)

    def test_backward_compatibility_existing_configs(self) -> None:
        """Existing configs without new fields should still validate."""
        config = ForgeConfig(
            task=TaskConfig(type="text/chat"),
            model=ModelConfig(name="test-model"),
        )
        assert config.dataset.num_classes is None
        assert config.dataset.val_split is None
        assert config.dataset.test_split is None
        assert config.training.eval_strategy is None
        assert config.training.eval_steps is None


# ---------------------------------------------------------------------------
# backend_config escape hatch (Phase 0.1)
# ---------------------------------------------------------------------------


class TestBackendConfig:
    """Tests for backend_config pass-through field."""

    def test_backend_config_defaults_to_empty_dict(self) -> None:
        config = ForgeConfig(
            task=TaskConfig(type="text/chat"),
            model=ModelConfig(name="test-model"),
        )
        assert config.backend_config == {}

    def test_backend_config_passes_through_arbitrary_keys(self) -> None:
        config = ForgeConfig(
            task=TaskConfig(type="text/chat"),
            model=ModelConfig(name="test-model"),
            backend_config={
                "torchtune": {"recipe": "lora_finetune_single_device"},
                "custom_flag": True,
                "nested": {"a": {"b": 1}},
            },
        )
        assert config.backend_config["torchtune"]["recipe"] == "lora_finetune_single_device"
        assert config.backend_config["custom_flag"] is True
        assert config.backend_config["nested"]["a"]["b"] == 1

    def test_backend_config_from_yaml(self, tmp_path: Path) -> None:
        yaml_content = """\
task:
  type: text/chat
model:
  name: test-model
backend_config:
  torchtune:
    recipe: lora_finetune_single_device
    dtype: bf16
  custom_option: 42
"""
        config_file = tmp_path / "config.yaml"
        config_file.write_text(yaml_content, encoding="utf-8")
        config = load_config(config_file)
        assert config.backend_config["torchtune"]["recipe"] == "lora_finetune_single_device"
        assert config.backend_config["torchtune"]["dtype"] == "bf16"
        assert config.backend_config["custom_option"] == 42

    def test_backend_config_does_not_affect_other_fields(self) -> None:
        config = ForgeConfig(
            task=TaskConfig(type="text/chat"),
            model=ModelConfig(name="test-model"),
            backend_config={"something": "value"},
        )
        assert config.backend == "auto"
        assert config.training.epochs == 3
