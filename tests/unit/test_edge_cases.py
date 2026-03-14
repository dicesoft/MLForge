"""Edge case tests for Phase 2a features (Task #44)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from forgeml.config.models import (
    ForgeConfig,
    ModelConfig,
    TaskConfig,
    TrainingConfig,
)
from forgeml.exceptions import ConfigError

# ---------------------------------------------------------------------------
# DPO with identical chosen/rejected
# ---------------------------------------------------------------------------


class TestDPOEdgeCases:
    """Edge case tests for DPO data processing."""

    def _make_mock_dataset(self, columns: dict[str, list]):
        """Helper to create a mock dataset."""

        class MockCol:
            def __init__(self, data: dict[str, list]) -> None:
                self._data = data
                self.column_names = list(data.keys())

            def __len__(self) -> int:
                if not self._data:
                    return 0
                return len(next(iter(self._data.values())))

            def __getitem__(self, idx: int) -> dict:
                return {k: v[idx] for k, v in self._data.items()}

            def map(self, func, remove_columns=None, desc=None, **kwargs):
                results: dict[str, list] = {}
                for i in range(len(self)):
                    row = func(self[i])
                    for k, v in row.items():
                        results.setdefault(k, []).append(v)
                return MockCol(results)

        return MockCol(columns)

    def test_dpo_identical_chosen_rejected(self) -> None:
        """DPO processor should accept identical chosen/rejected (valid YAML data)."""
        from forgeml.data.processors import _process_dpo

        ds = self._make_mock_dataset(
            {
                "prompt": ["What is 2+2?"],
                "chosen": ["The answer is 4."],
                "rejected": ["The answer is 4."],
            }
        )
        config = MagicMock()
        # Should not raise — identical chosen/rejected is valid data
        result = _process_dpo(ds, config)
        assert "prompt" in result.column_names
        assert "chosen" in result.column_names
        assert "rejected" in result.column_names

    def test_dpo_empty_chosen_rejected(self) -> None:
        """DPO processor should handle empty strings."""
        from forgeml.data.processors import _process_dpo

        ds = self._make_mock_dataset(
            {
                "prompt": ["What?"],
                "chosen": [""],
                "rejected": [""],
            }
        )
        config = MagicMock()
        result = _process_dpo(ds, config)
        assert result[0]["chosen"] == ""

    def test_dpo_missing_columns_raises(self) -> None:
        """DPO processor should raise when required columns are missing."""
        from forgeml.data.processors import _process_dpo

        ds = self._make_mock_dataset(
            {
                "prompt": ["What?"],
                "answer": ["Something"],
            }
        )
        config = MagicMock()
        with pytest.raises(ConfigError, match="missing required columns"):
            _process_dpo(ds, config)


# ---------------------------------------------------------------------------
# Embedding with edge case inputs
# ---------------------------------------------------------------------------


class TestEmbeddingEdgeCases:
    """Edge case tests for embedding data formats."""

    def _make_mock_dataset(self, columns: dict[str, list]):
        class MockCol:
            def __init__(self, data: dict[str, list]) -> None:
                self._data = data
                self.column_names = list(data.keys())

            def __len__(self) -> int:
                if not self._data:
                    return 0
                return len(next(iter(self._data.values())))

            def __getitem__(self, idx: int) -> dict:
                return {k: v[idx] for k, v in self._data.items()}

        return MockCol(columns)

    def test_triplet_with_empty_anchor(self) -> None:
        """Triplet processor should handle 0-length text."""
        from forgeml.data.processors import _process_triplet

        ds = self._make_mock_dataset(
            {
                "anchor": [""],
                "positive": ["some text"],
                "negative": ["other text"],
            }
        )
        config = MagicMock()
        # Should not raise — empty anchor is valid data (handled at training time)
        result = _process_triplet(ds, config)
        assert "anchor" in result.column_names

    def test_scored_pair_with_zero_score(self) -> None:
        """Scored pair processor should handle zero score."""
        from forgeml.data.processors import _process_scored_pair

        ds = self._make_mock_dataset(
            {
                "sentence1": ["hello"],
                "sentence2": ["world"],
                "score": [0.0],
            }
        )
        config = MagicMock()
        result = _process_scored_pair(ds, config)
        assert result[0]["score"] == 0.0

    def test_triplet_missing_columns_raises(self) -> None:
        """Triplet processor should raise when columns are missing."""
        from forgeml.data.processors import _process_triplet

        ds = self._make_mock_dataset(
            {
                "anchor": ["text"],
                "positive": ["text"],
                # missing "negative"
            }
        )
        config = MagicMock()
        with pytest.raises(ConfigError, match="missing required columns"):
            _process_triplet(ds, config)

    def test_scored_pair_missing_columns_raises(self) -> None:
        """Scored pair processor should raise when columns are missing."""
        from forgeml.data.processors import _process_scored_pair

        ds = self._make_mock_dataset(
            {
                "sentence1": ["hello"],
                # missing sentence2 and score
            }
        )
        config = MagicMock()
        with pytest.raises(ConfigError, match="missing required columns"):
            _process_scored_pair(ds, config)


# ---------------------------------------------------------------------------
# KTO edge cases
# ---------------------------------------------------------------------------


class TestKTOEdgeCases:
    """Edge case tests for KTO data processing."""

    def _make_mock_dataset(self, columns: dict[str, list]):
        class MockCol:
            def __init__(self, data: dict[str, list]) -> None:
                self._data = data
                self.column_names = list(data.keys())

            def __len__(self) -> int:
                if not self._data:
                    return 0
                return len(next(iter(self._data.values())))

            def __getitem__(self, idx: int) -> dict:
                return {k: v[idx] for k, v in self._data.items()}

        return MockCol(columns)

    def test_kto_missing_label_raises(self) -> None:
        """KTO processor should raise if label column is missing."""
        from forgeml.data.processors import _process_kto

        ds = self._make_mock_dataset(
            {
                "prompt": ["What?"],
                "completion": ["Answer"],
            }
        )
        config = MagicMock()
        with pytest.raises(ConfigError, match="missing required columns"):
            _process_kto(ds, config)

    def test_kto_with_all_true_labels(self) -> None:
        """KTO should handle all-true labels."""
        from forgeml.data.processors import _process_kto

        ds = self._make_mock_dataset(
            {
                "prompt": ["What?", "How?"],
                "completion": ["Answer1", "Answer2"],
                "label": [True, True],
            }
        )
        config = MagicMock()
        result = _process_kto(ds, config)
        assert result[0]["label"] is True


# ---------------------------------------------------------------------------
# Backend compatibility matrix validation
# ---------------------------------------------------------------------------


class TestBackendCompatibilityMatrix:
    """Test that backends correctly reject incompatible tasks."""

    def test_ppo_backend_only_supports_rlhf(self) -> None:
        from forgeml.backends.trl_rl import TRLPPOBackend

        backend = TRLPPOBackend()
        assert "text/rlhf" in backend.supported_tasks
        assert "text/chat" not in backend.supported_tasks
        assert "text/instruction" not in backend.supported_tasks

    def test_kto_backend_only_supports_kto(self) -> None:
        from forgeml.backends.trl_rl import TRLKTOBackend

        backend = TRLKTOBackend()
        assert "text/kto" in backend.supported_tasks
        assert "text/dpo" not in backend.supported_tasks

    def test_orpo_backend_only_supports_orpo(self) -> None:
        from forgeml.backends.trl_rl import TRLORPOBackend

        backend = TRLORPOBackend()
        assert "text/orpo" in backend.supported_tasks
        assert "text/chat" not in backend.supported_tasks

    def test_sentence_transformers_only_supports_embedding_retrieval(self) -> None:
        from forgeml.backends.sentence_transformers import SentenceTransformersBackend

        backend = SentenceTransformersBackend()
        assert "text/embedding" in backend.supported_tasks
        assert "text/retrieval" in backend.supported_tasks
        assert "text/chat" not in backend.supported_tasks
        assert "text/instruction" not in backend.supported_tasks

    def test_unsloth_does_not_support_embedding(self) -> None:
        from forgeml.backends.unsloth import UnslothBackend

        backend = UnslothBackend()
        assert "text/embedding" not in backend.supported_tasks
        assert "text/rlhf" not in backend.supported_tasks

    def test_trl_sft_does_not_support_embedding(self) -> None:
        from forgeml.backends.trl import TRLSFTBackend

        backend = TRLSFTBackend()
        assert "text/embedding" not in backend.supported_tasks

    def test_trl_dpo_does_not_support_chat(self) -> None:
        from forgeml.backends.trl import TRLDPOBackend

        backend = TRLDPOBackend()
        assert "text/chat" not in backend.supported_tasks


# ---------------------------------------------------------------------------
# Config validation edge cases
# ---------------------------------------------------------------------------


class TestConfigEdgeCases:
    """Config edge cases from devil's advocate review."""

    def test_unknown_backend_rejected(self) -> None:
        """Backend validation rejects unknown backend names."""
        with pytest.raises(Exception, match="Invalid backend"):
            ForgeConfig(
                task=TaskConfig(type="text/chat"),
                model=ModelConfig(name="test-model"),
                backend="nonexistent-backend",
            )

    def test_phase2_backends_accepted(self) -> None:
        """Phase 2 backend names should be valid."""
        for backend in ("trl-ppo", "trl-kto", "trl-orpo", "sentence-transformers"):
            config = ForgeConfig(
                task=TaskConfig(type="text/chat"),
                model=ModelConfig(name="test-model"),
                backend=backend,
            )
            assert config.backend == backend

    def test_training_beta_can_be_set(self) -> None:
        """Beta parameter for KTO/ORPO can be set."""
        tc = TrainingConfig(beta=0.1)
        assert tc.beta == 0.1

    def test_training_max_train_steps_can_be_set(self) -> None:
        """max_train_steps can be set for step-based training."""
        tc = TrainingConfig(max_train_steps=1000)
        assert tc.max_train_steps == 1000

    def test_evaluation_config_with_tasks(self) -> None:
        """EvaluationConfig should accept a list of tasks."""
        from forgeml.config.models import EvaluationConfig

        ec = EvaluationConfig(tasks=["arc_challenge", "hellaswag"], num_fewshot=5)
        assert len(ec.tasks) == 2
        assert ec.num_fewshot == 5

    def test_model_config_with_reward_model(self) -> None:
        """ModelConfig should accept reward_model for RLHF."""
        mc = ModelConfig(name="base-model", reward_model="reward-model")
        assert mc.reward_model == "reward-model"

    def test_export_config_extra_field_forbidden(self) -> None:
        """ExportConfig should reject unknown fields."""
        from forgeml.config.models import ExportConfig

        with pytest.raises(Exception):
            ExportConfig(format="onnx", unknown_field="bad")  # type: ignore[call-arg]

    def test_publishing_config_extra_field_forbidden(self) -> None:
        """PublishingConfig should reject unknown fields."""
        from forgeml.config.models import PublishingConfig

        with pytest.raises(Exception):
            PublishingConfig(repo_id="user/model", unknown_field="bad")  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Exception hierarchy tests
# ---------------------------------------------------------------------------


class TestExceptionHierarchy:
    """Test the new exception types have correct exit codes."""

    def test_evaluation_error_exit_code(self) -> None:
        from forgeml.exceptions import EvaluationError

        err = EvaluationError("test")
        assert err.exit_code == 7

    def test_publishing_error_exit_code(self) -> None:
        from forgeml.exceptions import PublishingError

        err = PublishingError("test")
        assert err.exit_code == 8

    def test_export_error_exit_code(self) -> None:
        from forgeml.exceptions import ExportError

        err = ExportError("test")
        assert err.exit_code == 9

    def test_all_inherit_from_forge_error(self) -> None:
        from forgeml.exceptions import (
            EvaluationError,
            ExportError,
            ForgeError,
            PublishingError,
        )

        assert issubclass(EvaluationError, ForgeError)
        assert issubclass(PublishingError, ForgeError)
        assert issubclass(ExportError, ForgeError)


# ---------------------------------------------------------------------------
# Defaults edge cases
# ---------------------------------------------------------------------------


class TestDefaultsEdgeCases:
    """Test per-task defaults for new task types."""

    def test_code_defaults_have_high_seq_length(self) -> None:
        from forgeml.config.defaults import get_defaults

        defaults = get_defaults("text/code")
        assert defaults["training"]["max_seq_length"] == 8192

    def test_embedding_defaults_disable_lora(self) -> None:
        from forgeml.config.defaults import get_defaults

        defaults = get_defaults("text/embedding")
        assert defaults["lora"]["enabled"] is False

    def test_kto_defaults_have_lower_lr(self) -> None:
        from forgeml.config.defaults import get_defaults

        defaults = get_defaults("text/kto")
        assert defaults["training"]["learning_rate"] == 5e-5

    def test_rlhf_defaults_have_low_lr(self) -> None:
        from forgeml.config.defaults import get_defaults

        defaults = get_defaults("text/rlhf")
        assert defaults["training"]["learning_rate"] == 1e-5

    def test_retrieval_defaults_disable_lora(self) -> None:
        from forgeml.config.defaults import get_defaults

        defaults = get_defaults("text/retrieval")
        assert defaults["lora"]["enabled"] is False

    def test_unknown_task_still_returns_defaults(self) -> None:
        from forgeml.config.defaults import get_defaults

        defaults = get_defaults("unknown/modality")
        assert "training" in defaults
        assert "lora" in defaults


# ---------------------------------------------------------------------------
# Cross-modality validation tests (Task #63)
# ---------------------------------------------------------------------------


class TestCrossModalityValidation:
    """Verify that vision tasks reject text backends and vice versa."""

    def test_vision_classification_backend_rejects_text_tasks(self) -> None:
        """VisionClassificationBackend should not support any text tasks."""
        from forgeml.backends.vision_classification import VisionClassificationBackend

        backend = VisionClassificationBackend()
        text_tasks = [
            "text/chat",
            "text/instruction",
            "text/completion",
            "text/dpo",
            "text/rlhf",
            "text/kto",
            "text/orpo",
            "text/embedding",
        ]
        for task in text_tasks:
            assert task not in backend.supported_tasks, (
                f"VisionClassificationBackend should not support {task}"
            )

    def test_ultralytics_backend_rejects_text_tasks(self) -> None:
        """UltralyticsBackend should not support any text tasks."""
        from forgeml.backends.ultralytics import UltralyticsBackend

        backend = UltralyticsBackend()
        text_tasks = [
            "text/chat",
            "text/instruction",
            "text/completion",
            "text/dpo",
            "text/rlhf",
        ]
        for task in text_tasks:
            assert task not in backend.supported_tasks, (
                f"UltralyticsBackend should not support {task}"
            )

    def test_diffusers_backend_rejects_text_tasks(self) -> None:
        """DiffusersBackend should not support any text tasks."""
        from forgeml.backends.diffusers import DiffusersBackend

        backend = DiffusersBackend()
        text_tasks = [
            "text/chat",
            "text/instruction",
            "text/completion",
            "text/dpo",
        ]
        for task in text_tasks:
            assert task not in backend.supported_tasks, (
                f"DiffusersBackend should not support {task}"
            )

    def test_text_backends_reject_vision_tasks(self) -> None:
        """Text backends should not support vision tasks."""
        from forgeml.backends.trl import TRLDPOBackend, TRLSFTBackend
        from forgeml.backends.unsloth import UnslothBackend

        vision_tasks = [
            "vision/classification",
            "vision/object_detection",
            "vision/generation",
        ]

        for backend_cls in (UnslothBackend, TRLSFTBackend, TRLDPOBackend):
            backend = backend_cls()
            for task in vision_tasks:
                assert task not in backend.supported_tasks, (
                    f"{backend.name} should not support {task}"
                )

    def test_trl_rl_backends_reject_vision_tasks(self) -> None:
        """TRL RL backends should not support vision tasks."""
        from forgeml.backends.trl_rl import TRLKTOBackend, TRLORPOBackend, TRLPPOBackend

        vision_tasks = [
            "vision/classification",
            "vision/object_detection",
            "vision/generation",
        ]

        for backend_cls in (TRLPPOBackend, TRLKTOBackend, TRLORPOBackend):
            backend = backend_cls()
            for task in vision_tasks:
                assert task not in backend.supported_tasks, (
                    f"{backend.name} should not support {task}"
                )

    def test_sentence_transformers_rejects_vision_tasks(self) -> None:
        """SentenceTransformersBackend should not support vision tasks."""
        from forgeml.backends.sentence_transformers import SentenceTransformersBackend

        backend = SentenceTransformersBackend()
        vision_tasks = [
            "vision/classification",
            "vision/object_detection",
            "vision/generation",
        ]
        for task in vision_tasks:
            assert task not in backend.supported_tasks, (
                f"SentenceTransformersBackend should not support {task}"
            )

    def test_vision_backends_do_not_have_merge_lora(self) -> None:
        """Vision backends should not have merge_lora or get_tokenizer."""
        from forgeml.backends.base import LLMBackend
        from forgeml.backends.diffusers import DiffusersBackend
        from forgeml.backends.ultralytics import UltralyticsBackend
        from forgeml.backends.vision_classification import VisionClassificationBackend

        for backend_cls in (
            VisionClassificationBackend,
            UltralyticsBackend,
            DiffusersBackend,
        ):
            backend = backend_cls()
            assert not isinstance(backend, LLMBackend)
