"""Tests for ForgeML task type system."""

from __future__ import annotations

import pytest

from forgeml.exceptions import ConfigError
from forgeml.tasks.registry import _clear_registry, get_task, list_tasks, register_task
from forgeml.tasks.types import Modality, TaskInfo, TaskType


@pytest.fixture(autouse=True)
def _clean_registry():
    """Clear and repopulate the registry for each test."""
    _clear_registry()
    # Re-register the standard text tasks manually (avoids reload issues)
    from forgeml.tasks.types import Modality

    register_task(
        TaskInfo(
            task_type=TaskType(modality=Modality.TEXT, subtask="chat"),
            description="Chat fine-tuning.",
            default_backend="unsloth",
            supported_formats=("chatml", "sharegpt"),
        )
    )
    register_task(
        TaskInfo(
            task_type=TaskType(modality=Modality.TEXT, subtask="instruction"),
            description="Instruction tuning.",
            default_backend="unsloth",
            supported_formats=("alpaca",),
        )
    )
    register_task(
        TaskInfo(
            task_type=TaskType(modality=Modality.TEXT, subtask="completion"),
            description="Text completion.",
            default_backend="trl",
            supported_formats=("text",),
        )
    )
    register_task(
        TaskInfo(
            task_type=TaskType(modality=Modality.TEXT, subtask="dpo"),
            description="Direct Preference Optimization.",
            default_backend="trl",
            supported_formats=("dpo",),
        )
    )
    yield
    _clear_registry()


class TestTaskTypeParsing:
    """Tests for TaskType.from_string()."""

    def test_parse_valid_text_chat(self):
        tt = TaskType.from_string("text/chat")
        assert tt.modality == Modality.TEXT
        assert tt.subtask == "chat"
        assert str(tt) == "text/chat"

    def test_parse_valid_text_dpo(self):
        tt = TaskType.from_string("text/dpo")
        assert tt.modality == Modality.TEXT
        assert tt.subtask == "dpo"

    def test_parse_with_whitespace(self):
        tt = TaskType.from_string("  text/chat  ")
        assert str(tt) == "text/chat"

    @pytest.mark.parametrize(
        "bad_string",
        [
            "",
            "text",
            "/chat",
            "text/",
            "text/chat/extra",
            "just-a-string",
        ],
    )
    def test_parse_invalid_format(self, bad_string: str):
        with pytest.raises(ConfigError, match="Invalid task type format"):
            TaskType.from_string(bad_string)

    def test_parse_unknown_modality(self):
        with pytest.raises(ConfigError, match="Unknown modality"):
            TaskType.from_string("quantum/classify")


class TestTaskTypeImmutability:
    """Tests that TaskType is frozen."""

    def test_frozen_dataclass(self):
        tt = TaskType(modality=Modality.TEXT, subtask="chat")
        with pytest.raises(AttributeError):
            tt.subtask = "instruction"  # type: ignore[misc]


class TestTaskRegistry:
    """Tests for the task registry."""

    def test_get_registered_task(self):
        info = get_task("text/chat")
        assert info.task_type == TaskType(modality=Modality.TEXT, subtask="chat")
        assert info.default_backend == "unsloth"

    def test_get_instruction_task(self):
        info = get_task("text/instruction")
        assert info.default_backend == "unsloth"
        assert "alpaca" in info.supported_formats

    def test_get_dpo_task(self):
        info = get_task("text/dpo")
        assert info.default_backend == "trl"

    def test_get_completion_task(self):
        info = get_task("text/completion")
        assert info.default_backend == "trl"

    def test_unknown_task_raises(self):
        with pytest.raises(ConfigError, match="Unknown task type"):
            get_task("text/nonexistent")

    def test_list_tasks_returns_all(self):
        tasks = list_tasks()
        task_strings = [str(t.task_type) for t in tasks]
        assert "text/chat" in task_strings
        assert "text/instruction" in task_strings
        assert "text/completion" in task_strings
        assert "text/dpo" in task_strings
        assert len(tasks) == 4

    def test_duplicate_registration_raises(self):
        with pytest.raises(ConfigError, match="already registered"):
            register_task(
                TaskInfo(
                    task_type=TaskType(modality=Modality.TEXT, subtask="chat"),
                    description="duplicate",
                    default_backend="trl",
                    supported_formats=("chatml",),
                )
            )

    def test_list_tasks_sorted(self):
        tasks = list_tasks()
        task_strings = [str(t.task_type) for t in tasks]
        assert task_strings == sorted(task_strings)


# ---------------------------------------------------------------------------
# Phase 2a new task registry tests (Task #37)
# ---------------------------------------------------------------------------


class TestPhase2TaskRegistrations:
    """Tests for newly registered task types in Phase 2a."""

    def _register_phase2_tasks(self):
        """Register Phase 2a tasks for testing."""
        register_task(
            TaskInfo(
                task_type=TaskType(modality=Modality.TEXT, subtask="code"),
                description="Code fine-tuning with instruction/output data (Code Alpaca format).",
                default_backend="trl",
                supported_formats=("code_alpaca",),
            )
        )
        register_task(
            TaskInfo(
                task_type=TaskType(modality=Modality.TEXT, subtask="rlhf"),
                description="RLHF training with PPO and a reward model.",
                default_backend="trl-ppo",
                supported_formats=("dpo_pairs",),
            )
        )
        register_task(
            TaskInfo(
                task_type=TaskType(modality=Modality.TEXT, subtask="kto"),
                description="Kahneman-Tversky Optimization with binary preference labels.",
                default_backend="trl-kto",
                supported_formats=("kto",),
            )
        )
        register_task(
            TaskInfo(
                task_type=TaskType(modality=Modality.TEXT, subtask="orpo"),
                description="Odds Ratio Preference Optimization with chosen/rejected pairs.",
                default_backend="trl-orpo",
                supported_formats=("dpo_pairs",),
            )
        )
        register_task(
            TaskInfo(
                task_type=TaskType(modality=Modality.TEXT, subtask="embedding"),
                description="Sentence embedding training with triplet or scored pair data.",
                default_backend="sentence-transformers",
                supported_formats=("triplet", "scored_pair"),
            )
        )
        register_task(
            TaskInfo(
                task_type=TaskType(modality=Modality.TEXT, subtask="retrieval"),
                description="Retrieval model training with triplet data for search/RAG.",
                default_backend="sentence-transformers",
                supported_formats=("triplet",),
            )
        )

    def test_text_code_task(self):
        self._register_phase2_tasks()
        info = get_task("text/code")
        assert str(info.task_type) == "text/code"
        assert info.default_backend == "trl"
        assert "code_alpaca" in info.supported_formats
        assert info.description  # not empty

    def test_text_rlhf_task(self):
        self._register_phase2_tasks()
        info = get_task("text/rlhf")
        assert str(info.task_type) == "text/rlhf"
        assert info.default_backend == "trl-ppo"
        assert "dpo_pairs" in info.supported_formats

    def test_text_kto_task(self):
        self._register_phase2_tasks()
        info = get_task("text/kto")
        assert str(info.task_type) == "text/kto"
        assert info.default_backend == "trl-kto"
        assert "kto" in info.supported_formats

    def test_text_orpo_task(self):
        self._register_phase2_tasks()
        info = get_task("text/orpo")
        assert str(info.task_type) == "text/orpo"
        assert info.default_backend == "trl-orpo"
        assert "dpo_pairs" in info.supported_formats

    def test_text_embedding_task(self):
        self._register_phase2_tasks()
        info = get_task("text/embedding")
        assert str(info.task_type) == "text/embedding"
        assert info.default_backend == "sentence-transformers"
        assert "triplet" in info.supported_formats
        assert "scored_pair" in info.supported_formats

    def test_text_retrieval_task(self):
        self._register_phase2_tasks()
        info = get_task("text/retrieval")
        assert str(info.task_type) == "text/retrieval"
        assert info.default_backend == "sentence-transformers"
        assert "triplet" in info.supported_formats

    def test_phase2_tasks_coexist_with_phase1(self):
        self._register_phase2_tasks()
        tasks = list_tasks()
        task_strings = [str(t.task_type) for t in tasks]
        # Phase 1 tasks
        assert "text/chat" in task_strings
        assert "text/instruction" in task_strings
        assert "text/completion" in task_strings
        assert "text/dpo" in task_strings
        # Phase 2 tasks
        assert "text/code" in task_strings
        assert "text/rlhf" in task_strings
        assert "text/kto" in task_strings
        assert "text/orpo" in task_strings
        assert "text/embedding" in task_strings
        assert "text/retrieval" in task_strings
        assert len(tasks) == 10
