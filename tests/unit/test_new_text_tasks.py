"""Unit tests for Phase 4A.1 — new text tasks (NER, Summarization, Translation, QA)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from forgeml.cli.init_cmd import _load_template_config
from forgeml.config.defaults import get_defaults
from forgeml.data.formats import DataFormat, get_optional_columns, get_required_columns
from forgeml.tasks.registry import get_task, list_tasks


# ---------------------------------------------------------------------------
# Task registration
# ---------------------------------------------------------------------------


class TestNewTaskRegistration:
    """Verify the 4 new text tasks are properly registered."""

    @pytest.mark.parametrize(
        "task_type",
        ["text/ner", "text/summarization", "text/translation", "text/qa"],
    )
    def test_task_registered(self, task_type: str) -> None:
        info = get_task(task_type)
        assert str(info.task_type) == task_type

    @pytest.mark.parametrize(
        ("task_type", "expected_backend"),
        [
            ("text/ner", "trl"),
            ("text/summarization", "trl"),
            ("text/translation", "trl"),
            ("text/qa", "trl"),
        ],
    )
    def test_default_backend(self, task_type: str, expected_backend: str) -> None:
        info = get_task(task_type)
        assert info.default_backend == expected_backend

    @pytest.mark.parametrize(
        ("task_type", "expected_format"),
        [
            ("text/ner", "conll"),
            ("text/summarization", "article_summary"),
            ("text/translation", "parallel_corpus"),
            ("text/qa", "squad"),
        ],
    )
    def test_supported_format(self, task_type: str, expected_format: str) -> None:
        info = get_task(task_type)
        assert expected_format in info.supported_formats

    def test_total_text_tasks_count(self) -> None:
        all_tasks = list_tasks()
        text_tasks = [t for t in all_tasks if str(t.task_type).startswith("text/")]
        # 10 original + 4 new = 14
        assert len(text_tasks) >= 14


# ---------------------------------------------------------------------------
# Data formats
# ---------------------------------------------------------------------------


class TestNewDataFormats:
    """Verify the 4 new data format enums and column mappings."""

    @pytest.mark.parametrize(
        "fmt_str",
        ["conll", "article_summary", "parallel_corpus", "squad"],
    )
    def test_format_enum_exists(self, fmt_str: str) -> None:
        fmt = DataFormat(fmt_str)
        assert fmt.value == fmt_str

    @pytest.mark.parametrize(
        ("fmt_str", "expected_columns"),
        [
            ("conll", ["tokens", "ner_tags"]),
            ("article_summary", ["article", "summary"]),
            ("parallel_corpus", ["source", "target"]),
            ("squad", ["context", "question", "answers"]),
        ],
    )
    def test_required_columns(self, fmt_str: str, expected_columns: list[str]) -> None:
        cols = get_required_columns(fmt_str)
        assert cols == expected_columns

    @pytest.mark.parametrize(
        ("fmt_str", "expected_optional"),
        [
            ("conll", ["pos_tags", "chunk_tags"]),
            ("article_summary", ["highlights"]),
            ("parallel_corpus", ["source_lang", "target_lang"]),
            ("squad", ["id", "title"]),
        ],
    )
    def test_optional_columns(self, fmt_str: str, expected_optional: list[str]) -> None:
        cols = get_optional_columns(fmt_str)
        assert cols == expected_optional


# ---------------------------------------------------------------------------
# Config defaults
# ---------------------------------------------------------------------------


class TestNewTaskDefaults:
    """Verify task defaults exist and have correct values."""

    @pytest.mark.parametrize(
        "task_type",
        ["text/ner", "text/summarization", "text/translation", "text/qa"],
    )
    def test_defaults_exist(self, task_type: str) -> None:
        defaults = get_defaults(task_type)
        assert "training" in defaults
        assert "dataset" in defaults

    def test_ner_defaults(self) -> None:
        d = get_defaults("text/ner")
        assert d["dataset"]["format"] == "conll"
        assert d["training"]["epochs"] == 5
        assert d["training"]["batch_size"] == 16

    def test_summarization_defaults(self) -> None:
        d = get_defaults("text/summarization")
        assert d["dataset"]["format"] == "article_summary"
        assert d["training"]["max_target_length"] == 256

    def test_translation_defaults(self) -> None:
        d = get_defaults("text/translation")
        assert d["dataset"]["format"] == "parallel_corpus"
        assert d["training"]["max_target_length"] == 512

    def test_qa_defaults(self) -> None:
        d = get_defaults("text/qa")
        assert d["dataset"]["format"] == "squad"
        assert d["training"]["max_seq_length"] == 384


# ---------------------------------------------------------------------------
# Config validation — max_target_length
# ---------------------------------------------------------------------------


class TestMaxTargetLength:
    """Verify max_target_length field on TrainingConfig."""

    def test_max_target_length_default_none(self) -> None:
        from forgeml.config.models import TrainingConfig

        tc = TrainingConfig()
        assert tc.max_target_length is None

    def test_max_target_length_accepts_int(self) -> None:
        from forgeml.config.models import TrainingConfig

        tc = TrainingConfig(max_target_length=256)
        assert tc.max_target_length == 256

    def test_max_target_length_in_full_config(self, tmp_path: Path) -> None:
        from forgeml.config.loader import load_config

        cfg_yaml = tmp_path / "forge.yaml"
        cfg_yaml.write_text(
            yaml.dump(
                {
                    "task": {"type": "text/summarization"},
                    "model": {"name": "facebook/bart-base"},
                    "dataset": {"name": "cnn_dailymail", "format": "article_summary"},
                    "training": {"max_target_length": 128},
                    "output": {"dir": "./output"},
                }
            ),
            encoding="utf-8",
        )
        cfg = load_config(cfg_yaml)
        assert cfg.training.max_target_length == 128


# ---------------------------------------------------------------------------
# Template files
# ---------------------------------------------------------------------------


class TestNewTemplateFiles:
    """Verify config templates load from disk for new tasks."""

    @pytest.mark.parametrize(
        "template_key",
        ["text/ner", "text/summarization", "text/translation", "text/qa"],
    )
    def test_template_loads(self, template_key: str) -> None:
        config = _load_template_config(template_key)
        assert config is not None, f"Template {template_key} not found"
        assert len(config) > 50

    @pytest.mark.parametrize(
        "template_key",
        ["text/ner", "text/summarization", "text/translation", "text/qa"],
    )
    def test_template_valid_yaml(self, template_key: str) -> None:
        config = _load_template_config(template_key)
        assert config is not None
        data = yaml.safe_load(config)
        assert isinstance(data, dict)
        assert "task" in data
        assert data["task"]["type"] == template_key

    @pytest.mark.parametrize(
        "template_key",
        ["text/ner", "text/summarization", "text/translation", "text/qa"],
    )
    def test_template_has_dataset_name(self, template_key: str) -> None:
        config = _load_template_config(template_key)
        assert config is not None
        assert "  name: " in config
