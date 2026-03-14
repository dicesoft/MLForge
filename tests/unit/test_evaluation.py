"""Unit tests for the evaluation module (Task #41)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# EvalResult tests
# ---------------------------------------------------------------------------


class TestEvalResult:
    """Tests for the EvalResult dataclass."""

    def test_create_basic(self) -> None:
        from forgeml.evaluation.results import EvalResult

        result = EvalResult(task_name="test")
        assert result.task_name == "test"
        assert result.metrics == {}
        assert result.model_path == ""
        assert result.duration_seconds == 0.0
        assert result.timestamp  # auto-generated

    def test_create_full(self) -> None:
        from forgeml.evaluation.results import EvalResult

        result = EvalResult(
            task_name="lm-eval: arc_challenge",
            metrics={"accuracy": 0.75, "f1": 0.80},
            model_path="/tmp/model",
            duration_seconds=120.5,
        )
        assert result.task_name == "lm-eval: arc_challenge"
        assert result.metrics["accuracy"] == 0.75
        assert result.model_path == "/tmp/model"
        assert result.duration_seconds == 120.5


# ---------------------------------------------------------------------------
# BaseEvaluator tests
# ---------------------------------------------------------------------------


class TestBaseEvaluator:
    """Tests for the BaseEvaluator ABC."""

    def test_format_results_produces_table(self) -> None:
        from rich.table import Table

        from forgeml.evaluation.base import BaseEvaluator
        from forgeml.evaluation.results import EvalResult

        # Create a concrete subclass for testing
        class MockEvaluator(BaseEvaluator):
            @property
            def name(self) -> str:
                return "mock"

            def evaluate(self, model_path: str, **kwargs) -> EvalResult:
                return EvalResult(task_name="mock")

        evaluator = MockEvaluator()
        result = EvalResult(
            task_name="test-eval",
            metrics={"perplexity": 5.1234, "accuracy": 0.85},
            model_path="/tmp/model",
            duration_seconds=30.0,
        )
        table = evaluator.format_results(result)
        assert isinstance(table, Table)


# ---------------------------------------------------------------------------
# LMEvalEvaluator tests (mocked)
# ---------------------------------------------------------------------------


class TestLMEvalEvaluator:
    """Tests for the lm-eval-harness evaluator."""

    def test_name(self) -> None:
        from forgeml.evaluation.lm_eval import LMEvalEvaluator

        evaluator = LMEvalEvaluator()
        assert evaluator.name == "lm-eval"

    def test_evaluate_raises_without_lm_eval(self) -> None:
        from forgeml.evaluation.lm_eval import LMEvalEvaluator
        from forgeml.exceptions import EvaluationError

        evaluator = LMEvalEvaluator()
        with patch("forgeml.evaluation.lm_eval._check_lm_eval_available", return_value=False):
            with pytest.raises(EvaluationError, match="not installed"):
                evaluator.evaluate("/tmp/model", tasks=["arc_challenge"])

    def test_evaluate_raises_without_tasks(self) -> None:
        from forgeml.evaluation.lm_eval import LMEvalEvaluator
        from forgeml.exceptions import EvaluationError

        evaluator = LMEvalEvaluator()
        with patch("forgeml.evaluation.lm_eval._check_lm_eval_available", return_value=True):
            with pytest.raises(EvaluationError, match="No evaluation tasks"):
                evaluator.evaluate("/tmp/model", tasks=[])

    def test_evaluate_with_mocked_lm_eval(self) -> None:
        from forgeml.evaluation.lm_eval import LMEvalEvaluator

        evaluator = LMEvalEvaluator()
        mock_results = {
            "results": {
                "arc_challenge": {
                    "acc": 0.75,
                    "acc_norm": 0.78,
                    "alias": "arc_challenge",
                },
            },
        }

        mock_lm_eval = MagicMock()
        mock_lm_eval.simple_evaluate.return_value = mock_results

        with (
            patch("forgeml.evaluation.lm_eval._check_lm_eval_available", return_value=True),
            patch.dict("sys.modules", {"lm_eval": mock_lm_eval}),
        ):
            result = evaluator.evaluate("/tmp/model", tasks=["arc_challenge"])

        assert "arc_challenge/acc" in result.metrics
        assert result.metrics["arc_challenge/acc"] == 0.75
        assert result.metrics["arc_challenge/acc_norm"] == 0.78
        assert result.model_path == "/tmp/model"
        assert result.duration_seconds >= 0

    def test_list_available_tasks_without_lm_eval(self) -> None:
        from forgeml.evaluation.lm_eval import list_available_tasks

        with patch("forgeml.evaluation.lm_eval._check_lm_eval_available", return_value=False):
            tasks = list_available_tasks()
            assert isinstance(tasks, list)
            assert len(tasks) > 0
            assert "arc_challenge" in tasks
            assert tasks == sorted(tasks)  # should be sorted


# ---------------------------------------------------------------------------
# _ensure_model_type tests
# ---------------------------------------------------------------------------


class TestEnsureModelType:
    """Tests for the _ensure_model_type helper that patches config.json."""

    def test_missing_model_type_inferred(self, tmp_path: Path) -> None:
        """config.json with architectures but no model_type gets patched."""
        import json

        from forgeml.evaluation.lm_eval import _ensure_model_type

        config = {"architectures": ["LlamaForCausalLM"], "hidden_size": 4096}
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")

        _ensure_model_type(str(tmp_path))

        patched = json.loads(config_path.read_text(encoding="utf-8"))
        assert patched["model_type"] == "llama"
        # Original keys preserved
        assert patched["hidden_size"] == 4096
        assert patched["architectures"] == ["LlamaForCausalLM"]

    def test_already_present(self, tmp_path: Path) -> None:
        """config.json that already has model_type is left unchanged."""
        import json

        from forgeml.evaluation.lm_eval import _ensure_model_type

        config = {
            "model_type": "mistral",
            "architectures": ["MistralForCausalLM"],
        }
        config_path = tmp_path / "config.json"
        original_text = json.dumps(config, indent=2, ensure_ascii=False) + "\n"
        config_path.write_text(original_text, encoding="utf-8")

        _ensure_model_type(str(tmp_path))

        assert config_path.read_text(encoding="utf-8") == original_text

    def test_no_architectures(self, tmp_path: Path) -> None:
        """config.json without architectures key does not crash or get patched."""
        import json

        from forgeml.evaluation.lm_eval import _ensure_model_type

        config = {"hidden_size": 4096}
        config_path = tmp_path / "config.json"
        original_text = json.dumps(config)
        config_path.write_text(original_text, encoding="utf-8")

        _ensure_model_type(str(tmp_path))

        patched = json.loads(config_path.read_text(encoding="utf-8"))
        assert "model_type" not in patched

    def test_nonlocal_path(self) -> None:
        """Non-existent path does not crash."""
        from forgeml.evaluation.lm_eval import _ensure_model_type

        _ensure_model_type("/nonexistent/path/that/does/not/exist")


# ---------------------------------------------------------------------------
# _detect_adapter_dir tests
# ---------------------------------------------------------------------------


class TestDetectAdapterDir:
    """Tests for the _detect_adapter_dir helper."""

    def test_detect_adapter_dir_found(self, tmp_path: Path) -> None:
        """Dir with adapter_config.json + no config.json → returns (base_model, path)."""
        import json

        from forgeml.evaluation.lm_eval import _detect_adapter_dir

        (tmp_path / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "unsloth/Llama-3.2-3B"}),
            encoding="utf-8",
        )

        result = _detect_adapter_dir(str(tmp_path))
        assert result is not None
        base_model, adapter_path = result
        assert base_model == "unsloth/Llama-3.2-3B"
        assert adapter_path == str(tmp_path)

    def test_detect_adapter_dir_full_model(self, tmp_path: Path) -> None:
        """Dir with adapter_config.json + config.json → returns None (full model)."""
        import json

        from forgeml.evaluation.lm_eval import _detect_adapter_dir

        (tmp_path / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "unsloth/Llama-3.2-3B"}),
            encoding="utf-8",
        )
        (tmp_path / "config.json").write_text(
            json.dumps({"model_type": "llama"}),
            encoding="utf-8",
        )

        result = _detect_adapter_dir(str(tmp_path))
        assert result is None

    def test_detect_adapter_dir_no_adapter(self, tmp_path: Path) -> None:
        """Dir with only config.json → returns None."""
        import json

        from forgeml.evaluation.lm_eval import _detect_adapter_dir

        (tmp_path / "config.json").write_text(
            json.dumps({"model_type": "llama"}),
            encoding="utf-8",
        )

        result = _detect_adapter_dir(str(tmp_path))
        assert result is None

    def test_detect_adapter_dir_missing_base_model(self, tmp_path: Path) -> None:
        """adapter_config.json without base_model_name_or_path → returns None."""
        import json

        from forgeml.evaluation.lm_eval import _detect_adapter_dir

        (tmp_path / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": 16}),
            encoding="utf-8",
        )

        result = _detect_adapter_dir(str(tmp_path))
        assert result is None

    def test_detect_adapter_dir_nonexistent_path(self) -> None:
        """Non-existent path → returns None."""
        from forgeml.evaluation.lm_eval import _detect_adapter_dir

        result = _detect_adapter_dir("/nonexistent/path/that/does/not/exist")
        assert result is None

    def test_evaluate_adapter_model_args(self, tmp_path: Path) -> None:
        """Verify model_args contains peft= when adapter detected."""
        import json

        from forgeml.evaluation.lm_eval import LMEvalEvaluator

        # Create adapter-only directory
        (tmp_path / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "meta-llama/Llama-3.2-3B"}),
            encoding="utf-8",
        )

        evaluator = LMEvalEvaluator()
        mock_results = {
            "results": {
                "arc_challenge": {"acc": 0.70, "alias": "arc_challenge"},
            },
        }

        mock_lm_eval = MagicMock()
        mock_lm_eval.simple_evaluate.return_value = mock_results

        with (
            patch("forgeml.evaluation.lm_eval._check_lm_eval_available", return_value=True),
            patch.dict("sys.modules", {"lm_eval": mock_lm_eval}),
        ):
            result = evaluator.evaluate(str(tmp_path), tasks=["arc_challenge"])

        # Check that simple_evaluate was called with peft= model_args
        call_kwargs = mock_lm_eval.simple_evaluate.call_args
        model_args = call_kwargs.kwargs.get("model_args") or call_kwargs[1].get("model_args")
        if model_args is None:
            # Positional args
            model_args = call_kwargs[0][1] if len(call_kwargs[0]) > 1 else None
        assert model_args is not None
        assert "peft=" in model_args
        assert "meta-llama/Llama-3.2-3B" in model_args
        assert str(tmp_path) in model_args


# ---------------------------------------------------------------------------
# GGUFPerplexityEvaluator tests (mocked)
# ---------------------------------------------------------------------------


class TestGGUFPerplexityEvaluator:
    """Tests for the GGUF perplexity evaluator."""

    def test_name(self) -> None:
        from forgeml.evaluation.perplexity import GGUFPerplexityEvaluator

        evaluator = GGUFPerplexityEvaluator()
        assert evaluator.name == "gguf-perplexity"


class TestParsePerplexityOutput:
    """Tests for perplexity output parsing."""

    def test_parse_final_estimate(self) -> None:
        from forgeml.evaluation.perplexity import _parse_perplexity_output

        stdout = "Final estimate: PPL = 5.1234 +/- 0.0567"
        metrics = _parse_perplexity_output(stdout)
        assert metrics["perplexity"] == pytest.approx(5.1234)
        assert metrics["perplexity_stderr"] == pytest.approx(0.0567)

    def test_parse_fallback_perplexity(self) -> None:
        from forgeml.evaluation.perplexity import _parse_perplexity_output

        stdout = "perplexity: 6.7890"
        metrics = _parse_perplexity_output(stdout)
        assert metrics["perplexity"] == pytest.approx(6.7890)

    def test_parse_with_tokens_per_second(self) -> None:
        from forgeml.evaluation.perplexity import _parse_perplexity_output

        stdout = "perplexity: 4.5\n128.3 tokens/s"
        metrics = _parse_perplexity_output(stdout)
        assert metrics["perplexity"] == pytest.approx(4.5)
        assert metrics["tokens_per_second"] == pytest.approx(128.3)

    def test_parse_empty_output_raises(self) -> None:
        from forgeml.evaluation.perplexity import _parse_perplexity_output
        from forgeml.exceptions import EvaluationError

        with pytest.raises(EvaluationError, match="Could not parse"):
            _parse_perplexity_output("no relevant data here")

    def test_parse_complete_final_estimate_stops_early(self) -> None:
        from forgeml.evaluation.perplexity import _parse_perplexity_output

        stdout = (
            "Loading model...\nperplexity: 10.0\nFinal estimate: PPL = 5.0000 +/- 0.1000\nDone."
        )
        metrics = _parse_perplexity_output(stdout)
        # Final estimate takes precedence
        assert metrics["perplexity"] == pytest.approx(5.0)
        assert metrics["perplexity_stderr"] == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# Comparison table tests (mocked)
# ---------------------------------------------------------------------------


class TestCompareModels:
    """Tests for the GGUF model comparison functionality."""

    def test_compare_no_models_raises(self) -> None:
        from forgeml.evaluation.perplexity import compare_models
        from forgeml.exceptions import EvaluationError

        with pytest.raises(EvaluationError, match="No model paths"):
            compare_models([])

    def test_compare_single_model_raises(self) -> None:
        from forgeml.evaluation.perplexity import compare_models
        from forgeml.exceptions import EvaluationError

        with pytest.raises(EvaluationError, match="At least 2"):
            compare_models(["/tmp/model.gguf"])
