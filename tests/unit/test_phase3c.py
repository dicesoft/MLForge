"""Unit tests for Phase 3c — Cross-Cutting Infrastructure.

Tests OptunaConfig validation, OptunaSearchRunner, pipeline DAG topological
sort, expression evaluator, state tracking, DVC wrapper, Cleanlab
validation, and text augmentation.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


def _has_optuna() -> bool:
    """Check if optuna is available."""
    try:
        import optuna  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# OptunaConfig validation
# ---------------------------------------------------------------------------


class TestOptunaConfig:
    """Test OptunaConfig Pydantic model validation."""

    def test_defaults(self) -> None:
        from forgeml.config.models import OptunaConfig

        cfg = OptunaConfig()
        assert cfg.n_trials == 20
        assert cfg.direction == "minimize"
        assert cfg.metric == "eval_loss"
        assert cfg.sampler == "tpe"
        assert cfg.pruner == "median"
        assert cfg.timeout is None
        assert cfg.search_space == {}

    def test_custom_values(self) -> None:
        from forgeml.config.models import OptunaConfig

        cfg = OptunaConfig(
            n_trials=50,
            direction="maximize",
            metric="accuracy",
            sampler="random",
            pruner="hyperband",
            timeout=3600,
            search_space={"lr": {"type": "float", "low": 1e-5, "high": 1e-2}},
        )
        assert cfg.n_trials == 50
        assert cfg.direction == "maximize"
        assert cfg.timeout == 3600

    def test_invalid_n_trials(self) -> None:
        from forgeml.config.models import OptunaConfig

        with pytest.raises(ValueError, match="n_trials must be positive"):
            OptunaConfig(n_trials=0)

    def test_invalid_direction(self) -> None:
        from forgeml.config.models import OptunaConfig

        with pytest.raises(ValueError, match="direction must be one of"):
            OptunaConfig(direction="sideways")

    def test_invalid_sampler(self) -> None:
        from forgeml.config.models import OptunaConfig

        with pytest.raises(ValueError, match="sampler must be one of"):
            OptunaConfig(sampler="bayesian")

    def test_invalid_pruner(self) -> None:
        from forgeml.config.models import OptunaConfig

        with pytest.raises(ValueError, match="pruner must be one of"):
            OptunaConfig(pruner="aggressive")

    def test_invalid_timeout(self) -> None:
        from forgeml.config.models import OptunaConfig

        with pytest.raises(ValueError, match="timeout must be positive"):
            OptunaConfig(timeout=-1)

    def test_extra_fields_forbidden(self) -> None:
        from forgeml.config.models import OptunaConfig

        with pytest.raises(Exception):
            OptunaConfig(unknown_field="value")


class TestForgeConfigWithOptuna:
    """Test that ForgeConfig accepts the optional optuna field."""

    def test_forge_config_no_optuna(self) -> None:
        from forgeml.config.models import ForgeConfig

        cfg = ForgeConfig(
            task={"type": "text/chat"},
            model={"name": "test-model"},
        )
        assert cfg.optuna is None

    def test_forge_config_with_optuna(self) -> None:
        from forgeml.config.models import ForgeConfig

        cfg = ForgeConfig(
            task={"type": "text/chat"},
            model={"name": "test-model"},
            optuna={"n_trials": 10, "metric": "eval_loss"},
        )
        assert cfg.optuna is not None
        assert cfg.optuna.n_trials == 10


# ---------------------------------------------------------------------------
# OptunaSearchRunner (mocked)
# ---------------------------------------------------------------------------


class TestOptunaSearchRunner:
    """Test OptunaSearchRunner with mocked backend and optuna."""

    def _make_config(self) -> MagicMock:
        from forgeml.config.models import OptunaConfig

        config = MagicMock()
        config.optuna = OptunaConfig(
            n_trials=3,
            direction="minimize",
            metric="eval_loss",
            search_space={
                "learning_rate": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
            },
            sampler="tpe",
            pruner="median",
        )
        config.model_copy = MagicMock(return_value=config)
        config.training = MagicMock()
        config.lora = MagicMock()
        return config

    @patch("forgeml.search.optuna_runner.optuna", create=True)
    def test_runner_no_optuna_config(self, mock_optuna: MagicMock) -> None:
        from forgeml.exceptions import SearchError
        from forgeml.search.optuna_runner import OptunaSearchRunner

        config = MagicMock()
        config.optuna = None
        backend = MagicMock()

        with pytest.raises(SearchError, match="OptunaConfig is not set"):
            OptunaSearchRunner(backend, config)

    def test_suggest_param_float(self) -> None:
        from forgeml.search.optuna_runner import _suggest_param

        trial = MagicMock()
        trial.suggest_float.return_value = 0.001
        result = _suggest_param(trial, "lr", {"type": "float", "low": 1e-5, "high": 1e-2})
        assert result == 0.001
        trial.suggest_float.assert_called_once()

    def test_suggest_param_int(self) -> None:
        from forgeml.search.optuna_runner import _suggest_param

        trial = MagicMock()
        trial.suggest_int.return_value = 5
        result = _suggest_param(trial, "epochs", {"type": "int", "low": 1, "high": 10})
        assert result == 5
        trial.suggest_int.assert_called_once()

    def test_suggest_param_categorical(self) -> None:
        from forgeml.search.optuna_runner import _suggest_param

        trial = MagicMock()
        trial.suggest_categorical.return_value = "cosine"
        result = _suggest_param(
            trial, "scheduler", {"type": "categorical", "choices": ["cosine", "linear"]}
        )
        assert result == "cosine"

    def test_suggest_param_unsupported(self) -> None:
        from forgeml.exceptions import SearchError
        from forgeml.search.optuna_runner import _suggest_param

        trial = MagicMock()
        with pytest.raises(SearchError, match="Unsupported"):
            _suggest_param(trial, "x", {"type": "complex"})

    def test_suggest_param_categorical_empty(self) -> None:
        from forgeml.exceptions import SearchError
        from forgeml.search.optuna_runner import _suggest_param

        trial = MagicMock()
        with pytest.raises(SearchError, match="no choices"):
            _suggest_param(trial, "x", {"type": "categorical", "choices": []})

    @pytest.mark.skipif(
        not _has_optuna(), reason="optuna not installed"
    )
    def test_metric_alias_eval_to_val(self) -> None:
        """eval_accuracy should resolve to val_accuracy for ML backends."""
        from forgeml.config.models import OptunaConfig
        from forgeml.search.optuna_runner import OptunaSearchRunner

        config = MagicMock()
        config.optuna = OptunaConfig(
            n_trials=1,
            direction="maximize",
            metric="eval_accuracy",
            search_space={"learning_rate": {"type": "float", "low": 0.01, "high": 0.1}},
        )
        config.training = MagicMock()
        config.lora = MagicMock()
        config.model_copy = MagicMock(return_value=config)

        backend = MagicMock()
        # ML backend returns val_accuracy, not eval_accuracy
        train_result = MagicMock()
        train_result.metrics = {"val_accuracy": 0.95, "cv_accuracy_mean": 0.93}
        backend.train.return_value = train_result

        runner = OptunaSearchRunner(backend, config)
        result = runner.run(dataset=MagicMock(), run_id="test")

        assert result.completed_trials == 1
        assert result.best_value == 0.95

    @pytest.mark.skipif(
        not _has_optuna(), reason="optuna not installed"
    )
    def test_metric_alias_val_to_eval(self) -> None:
        """val_loss should resolve to eval_loss for LLM backends."""
        from forgeml.config.models import OptunaConfig
        from forgeml.search.optuna_runner import OptunaSearchRunner

        config = MagicMock()
        config.optuna = OptunaConfig(
            n_trials=1,
            direction="minimize",
            metric="val_loss",
            search_space={"learning_rate": {"type": "float", "low": 1e-5, "high": 1e-3}},
        )
        config.training = MagicMock()
        config.lora = MagicMock()
        config.model_copy = MagicMock(return_value=config)

        backend = MagicMock()
        train_result = MagicMock()
        train_result.metrics = {"eval_loss": 0.42}
        backend.train.return_value = train_result

        runner = OptunaSearchRunner(backend, config)
        result = runner.run(dataset=MagicMock(), run_id="test")

        assert result.completed_trials == 1
        assert result.best_value == 0.42


# ---------------------------------------------------------------------------
# Pipeline DAG — Topological sort
# ---------------------------------------------------------------------------


class TestPipelineDAG:
    """Test pipeline DAG topological sort."""

    def test_simple_linear_pipeline(self) -> None:
        from forgeml.config.pipeline import PipelineConfig
        from forgeml.pipeline.engine import topological_sort

        cfg = PipelineConfig(
            name="test",
            steps=[
                {"name": "a", "command": "train llm"},
                {"name": "b", "command": "eval llm", "depends_on": ["a"]},
                {"name": "c", "command": "convert gguf", "depends_on": ["b"]},
            ],
        )
        result = topological_sort(cfg)
        names = [s.name for s in result]
        assert names == ["a", "b", "c"]

    def test_diamond_dependency(self) -> None:
        from forgeml.config.pipeline import PipelineConfig
        from forgeml.pipeline.engine import topological_sort

        cfg = PipelineConfig(
            name="test",
            steps=[
                {"name": "a", "command": "prep"},
                {"name": "b", "command": "train", "depends_on": ["a"]},
                {"name": "c", "command": "eval", "depends_on": ["a"]},
                {"name": "d", "command": "publish", "depends_on": ["b", "c"]},
            ],
        )
        result = topological_sort(cfg)
        names = [s.name for s in result]
        assert names.index("a") < names.index("b")
        assert names.index("a") < names.index("c")
        assert names.index("b") < names.index("d")
        assert names.index("c") < names.index("d")

    def test_no_dependencies(self) -> None:
        from forgeml.config.pipeline import PipelineConfig
        from forgeml.pipeline.engine import topological_sort

        cfg = PipelineConfig(
            name="test",
            steps=[
                {"name": "a", "command": "x"},
                {"name": "b", "command": "y"},
                {"name": "c", "command": "z"},
            ],
        )
        result = topological_sort(cfg)
        assert len(result) == 3

    def test_circular_dependency_detected(self) -> None:
        from forgeml.config.pipeline import PipelineConfig
        from forgeml.exceptions import PipelineError
        from forgeml.pipeline.engine import topological_sort

        cfg = PipelineConfig(
            name="test",
            steps=[
                {"name": "a", "command": "x", "depends_on": ["b"]},
                {"name": "b", "command": "y", "depends_on": ["a"]},
            ],
        )
        with pytest.raises(PipelineError, match="Circular dependency"):
            topological_sort(cfg)

    def test_undefined_dependency(self) -> None:
        from forgeml.config.pipeline import PipelineConfig
        from forgeml.exceptions import PipelineError
        from forgeml.pipeline.engine import topological_sort

        cfg = PipelineConfig(
            name="test",
            steps=[
                {"name": "a", "command": "x", "depends_on": ["nonexistent"]},
            ],
        )
        with pytest.raises(PipelineError, match="undefined step"):
            topological_sort(cfg)

    def test_execution_plan(self) -> None:
        from forgeml.config.pipeline import PipelineConfig
        from forgeml.pipeline.engine import get_execution_plan

        cfg = PipelineConfig(
            name="test",
            steps=[
                {"name": "a", "command": "train llm"},
                {"name": "b", "command": "eval llm", "depends_on": ["a"]},
            ],
        )
        plan = get_execution_plan(cfg)
        assert len(plan) == 2
        assert plan[0]["name"] == "a"
        assert plan[1]["name"] == "b"

    def test_parallel_groups(self) -> None:
        from forgeml.config.pipeline import PipelineConfig
        from forgeml.pipeline.engine import get_parallel_groups

        cfg = PipelineConfig(
            name="test",
            steps=[
                {"name": "a", "command": "x"},
                {"name": "b", "command": "y"},
                {"name": "c", "command": "z", "depends_on": ["a", "b"]},
            ],
        )
        groups = get_parallel_groups(cfg)
        assert len(groups) == 2
        group1_names = {s.name for s in groups[0]}
        assert group1_names == {"a", "b"}
        assert groups[1][0].name == "c"


# ---------------------------------------------------------------------------
# Expression evaluator
# ---------------------------------------------------------------------------


class TestExpressionEvaluator:
    """Test the safe expression evaluator."""

    def test_simple_equality(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        assert evaluate("1 == 1") is True
        assert evaluate("1 == 2") is False

    def test_comparisons(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        assert evaluate("5 > 3") is True
        assert evaluate("5 < 3") is False
        assert evaluate("5 >= 5") is True
        assert evaluate("5 <= 4") is False
        assert evaluate("5 != 3") is True

    def test_boolean_logic(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        assert evaluate("True and True") is True
        assert evaluate("True and False") is False
        assert evaluate("True or False") is True
        assert evaluate("not False") is True

    def test_string_comparisons(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        assert evaluate("'hello' == 'hello'") is True
        assert evaluate("'hello' != 'world'") is True

    def test_variable_references(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        ctx = {"steps": {"train": {"exit_code": 0}}}
        assert evaluate("steps.train.exit_code == 0", ctx) is True
        assert evaluate("steps.train.exit_code != 0", ctx) is False

    def test_nested_variable_references(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        ctx = {"metrics": {"loss": 0.3}}
        assert evaluate("metrics.loss < 0.5", ctx) is True
        assert evaluate("metrics.loss > 0.5", ctx) is False

    def test_combined_conditions(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        ctx = {
            "steps": {
                "train": {"exit_code": 0},
                "eval": {"exit_code": 0},
            }
        }
        assert evaluate("steps.train.exit_code == 0 and steps.eval.exit_code == 0", ctx) is True

    def test_undefined_variable(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError, match="Undefined variable"):
            evaluate("unknown_var == 1")

    def test_undefined_attribute(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        ctx = {"steps": {}}
        with pytest.raises(ExpressionError, match="Undefined attribute"):
            evaluate("steps.nonexistent.exit_code == 0", ctx)

    def test_empty_expression(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError, match="Empty expression"):
            evaluate("")

    def test_invalid_syntax(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError, match="Invalid expression syntax"):
            evaluate("if True:")

    def test_none_literal(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        ctx = {"x": None}
        assert evaluate("x == None", ctx) is True

    def test_chained_comparisons(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        assert evaluate("1 < 2 < 3") is True
        assert evaluate("1 < 2 > 3") is False


# ---------------------------------------------------------------------------
# State tracking
# ---------------------------------------------------------------------------


class TestPipelineState:
    """Test pipeline state tracking."""

    def test_init_and_get_status(self, tmp_path: Path) -> None:
        from forgeml.pipeline.state import PipelineState, StepStatus

        state = PipelineState("test", tmp_path)
        state.init_step("train")
        assert state.get_status("train") == StepStatus.PENDING

    def test_lifecycle(self, tmp_path: Path) -> None:
        from forgeml.pipeline.state import PipelineState, StepStatus

        state = PipelineState("test", tmp_path)
        state.init_step("train")

        state.set_running("train")
        assert state.get_status("train") == StepStatus.RUNNING

        state.set_completed("train")
        assert state.get_status("train") == StepStatus.COMPLETED
        assert state.is_completed("train") is True

    def test_failed_state(self, tmp_path: Path) -> None:
        from forgeml.pipeline.state import PipelineState, StepStatus

        state = PipelineState("test", tmp_path)
        state.set_failed("train", exit_code=1, error="OOM")
        assert state.get_status("train") == StepStatus.FAILED
        info = state.get_step_info("train")
        assert info["error"] == "OOM"
        assert info["exit_code"] == 1

    def test_skipped_state(self, tmp_path: Path) -> None:
        from forgeml.pipeline.state import PipelineState, StepStatus

        state = PipelineState("test", tmp_path)
        state.set_skipped("train", reason="condition not met")
        assert state.get_status("train") == StepStatus.SKIPPED

    def test_save_and_load(self, tmp_path: Path) -> None:
        from forgeml.pipeline.state import PipelineState

        state = PipelineState("test", tmp_path)
        state.set_completed("step1")
        state.set_failed("step2", exit_code=1, error="error")
        state.save()

        state2 = PipelineState("test", tmp_path)
        loaded = state2.load()
        assert loaded is True
        assert state2.is_completed("step1") is True
        assert state2.get_step_info("step2")["error"] == "error"

    def test_reset(self, tmp_path: Path) -> None:
        from forgeml.pipeline.state import PipelineState, StepStatus

        state = PipelineState("test", tmp_path)
        state.set_completed("step1")
        state.set_completed("step2")
        state.reset()
        assert state.get_status("step1") == StepStatus.PENDING
        assert state.get_status("step2") == StepStatus.PENDING

    def test_get_context(self, tmp_path: Path) -> None:
        from forgeml.pipeline.state import PipelineState

        state = PipelineState("test", tmp_path)
        state.set_completed("train", exit_code=0)
        ctx = state.get_context()
        assert ctx["steps"]["train"]["exit_code"] == 0
        assert ctx["steps"]["train"]["status"] == "completed"

    def test_load_no_file(self, tmp_path: Path) -> None:
        from forgeml.pipeline.state import PipelineState

        state = PipelineState("test", tmp_path / "nonexistent")
        assert state.load() is False


# ---------------------------------------------------------------------------
# DVC wrapper (mocked)
# ---------------------------------------------------------------------------


class TestDVCWrapper:
    """Test DVC thin wrapper with mocked subprocess."""

    def test_check_dvc_not_installed(self) -> None:
        from forgeml.data.versioning import _check_dvc_installed
        from forgeml.exceptions import DataPipelineError

        with patch("shutil.which", return_value=None):
            with pytest.raises(DataPipelineError, match="DVC is not installed"):
                _check_dvc_installed()

    def test_check_dvc_installed(self) -> None:
        from forgeml.data.versioning import _check_dvc_installed

        with patch("shutil.which", return_value="/usr/bin/dvc"):
            path = _check_dvc_installed()
            assert path == "/usr/bin/dvc"

    @patch("forgeml.data.versioning.subprocess.run")
    @patch("forgeml.data.versioning._check_dvc_installed", return_value="/usr/bin/dvc")
    def test_init(self, mock_check: MagicMock, mock_run: MagicMock, tmp_path: Path) -> None:
        from forgeml.data.versioning import init

        mock_run.return_value = MagicMock(returncode=0, stdout="Initialized DVC", stderr="")
        result = init(tmp_path)
        assert result["status"] == "ok"
        mock_run.assert_called_once()

    @patch("forgeml.data.versioning.subprocess.run")
    @patch("forgeml.data.versioning._check_dvc_installed", return_value="/usr/bin/dvc")
    def test_add(self, mock_check: MagicMock, mock_run: MagicMock, tmp_path: Path) -> None:
        from forgeml.data.versioning import add

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        result = add(["data/"], tmp_path)
        assert result["status"] == "ok"
        assert "data/" in result["paths"]

    @patch("forgeml.data.versioning.subprocess.run")
    @patch("forgeml.data.versioning._check_dvc_installed", return_value="/usr/bin/dvc")
    def test_run_dvc_failure(self, mock_check: MagicMock, mock_run: MagicMock) -> None:
        from forgeml.data.versioning import _run_dvc
        from forgeml.exceptions import DataPipelineError

        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="Error occurred")
        with pytest.raises(DataPipelineError, match="DVC command failed"):
            _run_dvc(["status"])


# ---------------------------------------------------------------------------
# Cleanlab validation (mocked)
# ---------------------------------------------------------------------------


class TestCleanlabValidation:
    """Test Cleanlab data validation with mocked cleanlab."""

    def test_find_label_issues_import_error(self) -> None:
        import numpy as np

        from forgeml.exceptions import DataPipelineError

        labels = np.array([0, 1, 0, 1])
        pred_probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])

        with patch.dict("sys.modules", {"cleanlab": None, "cleanlab.filter": None}):
            from forgeml.data import cleanlab_validation

            # Force re-import to trigger ImportError
            with pytest.raises((DataPipelineError, ImportError)):
                cleanlab_validation.find_label_issues(labels, pred_probs)

    def test_validation_result_defaults(self) -> None:
        from forgeml.data.cleanlab_validation import ValidationResult

        result = ValidationResult()
        assert result.label_issues == []
        assert result.near_duplicates == []
        assert result.outlier_indices == []
        assert result.overall_quality_score == 1.0
        assert result.num_samples == 0


# ---------------------------------------------------------------------------
# Text augmentation
# ---------------------------------------------------------------------------


class TestTextAugmentation:
    """Test text augmentation via nlpaug."""

    def test_empty_methods_returns_original(self) -> None:
        from forgeml.data.augmentation import apply_text_augmentation

        text = "Hello world"
        result = apply_text_augmentation(text, {"methods": []})
        assert result == text

    def test_no_methods_returns_original(self) -> None:
        from forgeml.data.augmentation import apply_text_augmentation

        text = "Hello world"
        result = apply_text_augmentation(text, {})
        assert result == text

    def test_nlpaug_import_error(self) -> None:
        from forgeml.exceptions import DataPipelineError

        with patch.dict("sys.modules", {"nlpaug": None, "nlpaug.augmenter.word": None}):
            from forgeml.data import augmentation

            with pytest.raises((DataPipelineError, ImportError)):
                augmentation.apply_text_augmentation(
                    "Hello world",
                    {"methods": ["synonym_replacement"]},
                )

    def test_unknown_method_skipped(self) -> None:
        """Unknown augmentation methods should be silently skipped."""
        mock_naw = MagicMock()

        with patch.dict("sys.modules", {"nlpaug.augmenter.word": mock_naw}):
            from forgeml.data.augmentation import _get_text_augmenter

            result = _get_text_augmenter(mock_naw, "nonexistent_method", 0.5)
            assert result is None


# ---------------------------------------------------------------------------
# PipelineConfig validation
# ---------------------------------------------------------------------------


class TestPipelineConfig:
    """Test PipelineConfig Pydantic model validation."""

    def test_defaults(self) -> None:
        from forgeml.config.pipeline import PipelineConfig

        cfg = PipelineConfig()
        assert cfg.name == "pipeline"
        assert cfg.steps == []
        assert cfg.variables == {}

    def test_duplicate_step_names(self) -> None:
        from forgeml.config.pipeline import PipelineConfig

        with pytest.raises(ValueError, match="Duplicate step names"):
            PipelineConfig(
                name="test",
                steps=[
                    {"name": "a", "command": "x"},
                    {"name": "a", "command": "y"},
                ],
            )

    def test_empty_step_name(self) -> None:
        from forgeml.config.pipeline import PipelineStep

        with pytest.raises(ValueError, match="must not be empty"):
            PipelineStep(name="", command="train")

    def test_step_timeout_validation(self) -> None:
        from forgeml.config.pipeline import PipelineStep

        with pytest.raises(ValueError, match="timeout must be positive"):
            PipelineStep(name="a", command="x", timeout=-5)

    def test_extra_fields_forbidden(self) -> None:
        from forgeml.config.pipeline import PipelineConfig

        with pytest.raises(Exception):
            PipelineConfig(name="test", unknown="value")


# ---------------------------------------------------------------------------
# Exception types
# ---------------------------------------------------------------------------


class TestExceptionTypes:
    """Test new exception types."""

    def test_search_error(self) -> None:
        from forgeml.exceptions import ForgeError, SearchError

        err = SearchError("search failed")
        assert isinstance(err, ForgeError)
        assert err.exit_code == 12
        assert str(err) == "search failed"

    def test_pipeline_error(self) -> None:
        from forgeml.exceptions import ForgeError, PipelineError

        err = PipelineError("pipe broke")
        assert isinstance(err, ForgeError)
        assert err.exit_code == 13
        assert str(err) == "pipe broke"
