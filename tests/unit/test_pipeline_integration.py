"""Integration tests for the pipeline runner.

Tests dry-run execution plan display, circular dependency detection,
step execution with mocked subprocess, and resume functionality.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestPipelineDryRun:
    """Test pipeline dry-run shows execution plan."""

    def test_dry_run_returns_ordered_plan(self) -> None:
        from forgeml.config.pipeline import PipelineConfig
        from forgeml.pipeline.engine import get_execution_plan

        cfg = PipelineConfig(
            name="integration-test",
            steps=[
                {"name": "prepare", "command": "data prepare", "args": ["--config", "f.yaml"]},
                {
                    "name": "train",
                    "command": "train llm",
                    "args": ["--config", "f.yaml"],
                    "depends_on": ["prepare"],
                },
                {
                    "name": "eval",
                    "command": "eval llm",
                    "depends_on": ["train"],
                    "when": "steps.train.exit_code == 0",
                },
            ],
        )
        plan = get_execution_plan(cfg)
        assert len(plan) == 3
        assert plan[0]["name"] == "prepare"
        assert plan[1]["name"] == "train"
        assert plan[2]["name"] == "eval"
        assert plan[2]["when"] == "steps.train.exit_code == 0"

    def test_dry_run_with_variables(self) -> None:
        from forgeml.config.pipeline import PipelineConfig
        from forgeml.pipeline.engine import get_execution_plan

        cfg = PipelineConfig(
            name="test",
            variables={"model_dir": "./output"},
            steps=[
                {"name": "train", "command": "train llm"},
                {
                    "name": "convert",
                    "command": "convert gguf",
                    "args": ["--model", "${model_dir}"],
                    "depends_on": ["train"],
                },
            ],
        )
        plan = get_execution_plan(cfg)
        assert len(plan) == 2
        # Variables should be in args (substitution at execution time)
        assert "${model_dir}" in plan[1]["args"]


class TestCircularDependencyDetection:
    """Test that circular dependencies are properly detected."""

    def test_simple_cycle(self) -> None:
        from forgeml.config.pipeline import PipelineConfig
        from forgeml.exceptions import PipelineError
        from forgeml.pipeline.engine import topological_sort

        cfg = PipelineConfig(
            name="cycle-test",
            steps=[
                {"name": "a", "command": "x", "depends_on": ["b"]},
                {"name": "b", "command": "y", "depends_on": ["a"]},
            ],
        )
        with pytest.raises(PipelineError, match="Circular dependency"):
            topological_sort(cfg)

    def test_three_node_cycle(self) -> None:
        from forgeml.config.pipeline import PipelineConfig
        from forgeml.exceptions import PipelineError
        from forgeml.pipeline.engine import topological_sort

        cfg = PipelineConfig(
            name="cycle-test",
            steps=[
                {"name": "a", "command": "x", "depends_on": ["c"]},
                {"name": "b", "command": "y", "depends_on": ["a"]},
                {"name": "c", "command": "z", "depends_on": ["b"]},
            ],
        )
        with pytest.raises(PipelineError, match="Circular dependency"):
            topological_sort(cfg)

    def test_self_dependency(self) -> None:
        from forgeml.config.pipeline import PipelineConfig
        from forgeml.exceptions import PipelineError
        from forgeml.pipeline.engine import topological_sort

        cfg = PipelineConfig(
            name="self-dep",
            steps=[
                {"name": "a", "command": "x", "depends_on": ["a"]},
            ],
        )
        with pytest.raises(PipelineError, match="Circular dependency"):
            topological_sort(cfg)


class TestStepExecution:
    """Test step execution with mocked subprocess."""

    @patch("forgeml.pipeline.executor.shutil.which", return_value="/usr/bin/forge")
    @patch("forgeml.pipeline.executor.subprocess.run")
    def test_successful_step(
        self,
        mock_run: MagicMock,
        mock_which: MagicMock,
        tmp_path: Path,
    ) -> None:
        from forgeml.config.pipeline import PipelineStep
        from forgeml.pipeline.executor import execute_step
        from forgeml.pipeline.state import PipelineState

        mock_run.return_value = MagicMock(returncode=0, stdout="OK", stderr="")

        step = PipelineStep(name="train", command="train llm", args=["--config", "f.yaml"])
        state = PipelineState("test", tmp_path)

        result = execute_step(step, state, variables={})
        assert result is True
        assert state.is_completed("train")

    @patch("forgeml.pipeline.executor.shutil.which", return_value="/usr/bin/forge")
    @patch("forgeml.pipeline.executor.subprocess.run")
    def test_failed_step(
        self,
        mock_run: MagicMock,
        mock_which: MagicMock,
        tmp_path: Path,
    ) -> None:
        from forgeml.config.pipeline import PipelineStep
        from forgeml.pipeline.executor import execute_step
        from forgeml.pipeline.state import PipelineState, StepStatus

        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="OOM error")

        step = PipelineStep(name="train", command="train llm")
        state = PipelineState("test", tmp_path)

        result = execute_step(step, state, variables={})
        assert result is False
        assert state.get_status("train") == StepStatus.FAILED

    @patch("forgeml.pipeline.executor.shutil.which", return_value="/usr/bin/forge")
    @patch("forgeml.pipeline.executor.subprocess.run")
    def test_step_with_timeout(
        self,
        mock_run: MagicMock,
        mock_which: MagicMock,
        tmp_path: Path,
    ) -> None:
        import subprocess

        from forgeml.config.pipeline import PipelineStep
        from forgeml.pipeline.executor import execute_step
        from forgeml.pipeline.state import PipelineState, StepStatus

        mock_run.side_effect = subprocess.TimeoutExpired(cmd="forge", timeout=10)

        step = PipelineStep(name="train", command="train llm", timeout=10)
        state = PipelineState("test", tmp_path)

        result = execute_step(step, state, variables={})
        assert result is False
        assert state.get_status("train") == StepStatus.FAILED

    @patch("forgeml.pipeline.executor.shutil.which", return_value="/usr/bin/forge")
    def test_step_dry_run(self, mock_which: MagicMock, tmp_path: Path) -> None:
        from forgeml.config.pipeline import PipelineStep
        from forgeml.pipeline.executor import execute_step
        from forgeml.pipeline.state import PipelineState

        step = PipelineStep(name="train", command="train llm")
        state = PipelineState("test", tmp_path)

        result = execute_step(step, state, variables={}, dry_run=True)
        assert result is True

    def test_step_when_condition_false(self, tmp_path: Path) -> None:
        from forgeml.config.pipeline import PipelineStep
        from forgeml.pipeline.executor import execute_step
        from forgeml.pipeline.state import PipelineState, StepStatus

        step = PipelineStep(
            name="eval",
            command="eval llm",
            when="steps.train.exit_code == 0",
        )
        state = PipelineState("test", tmp_path)
        state.set_failed("train", exit_code=1)

        result = execute_step(step, state, variables={})
        assert result is True  # Skipped counts as success
        assert state.get_status("eval") == StepStatus.SKIPPED

    @patch("forgeml.pipeline.executor.shutil.which", return_value="/usr/bin/forge")
    def test_variable_substitution(self, mock_which: MagicMock) -> None:
        from forgeml.config.pipeline import PipelineStep
        from forgeml.pipeline.executor import _build_command

        step = PipelineStep(
            name="convert",
            command="convert gguf",
            args=["--model", "${model_dir}"],
        )
        cmd = _build_command(step, {"model_dir": "./output"})
        assert "--model" in cmd
        assert "./output" in cmd
        assert "${model_dir}" not in cmd


class TestPipelineResume:
    """Test pipeline resume functionality."""

    @patch("forgeml.pipeline.executor.shutil.which", return_value="/usr/bin/forge")
    @patch("forgeml.pipeline.executor.subprocess.run")
    def test_resume_skips_completed(
        self,
        mock_run: MagicMock,
        mock_which: MagicMock,
        tmp_path: Path,
    ) -> None:
        from forgeml.config.pipeline import PipelineConfig
        from forgeml.pipeline.executor import run_pipeline
        from forgeml.pipeline.state import PipelineState

        # Pre-set step1 as completed
        state = PipelineState("test", tmp_path)
        state.set_completed("step1")
        state.save()

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cfg = PipelineConfig(
            name="test",
            steps=[
                {"name": "step1", "command": "train llm"},
                {"name": "step2", "command": "eval llm", "depends_on": ["step1"]},
            ],
        )

        result_state = run_pipeline(cfg, str(tmp_path), resume=True)

        # step1 should not have been re-executed, only step2
        # subprocess.run should have been called once (for step2 only)
        assert mock_run.call_count == 1
        assert result_state.is_completed("step1")
        assert result_state.is_completed("step2")

    @patch("forgeml.pipeline.executor.shutil.which", return_value="/usr/bin/forge")
    @patch("forgeml.pipeline.executor.subprocess.run")
    def test_single_step_execution(
        self,
        mock_run: MagicMock,
        mock_which: MagicMock,
        tmp_path: Path,
    ) -> None:
        from forgeml.config.pipeline import PipelineConfig
        from forgeml.pipeline.executor import run_pipeline

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cfg = PipelineConfig(
            name="test",
            steps=[
                {"name": "step1", "command": "train llm"},
                {"name": "step2", "command": "eval llm", "depends_on": ["step1"]},
            ],
        )

        run_pipeline(cfg, str(tmp_path), single_step="step2")
        assert mock_run.call_count == 1

    def test_single_step_not_found(self, tmp_path: Path) -> None:
        from forgeml.config.pipeline import PipelineConfig
        from forgeml.exceptions import PipelineError
        from forgeml.pipeline.executor import run_pipeline

        cfg = PipelineConfig(
            name="test",
            steps=[
                {"name": "step1", "command": "train llm"},
            ],
        )

        with pytest.raises(PipelineError, match="not found"):
            run_pipeline(cfg, str(tmp_path), single_step="nonexistent")
