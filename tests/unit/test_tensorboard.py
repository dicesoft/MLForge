"""Regression tests for TensorBoard path resolution."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from forgeml.config.models import MonitoringConfig, OutputConfig


class TestOutputConfigPathResolution:
    """Ensure OutputConfig.dir is always resolved to an absolute path."""

    def test_relative_path_becomes_absolute(self) -> None:
        cfg = OutputConfig(dir="./relative/output")
        assert os.path.isabs(cfg.dir)

    def test_already_absolute_stays_absolute(self) -> None:
        abs_path = str(Path("/tmp/absolute/output").resolve())
        cfg = OutputConfig(dir=abs_path)
        assert cfg.dir == abs_path

    def test_dot_slash_prefix_resolved(self) -> None:
        cfg = OutputConfig(dir="./outputs/tinyllama")
        assert "./" not in cfg.dir
        assert os.path.isabs(cfg.dir)

    def test_default_dir_is_absolute(self) -> None:
        cfg = OutputConfig()
        assert os.path.isabs(cfg.dir)


class TestMonitoringConfigPathResolution:
    """Ensure MonitoringConfig.log_dir is resolved to absolute when set."""

    def test_relative_log_dir_becomes_absolute(self) -> None:
        cfg = MonitoringConfig(log_dir="./logs/tensorboard")
        assert cfg.log_dir is not None
        assert os.path.isabs(cfg.log_dir)

    def test_none_log_dir_stays_none(self) -> None:
        cfg = MonitoringConfig(log_dir=None)
        assert cfg.log_dir is None

    def test_default_log_dir_is_none(self) -> None:
        cfg = MonitoringConfig()
        assert cfg.log_dir is None

    def test_absolute_log_dir_stays_absolute(self) -> None:
        abs_path = str(Path("/tmp/logs").resolve())
        cfg = MonitoringConfig(log_dir=abs_path)
        assert cfg.log_dir == abs_path


class TestLaunchTensorboardPath:
    """Ensure launch_tensorboard passes an absolute path to subprocess."""

    def test_relative_path_resolved_before_subprocess(self) -> None:
        from forgeml.monitoring.tensorboard import launch_tensorboard

        captured_args: list[list[str]] = []

        def mock_popen(args: list[str], **kwargs: object) -> None:
            captured_args.append(args)
            raise FileNotFoundError("mock")

        with patch("forgeml.monitoring.tensorboard.subprocess.Popen", side_effect=mock_popen):
            with pytest.raises(RuntimeError, match="TensorBoard not found"):
                launch_tensorboard("./relative/logs")

        assert len(captured_args) == 1
        # --logdir is at index 4 in the command list
        logdir_arg = captured_args[0][4]
        assert os.path.isabs(logdir_arg), f"Expected absolute path, got: {logdir_arg}"
