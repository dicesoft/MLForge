"""Tests for JSONL progress emission in TrainingProgressDisplay."""

from __future__ import annotations

import json
import time
from io import StringIO
from unittest.mock import patch

import pytest

from forgeml.cli.console import TrainingProgressDisplay


class TestJSONLModeDetection:
    """Tests for JSONL mode detection logic."""

    def test_json_mode_enables_jsonl(self):
        """When json_mode is True, display uses JSONL mode."""
        from forgeml.cli import callbacks

        callbacks.json_mode = True
        display = TrainingProgressDisplay(total_steps=100, total_epochs=3)
        assert display._jsonl_mode is True

    def test_non_tty_enables_jsonl(self):
        """When stdout is not a TTY, display uses JSONL mode."""
        from forgeml.cli import callbacks

        callbacks.json_mode = False
        with patch("sys.stdout") as mock_stdout:
            mock_stdout.isatty.return_value = False
            display = TrainingProgressDisplay(total_steps=100, total_epochs=3)
            assert display._jsonl_mode is True

    def test_tty_without_json_mode_uses_rich(self):
        """When stdout is a TTY and json_mode is False, uses Rich display."""
        from forgeml.cli import callbacks

        callbacks.json_mode = False
        with patch("sys.stdout") as mock_stdout:
            mock_stdout.isatty.return_value = True
            display = TrainingProgressDisplay(total_steps=100, total_epochs=3)
            assert display._jsonl_mode is False


class TestJSONLEvents:
    """Tests for JSONL event emission."""

    @pytest.fixture(autouse=True)
    def _enable_json_mode(self):
        from forgeml.cli import callbacks

        callbacks.json_mode = True
        yield
        callbacks.json_mode = False

    def test_start_event(self):
        """start() emits a train_start event."""
        stderr = StringIO()
        display = TrainingProgressDisplay(total_steps=100, total_epochs=3)
        with patch("sys.stderr", stderr):
            display.start()

        line = stderr.getvalue().strip()
        data = json.loads(line)
        assert data["event"] == "train_start"
        assert data["total_steps"] == 100
        assert data["total_epochs"] == 3

    def test_stop_event(self):
        """stop() emits a train_end event."""
        stderr = StringIO()
        display = TrainingProgressDisplay(total_steps=100, total_epochs=3)
        display._current_step = 50
        with patch("sys.stderr", stderr):
            display.stop()

        line = stderr.getvalue().strip()
        data = json.loads(line)
        assert data["event"] == "train_end"
        assert data["final_step"] == 50

    def test_update_event(self):
        """update() emits a train_step event with metrics."""
        stderr = StringIO()
        display = TrainingProgressDisplay(total_steps=100, total_epochs=3)
        display._last_jsonl_time = 0.0  # Force emit by resetting rate limiter
        with patch("sys.stderr", stderr):
            display.update(step=10, epoch=1, loss=0.12345, learning_rate=2e-4)

        line = stderr.getvalue().strip()
        data = json.loads(line)
        assert data["event"] == "train_step"
        assert data["step"] == 10
        assert data["loss"] == 0.1235  # Rounded to 4 decimal places
        assert data["lr"] == 2e-4
        assert data["epoch"] == 1

    def test_update_minimal_fields(self):
        """update() with only step emits minimal event."""
        stderr = StringIO()
        display = TrainingProgressDisplay(total_steps=100, total_epochs=3)
        display._last_jsonl_time = 0.0
        with patch("sys.stderr", stderr):
            display.update(step=5)

        data = json.loads(stderr.getvalue().strip())
        assert data["event"] == "train_step"
        assert data["step"] == 5
        assert "loss" not in data
        assert "lr" not in data


class TestJSONLRateLimiting:
    """Tests for rate limiting of JSONL output."""

    @pytest.fixture(autouse=True)
    def _enable_json_mode(self):
        from forgeml.cli import callbacks

        callbacks.json_mode = True
        yield
        callbacks.json_mode = False

    def test_rate_limiting_suppresses_rapid_updates(self):
        """Rapid updates within 1 second should be suppressed."""
        stderr = StringIO()
        display = TrainingProgressDisplay(total_steps=100, total_epochs=3)
        display._last_jsonl_time = time.time()  # Just emitted

        with patch("sys.stderr", stderr):
            # This should be suppressed (within 1 second)
            display.update(step=1)
            display.update(step=2)
            display.update(step=3)

        # No output because all updates are within the rate limit window
        assert stderr.getvalue() == ""

    def test_rate_limiting_allows_after_interval(self):
        """Updates after 1 second interval should be emitted."""
        stderr = StringIO()
        display = TrainingProgressDisplay(total_steps=100, total_epochs=3)
        display._last_jsonl_time = 0.0  # Long ago — next update will emit

        with patch("sys.stderr", stderr):
            display.update(step=10)

        assert stderr.getvalue().strip() != ""
        data = json.loads(stderr.getvalue().strip())
        assert data["step"] == 10
