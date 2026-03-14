"""Tests for JSON output mode: json_output(), json_callback(), Rich suppression."""

from __future__ import annotations

import io
import json

from forgeml.cli import callbacks
from forgeml.cli.console import json_output


class TestJsonOutput:
    """Tests for the json_output() helper."""

    def test_json_output_to_stdout(self, capsys):
        """json_output() writes valid JSON to stdout."""
        data = {"status": "success", "value": 42}
        json_output(data)
        captured = capsys.readouterr()
        parsed = json.loads(captured.out)
        assert parsed == data

    def test_json_output_to_file(self):
        """json_output() writes to a custom file object."""
        buf = io.StringIO()
        data = {"key": "value"}
        json_output(data, file=buf)
        buf.seek(0)
        parsed = json.loads(buf.read())
        assert parsed == data

    def test_json_output_default_str(self, capsys):
        """json_output() uses default=str for non-serializable types."""
        from pathlib import Path

        data = {"path": Path("/some/path")}
        json_output(data)
        captured = capsys.readouterr()
        parsed = json.loads(captured.out)
        assert parsed["path"] == str(Path("/some/path"))

    def test_json_output_indent(self, capsys):
        """json_output() produces indented output."""
        json_output({"a": 1})
        captured = capsys.readouterr()
        assert "  " in captured.out  # indented


class TestJsonCallback:
    """Tests for json_callback() setting global state."""

    def test_json_callback_sets_true(self):
        """json_callback(True) sets json_mode to True."""
        assert callbacks.json_mode is False
        callbacks.json_callback(True)
        assert callbacks.json_mode is True

    def test_json_callback_sets_false(self):
        """json_callback(False) sets json_mode to False."""
        callbacks.json_mode = True
        callbacks.json_callback(False)
        assert callbacks.json_mode is False


class TestRichSuppression:
    """Tests that Rich output functions are suppressed when json_mode is active."""

    def test_success_suppressed_in_json_mode(self, capsys):
        """success() produces no output when json_mode is True."""
        from forgeml.cli.console import success

        callbacks.json_mode = True
        success("should not appear")
        captured = capsys.readouterr()
        assert "should not appear" not in captured.out

    def test_warning_suppressed_in_json_mode(self, capsys):
        """warning() produces no output when json_mode is True."""
        from forgeml.cli.console import warning

        callbacks.json_mode = True
        warning("should not appear")
        captured = capsys.readouterr()
        assert "should not appear" not in captured.out

    def test_info_suppressed_in_json_mode(self, capsys):
        """info() produces no output when json_mode is True."""
        from forgeml.cli.console import info

        callbacks.json_mode = True
        info("should not appear")
        captured = capsys.readouterr()
        assert "should not appear" not in captured.out

    def test_error_not_suppressed_in_json_mode(self, capsys):
        """error() still prints to stderr even in json_mode."""
        from forgeml.cli.console import error

        callbacks.json_mode = True
        error("important error")
        captured = capsys.readouterr()
        # error() writes to stderr via Rich Console
        assert "important error" in captured.err

    def test_success_shows_in_normal_mode(self, capsys):
        """success() produces output when json_mode is False."""
        from forgeml.cli.console import success

        callbacks.json_mode = False
        success("visible message")
        captured = capsys.readouterr()
        assert "visible message" in captured.out
