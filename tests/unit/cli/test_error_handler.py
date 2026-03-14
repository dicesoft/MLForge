"""Tests for @handle_errors decorator and ForgeError.to_dict()."""

from __future__ import annotations

import json

import pytest

from forgeml.cli._error_handler import _emit_error, handle_errors
from forgeml.exceptions import BackendError, ConfigError, ForgeError


class TestForgeErrorToDict:
    """Tests for ForgeError.to_dict()."""

    def test_base_error(self):
        err = ForgeError("something went wrong")
        d = err.to_dict()
        assert d == {
            "error": True,
            "code": 1,
            "type": "ForgeError",
            "message": "something went wrong",
        }

    def test_config_error(self):
        err = ConfigError("bad config")
        d = err.to_dict()
        assert d["code"] == 2
        assert d["type"] == "ConfigError"
        assert d["message"] == "bad config"
        assert d["error"] is True

    def test_backend_error(self):
        err = BackendError("gpu exploded")
        d = err.to_dict()
        assert d["code"] == 3
        assert d["type"] == "BackendError"

    def test_custom_exit_code(self):
        err = ForgeError("custom", exit_code=99)
        d = err.to_dict()
        assert d["code"] == 99


class TestEmitError:
    """Tests for _emit_error()."""

    def test_writes_json_to_stderr(self, capsys):
        _emit_error(2, "ConfigError", "bad config")
        captured = capsys.readouterr()
        assert captured.out == ""
        data = json.loads(captured.err)
        assert data["error"] is True
        assert data["code"] == 2
        assert data["type"] == "ConfigError"
        assert data["message"] == "bad config"


class TestHandleErrors:
    """Tests for @handle_errors decorator."""

    def test_no_json_mode_passes_through(self):
        """When json_mode is False, exceptions pass through unchanged."""
        from forgeml.cli import callbacks

        callbacks.json_mode = False

        @handle_errors
        def failing():
            raise ConfigError("test")

        with pytest.raises(ConfigError):
            failing()

    def test_json_mode_catches_forge_error(self, capsys):
        """When json_mode is True, ForgeError is caught and emitted as JSON."""
        from forgeml.cli import callbacks

        callbacks.json_mode = True

        @handle_errors
        def failing():
            raise ConfigError("bad config")

        with pytest.raises(SystemExit) as exc_info:
            failing()

        assert exc_info.value.code == 2
        captured = capsys.readouterr()
        data = json.loads(captured.err)
        assert data["error"] is True
        assert data["code"] == 2
        assert data["type"] == "ConfigError"

    def test_json_mode_catches_general_exception(self, capsys):
        """General exceptions get exit code 1."""
        from forgeml.cli import callbacks

        callbacks.json_mode = True

        @handle_errors
        def failing():
            raise ValueError("oops")

        with pytest.raises(SystemExit) as exc_info:
            failing()

        assert exc_info.value.code == 1
        data = json.loads(capsys.readouterr().err)
        assert data["type"] == "ValueError"

    def test_system_exit_passes_through(self):
        """SystemExit should not be caught."""
        from forgeml.cli import callbacks

        callbacks.json_mode = True

        @handle_errors
        def exiting():
            raise SystemExit(42)

        with pytest.raises(SystemExit) as exc_info:
            exiting()

        assert exc_info.value.code == 42

    def test_success_passes_through(self):
        """Successful function calls return normally."""
        from forgeml.cli import callbacks

        callbacks.json_mode = True

        @handle_errors
        def success():
            return "ok"

        assert success() == "ok"

    def test_preserves_function_metadata(self):
        """@handle_errors preserves the wrapped function's name/docstring."""

        @handle_errors
        def my_command():
            """My docstring."""

        assert my_command.__name__ == "my_command"
        assert my_command.__doc__ == "My docstring."
