"""Tests for --non-interactive mode: callback state, CI detection."""

from __future__ import annotations

from forgeml.cli import callbacks


class TestNonInteractiveCallback:
    """Tests for non_interactive_callback() setting global state."""

    def test_callback_sets_true(self):
        """non_interactive_callback(True) sets non_interactive to True."""
        assert callbacks.non_interactive is False
        callbacks.non_interactive_callback(True)
        assert callbacks.non_interactive is True

    def test_callback_sets_false(self):
        """non_interactive_callback(False) sets non_interactive to False."""
        callbacks.non_interactive = True
        callbacks.non_interactive_callback(False)
        # Without CI env var, should be False
        assert callbacks.non_interactive is False


class TestCIDetection:
    """Tests for automatic CI environment detection."""

    def test_ci_true_auto_enables(self, monkeypatch):
        """CI=true auto-enables non_interactive."""
        monkeypatch.setenv("CI", "true")
        callbacks.non_interactive_callback(False)
        assert callbacks.non_interactive is True

    def test_ci_1_auto_enables(self, monkeypatch):
        """CI=1 auto-enables non_interactive."""
        monkeypatch.setenv("CI", "1")
        callbacks.non_interactive_callback(False)
        assert callbacks.non_interactive is True

    def test_ci_yes_auto_enables(self, monkeypatch):
        """CI=yes auto-enables non_interactive."""
        monkeypatch.setenv("CI", "yes")
        callbacks.non_interactive_callback(False)
        assert callbacks.non_interactive is True

    def test_ci_uppercase_true(self, monkeypatch):
        """CI=TRUE (uppercase) auto-enables non_interactive."""
        monkeypatch.setenv("CI", "TRUE")
        callbacks.non_interactive_callback(False)
        assert callbacks.non_interactive is True

    def test_ci_not_set_no_auto_enable(self, monkeypatch):
        """Without CI env var, non_interactive stays as set by flag."""
        monkeypatch.delenv("CI", raising=False)
        callbacks.non_interactive_callback(False)
        assert callbacks.non_interactive is False

    def test_ci_empty_no_auto_enable(self, monkeypatch):
        """CI="" does not auto-enable non_interactive."""
        monkeypatch.setenv("CI", "")
        callbacks.non_interactive_callback(False)
        assert callbacks.non_interactive is False

    def test_ci_false_no_auto_enable(self, monkeypatch):
        """CI=false does not auto-enable non_interactive."""
        monkeypatch.setenv("CI", "false")
        callbacks.non_interactive_callback(False)
        assert callbacks.non_interactive is False

    def test_explicit_flag_plus_ci(self, monkeypatch):
        """Explicit --non-interactive flag combined with CI=true both set True."""
        monkeypatch.setenv("CI", "true")
        callbacks.non_interactive_callback(True)
        assert callbacks.non_interactive is True


class TestConfigCommandGuard:
    """Test that config_cmd rejects non-interactive mode."""

    def test_config_command_rejects_non_interactive(self):
        """config_command raises Exit when non_interactive is True."""
        from unittest.mock import MagicMock

        import pytest
        from click.exceptions import Exit

        from forgeml.cli.config_cmd import config_command

        callbacks.non_interactive = True
        # config_main now requires a typer.Context; mock it with no subcommand
        ctx = MagicMock()
        ctx.invoked_subcommand = None
        with pytest.raises(Exit) as exc_info:
            config_command(ctx)
        assert exc_info.value.exit_code == 2
