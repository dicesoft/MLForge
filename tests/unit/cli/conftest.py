"""Shared fixtures for CLI unit tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def reset_cli_state():
    """Reset global CLI state between tests."""
    from forgeml.cli import callbacks

    callbacks.json_mode = False
    callbacks.non_interactive = False
    callbacks.verbosity = 0
    callbacks.quiet = False
    yield
    callbacks.json_mode = False
    callbacks.non_interactive = False
    callbacks.verbosity = 0
    callbacks.quiet = False
