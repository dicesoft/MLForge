"""Shared CLI callbacks — version, verbosity, color control, JSON & non-interactive modes."""

from __future__ import annotations

import typer

from forgeml import __version__
from forgeml.cli.console import set_no_color

# Global verbosity level (0=normal, 1=-v, 2=-vv)
verbosity: int = 0
quiet: bool = False

# Agent-friendly flags
json_mode: bool = False
non_interactive: bool = False


def version_callback(value: bool) -> None:
    """Print version and exit.

    Args:
        value: True if --version was passed.
    """
    if value:
        typer.echo(f"forgeml {__version__}")
        raise typer.Exit()


def verbose_callback(value: int) -> None:
    """Set verbosity level.

    Args:
        value: Number of -v flags (0, 1, or 2).
    """
    global verbosity
    verbosity = value


def quiet_callback(value: bool) -> None:
    """Set quiet mode (errors only).

    Args:
        value: True if --quiet was passed.
    """
    global quiet
    quiet = value


def no_color_callback(value: bool) -> None:
    """Disable Rich colors.

    Args:
        value: True if --no-color was passed.
    """
    if value:
        set_no_color(True)


def json_callback(value: bool) -> None:
    """Enable JSON output mode.

    Args:
        value: True if --json was passed.
    """
    global json_mode
    json_mode = value


def non_interactive_callback(value: bool) -> None:
    """Enable non-interactive mode (disables all prompts).

    Also auto-detects CI environments via the CI environment variable.

    Args:
        value: True if --non-interactive was passed.
    """
    global non_interactive
    non_interactive = value
    # Auto-detect CI environment
    import os

    if os.environ.get("CI", "").lower() in ("true", "1", "yes"):
        non_interactive = True
