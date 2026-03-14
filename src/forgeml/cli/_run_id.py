"""Run ID validation for --run-id option."""

from __future__ import annotations

import re

import typer

from forgeml.cli.console import error

_RUN_ID_PATTERN = re.compile(r"^[a-zA-Z0-9-]{1,64}$")


def validate_run_id(run_id: str) -> None:
    """Validate a user-provided run ID.

    Must be alphanumeric + hyphens only, max 64 characters.
    Raises typer.Exit(code=2) on invalid input.
    """
    if not _RUN_ID_PATTERN.match(run_id):
        error(
            f"Invalid --run-id '{run_id}'. Must be 1-64 characters, alphanumeric and hyphens only."
        )
        raise typer.Exit(code=2)
