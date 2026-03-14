"""Structured error handler for CLI commands."""

from __future__ import annotations

import functools
import json as json_lib
import sys
from collections.abc import Callable
from typing import Any, TypeVar

import typer

from forgeml.exceptions import ForgeError

F = TypeVar("F", bound=Callable[..., Any])


def handle_errors(func: F) -> F:
    """Decorator that converts exceptions to JSON when --json is active.

    When ``callbacks.json_mode`` is True, catches exceptions and emits
    structured JSON to stderr.  Lets ``SystemExit`` and ``typer.Exit``
    pass through so Typer can handle them normally.
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        from forgeml.cli import callbacks

        if not callbacks.json_mode:
            return func(*args, **kwargs)
        try:
            return func(*args, **kwargs)
        except (SystemExit, typer.Exit):
            raise
        except ForgeError as exc:
            _emit_error(exc.exit_code, type(exc).__name__, str(exc))
            raise SystemExit(exc.exit_code) from exc
        except Exception as exc:
            _emit_error(1, type(exc).__name__, str(exc))
            raise SystemExit(1) from exc

    return wrapper  # type: ignore[return-value]


def _emit_error(code: int, error_type: str, message: str) -> None:
    """Write a structured JSON error to stderr."""
    sys.stderr.write(
        json_lib.dumps(
            {
                "error": True,
                "code": code,
                "type": error_type,
                "message": message,
            },
            indent=2,
        )
        + "\n"
    )
    sys.stderr.flush()
