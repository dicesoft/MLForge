"""Lazy import helpers for deferring heavy dependencies."""

from __future__ import annotations

import importlib
from types import ModuleType


def lazy_import(module_name: str) -> ModuleType:
    """Import a module lazily, raising a clear error if unavailable.

    Use this for heavy imports (torch, transformers, etc.) that should not
    be loaded at CLI startup time.

    Args:
        module_name: Fully qualified module name (e.g. "torch", "transformers").

    Returns:
        The imported module.

    Raises:
        ImportError: If the module is not installed, with an actionable message.
    """
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"Required package '{module_name}' is not installed. "
            f"Install it with: pip install {module_name}"
        ) from exc
