"""Path utilities for ForgeML."""

from __future__ import annotations

from pathlib import Path

from forgeml.constants import FORGEML_HOME


def get_forgeml_home() -> Path:
    """Return the ForgeML home directory path.

    Returns:
        Path to the ForgeML data directory (e.g., ~/.local/share/forgeml).
    """
    return Path(FORGEML_HOME)


def ensure_dir(path: str | Path) -> Path:
    """Ensure a directory exists, creating it and parents if needed.

    Args:
        path: Directory path to create.

    Returns:
        The resolved Path object.
    """
    p = Path(path).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p
