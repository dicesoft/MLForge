"""ForgeML constants and default values."""

from __future__ import annotations

from platformdirs import user_data_dir

from forgeml import __version__

# Version
VERSION: str = __version__

# Directories
FORGEML_HOME: str = user_data_dir("forgeml", appauthor=False)

# Config
DEFAULT_CONFIG: str = "forge.yaml"

# Exit codes (matching exception hierarchy)
EXIT_OK: int = 0
EXIT_GENERAL: int = 1
EXIT_CONFIG: int = 2
EXIT_BACKEND: int = 3
EXIT_NETWORK: int = 4
EXIT_HARDWARE: int = 5
EXIT_LLAMACPP: int = 6
EXIT_INTERRUPT: int = 130
