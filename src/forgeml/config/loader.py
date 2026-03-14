"""Configuration loader for ForgeML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from forgeml.config.defaults import get_defaults
from forgeml.config.models import ForgeConfig
from forgeml.exceptions import ConfigError


def parse_set_overrides(overrides: list[str]) -> dict[str, Any]:
    """Parse --set key=value pairs into a nested dict.

    Examples:
        ["training.epochs=1", "dataset.max_samples=100"]
        -> {"training": {"epochs": 1}, "dataset": {"max_samples": 100}}

    Supports:
        - Dot-notation nesting: "training.epochs=1"
        - Auto type coercion: int, float, bool, null, string
        - Lists via comma: "lora.target_modules=q_proj,v_proj"
    """
    result: dict[str, Any] = {}
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"Invalid --set format: '{item}'. Expected key=value.")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ConfigError(f"Invalid --set format: '{item}'. Key cannot be empty.")
        parts = key.split(".")
        coerced = _coerce_value(value.strip())
        _set_nested(result, parts, coerced)
    return result


def _coerce_value(value: str) -> Any:
    """Auto-coerce string value to Python type.

    Tries in order: bool, null, int, float, comma-separated list, string.
    """
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    if value.lower() in ("null", "none", "~"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    if "," in value:
        return [v.strip() for v in value.split(",")]
    return value


def _set_nested(d: dict, keys: list[str], value: Any) -> None:
    """Set a value in a nested dict using a list of keys."""
    for key in keys[:-1]:
        if key not in d or not isinstance(d[key], dict):
            d[key] = {}
        d = d[key]
    d[keys[-1]] = value


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dict into base dict.

    Args:
        base: Base dictionary (not modified).
        override: Override dictionary whose values take precedence.

    Returns:
        New merged dictionary.
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(
    path: str | Path,
    overrides: dict[str, Any] | None = None,
) -> ForgeConfig:
    """Load and validate a ForgeML configuration from a YAML file or stdin.

    Priority: CLI overrides > YAML file > task-type defaults.

    If *path* is ``"-"``, reads from stdin (supports both YAML and JSON since
    ``yaml.safe_load()`` handles JSON natively).  When reading from stdin,
    ``callbacks.non_interactive`` is automatically set to True since the
    terminal input stream has been consumed.

    Args:
        path: Path to a YAML configuration file, or ``"-"`` for stdin.
        overrides: Optional dictionary of CLI overrides to merge on top.

    Returns:
        Validated ForgeConfig instance.

    Raises:
        ConfigError: If the file cannot be read, parsed, or fails validation.
    """
    if str(path) == "-":
        # Read from stdin — YAML parser handles both YAML and JSON natively
        import sys

        try:
            raw_text = sys.stdin.read()
        except Exception as exc:
            raise ConfigError(f"Cannot read config from stdin: {exc}") from exc

        if not raw_text.strip():
            raise ConfigError("Empty input from stdin.")

        # Auto-enable non-interactive — stdin consumed, can't prompt
        try:
            from forgeml.cli import callbacks

            callbacks.non_interactive = True
        except ImportError:
            pass  # CLI layer may not be available in all contexts

        try:
            raw_data = yaml.safe_load(raw_text)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML/JSON from stdin: {exc}") from exc
    else:
        config_path = Path(path)

        if not config_path.exists():
            raise ConfigError(f"Config file not found: {config_path}")

        if not config_path.is_file():
            raise ConfigError(f"Config path is not a file: {config_path}")

        # Read and parse YAML
        try:
            raw_text = config_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"Cannot read config file: {exc}") from exc

        try:
            raw_data = yaml.safe_load(raw_text)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc

    if not isinstance(raw_data, dict):
        raise ConfigError(
            f"Config file must contain a YAML mapping, got {type(raw_data).__name__}."
        )

    # Determine task type for defaults
    task_section = raw_data.get("task", {})
    task_type_str = task_section.get("type", "") if isinstance(task_section, dict) else ""

    # Merge: defaults <- YAML <- CLI overrides
    defaults = get_defaults(task_type_str) if task_type_str else {}
    merged = _deep_merge(defaults, raw_data)

    if overrides:
        merged = _deep_merge(merged, overrides)

    # Validate with Pydantic
    try:
        return ForgeConfig.model_validate(merged)
    except ValidationError as exc:
        errors = []
        for error in exc.errors():
            loc = " -> ".join(str(part) for part in error["loc"])
            msg = error["msg"]
            errors.append(f"  {loc}: {msg}")
        error_details = "\n".join(errors)
        raise ConfigError(f"Config validation failed:\n{error_details}") from exc
