"""Shared utilities for train subcommands."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from forgeml.exceptions import ConfigError

_logger = logging.getLogger(__name__)


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load and return a YAML config file as a dict."""
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    try:
        text = config_path.read_text(encoding="utf-8")
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(f"Config must be a YAML mapping, got {type(data).__name__}")

    return data


def resolve_backend(config: Any) -> tuple[Any, str]:
    """Resolve the backend to use based on config.

    Returns:
        Tuple of (backend_instance, resolved_backend_name)
    """
    from forgeml.backends.registry import get_backend, get_for_task
    from forgeml.cli.console import info

    backend_name = config.backend
    task_type = config.task.type

    if backend_name == "auto":
        info(f"Auto-selecting backend for task '{task_type}'...")
        backend = get_for_task(task_type)
        resolved_name = backend.name
    else:
        backend = get_backend(backend_name)
        resolved_name = backend_name

    # Warn if backend_config is set but the backend doesn't consume it
    if getattr(config, "backend_config", None) and not backend.supports_backend_config:
        _logger.warning(
            "backend_config is set but the '%s' backend does not use it. "
            "The extra keys will be ignored. Backends that support backend_config: "
            "axolotl, torchtune.",
            resolved_name,
        )

    return backend, resolved_name


def run_optuna_search(
    cfg: Any,
    backend: Any,
    dataset: Any,
    callbacks: list[Any],
    log_file: str | None,
    quiet: bool,
    run_id: str,
    val_dataset: Any = None,
) -> None:
    """Run Optuna hyperparameter search and display results."""
    from rich.table import Table

    from forgeml.cli.console import console, info, success, warning
    from forgeml.search.optuna_runner import OptunaSearchRunner

    oc = cfg.optuna
    info(f"Optuna search: {oc.n_trials} trials, {oc.direction} '{oc.metric}'")
    info(f"Sampler: {oc.sampler}, Pruner: {oc.pruner}")
    if oc.search_space:
        info(f"Search space: {', '.join(oc.search_space.keys())}")
    console.print()

    runner = OptunaSearchRunner(backend, cfg)
    result = runner.run(
        dataset=dataset,
        val_dataset=val_dataset,
        callbacks=callbacks,
        log_file=log_file,
        quiet=quiet,
        run_id=run_id,
    )

    # Display results
    console.print()
    success(f"Search complete: {result.completed_trials}/{result.n_trials} trials completed")
    if result.pruned_trials > 0:
        info(f"Pruned trials: {result.pruned_trials}")
    if result.failed_trials > 0:
        warning(f"Failed trials: {result.failed_trials}")

    if result.best_params:
        console.print()
        table = Table(title="Best Hyperparameters")
        table.add_column("Parameter", style="cyan")
        table.add_column("Value", style="green")
        for k, v in result.best_params.items():
            table.add_row(k, str(v))
        table.add_row("metric_value", f"{result.best_value:.6f}")
        console.print(table)
