"""forge train ml — classical ML training command."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import typer

from forgeml.cli import callbacks
from forgeml.cli._error_handler import handle_errors
from forgeml.cli._helpers import (
    setup_quiet_mode,
    show_baseline_comparison,
    show_ml_next_steps,
    show_training_summary,
)
from forgeml.cli._train_utils import resolve_backend, run_optuna_search
from forgeml.cli.console import console, error, info, json_output, success, warning
from forgeml.constants import DEFAULT_CONFIG
from forgeml.exceptions import BackendError, ConfigError, SearchError


@handle_errors
def train_ml(
    config: str | None = typer.Option(  # noqa: UP007
        None,
        "--config",
        "-c",
        help=f"Path to training config YAML (default: {DEFAULT_CONFIG}).",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip confirmation prompt.",
    ),
    quiet: bool = typer.Option(
        False,
        "--quiet",
        "-q",
        help="Suppress non-essential warnings for cleaner output.",
    ),
    log_file: str | None = typer.Option(  # noqa: UP007
        None,
        "--log-file",
        "-l",
        help="Path to save training logs as JSONL.",
    ),
    baseline: bool = typer.Option(
        False,
        "--baseline",
        help="Evaluate model before and after training and show comparison.",
    ),
    set_overrides: list[str] | None = typer.Option(  # noqa: UP007
        None,
        "--set",
        "-s",
        help="Override config values (e.g. --set training.epochs=1).",
    ),
    run_id: str | None = typer.Option(  # noqa: UP007
        None,
        "--run-id",
        help="Deterministic run identifier (alphanumeric + hyphens, max 64 chars).",
    ),
) -> None:
    """Train a classical ML model (sklearn, XGBoost, LightGBM, CatBoost, Prophet).

    Supports tabular classification, regression, and time series forecasting.
    No GPU required.
    """
    if quiet:
        setup_quiet_mode()

    config_path = Path(config) if config else Path(DEFAULT_CONFIG)

    # Parse --set overrides
    overrides = None
    if set_overrides:
        from forgeml.config.loader import parse_set_overrides

        overrides = parse_set_overrides(set_overrides)

    # Load and validate config
    try:
        from forgeml.config.loader import load_config

        cfg = load_config(config_path, overrides=overrides)
    except ConfigError as exc:
        error(str(exc))
        raise typer.Exit(code=2) from None
    except Exception as exc:
        error(f"Failed to load config: {exc}")
        raise typer.Exit(code=1) from None

    # Validate that this is a tabular task
    task_type = cfg.task.type
    if not task_type.startswith("tabular/"):
        error(
            f"Task type '{task_type}' is not a tabular task. "
            "Use 'forge train llm' for text tasks, or set task.type to a "
            "tabular task (tabular/classification, tabular/regression, tabular/timeseries)."
        )
        raise typer.Exit(code=2)

    # Resolve backend
    try:
        backend, resolved_backend_name = resolve_backend(cfg)
    except BackendError as exc:
        error(str(exc))
        raise typer.Exit(code=3) from None

    # Early check: if optuna config present and enabled, verify optuna is installed
    if cfg.optuna is not None and cfg.optuna.enabled:
        try:
            import optuna  # noqa: F401
        except ImportError:
            error("Missing required package: optuna. Install with: pip install 'forgeml[optuna]'")
            raise typer.Exit(code=12) from None

    if run_id is not None:
        from forgeml.cli._run_id import validate_run_id

        validate_run_id(run_id)
    else:
        run_id = uuid.uuid4().hex[:8]

    # Show pre-training summary (no GPU/CUDA detection for tabular)
    show_training_summary(
        cfg,
        config_path,
        resolved_backend=resolved_backend_name,
        run_id=run_id,
    )
    console.print()

    # Confirmation
    if not yes and not callbacks.non_interactive:
        proceed = typer.confirm("Start training?", default=True)
        if not proceed:
            info("Training cancelled.")
            raise typer.Exit(code=0)

    # Load tabular data
    try:
        from forgeml.data.tabular_loader import TabularLoader

        loader = TabularLoader()
        tabular_cfg = cfg.tabular
        tabular_data = loader.load_tabular_data(
            path=cfg.dataset.path,
            target_column=tabular_cfg.target_column if tabular_cfg else "target",
            feature_columns=tabular_cfg.feature_columns if tabular_cfg else None,
            categorical_columns=tabular_cfg.categorical_columns if tabular_cfg else None,
            missing_strategy=tabular_cfg.missing_strategy if tabular_cfg else "mean",
            val_split=float(cfg.dataset.val_split) if cfg.dataset.val_split else 0.2,
            test_split=float(cfg.dataset.test_split) if cfg.dataset.test_split else 0.0,
            max_samples=cfg.dataset.max_samples,
            seed=cfg.training.seed,
        )

        stats = tabular_data.get("stats")
        if stats:
            info(f"Dataset: {stats.total_rows} rows, {stats.total_columns} columns")
            info(
                f"Features: {stats.feature_columns} "
                f"({stats.numeric_columns} numeric, {stats.categorical_columns} categorical)"
            )
            info(f"Target: {stats.target_column}")
            if stats.missing_values > 0:
                warning(f"Missing values: {stats.missing_values}")
            info(f"Split: {stats.train_samples} train")
            if stats.val_samples > 0:
                info(f"  {stats.val_samples} validation")
            if stats.test_samples > 0:
                info(f"  {stats.test_samples} test")
            for w in stats.warnings:
                warning(w)

        success("Tabular dataset loaded.")
    except (ConfigError, BackendError) as exc:
        error(str(exc))
        raise typer.Exit(code=2) from None
    except Exception as exc:
        error(f"Data loading failed: {exc}")
        raise typer.Exit(code=1) from None

    # Check for Optuna hyperparameter search
    if cfg.optuna is not None and cfg.optuna.enabled:
        try:
            run_optuna_search(cfg, backend, tabular_data, [], log_file, quiet, run_id)
            return
        except SearchError as exc:
            error(str(exc))
            raise typer.Exit(code=12) from None
        except Exception as exc:
            error(f"Hyperparameter search failed: {exc}")
            raise typer.Exit(code=1) from None

    # Hardware utilization monitor
    ml_callbacks: list[Any] = []
    try:
        from forgeml.monitoring.hardware import HardwareMonitorCallback

        hw_monitor = HardwareMonitorCallback()
        ml_callbacks.append(hw_monitor)
    except Exception:
        pass

    # Run training (no interrupt handler needed for fast ML training)
    try:
        info(f"Starting ML training with {backend.name} backend...")
        console.print()

        result = backend.train(
            config=cfg,
            dataset=tabular_data,
            callbacks=ml_callbacks,
            log_file=log_file,
            quiet=quiet,
            run_id=run_id,
            baseline=baseline,
        )

        console.print()
        success(f"Model saved to: {result.model_path}")

        # Save train_result.json
        result_path = result.save_json(cfg.output.dir)
        info(f"Training result saved to: {result_path}")

        # JSON output for agent consumption
        if callbacks.json_mode:
            json_output(result.to_dict())

        # Display metrics
        if result.metrics:
            console.print()
            info("Training metrics:")
            for key, value in sorted(result.metrics.items()):
                info(f"  {key}: {value:.4f}")

        if baseline and result.baseline_metrics and result.metrics:
            show_baseline_comparison(result.baseline_metrics, result.metrics)

        show_ml_next_steps(result.model_path)

    except BackendError as exc:
        error(str(exc))
        raise typer.Exit(code=3) from None
    except Exception as exc:
        error(f"ML training failed: {exc}")
        raise typer.Exit(code=1) from None
