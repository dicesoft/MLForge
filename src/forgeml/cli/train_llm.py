"""forge train llm — LLM training command."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import typer

from forgeml.cli import callbacks
from forgeml.cli._error_handler import handle_errors
from forgeml.cli._helpers import (
    InterruptHandler,
    setup_quiet_mode,
    show_baseline_comparison,
    show_llm_next_steps,
    show_training_summary,
)
from forgeml.cli._train_utils import resolve_backend, run_optuna_search
from forgeml.cli.console import console, error, info, json_output, success, warning
from forgeml.constants import DEFAULT_CONFIG
from forgeml.exceptions import BackendError, ConfigError, SearchError


@handle_errors
def train_llm(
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
        help="Path to save training logs as JSONL (e.g., output/training_logs.jsonl).",
    ),
    tensorboard_auto: bool = typer.Option(
        False,
        "--tensorboard-auto",
        "-t",
        help="Automatically launch TensorBoard in browser after training starts.",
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
    """Train an LLM using the specified configuration.

    Loads the config, validates, shows a summary, and runs training.
    """
    import os
    import warnings

    # Set environment variable for quiet mode BEFORE any heavy imports
    if quiet:
        setup_quiet_mode()

    # Apply quiet mode settings
    if os.environ.get("FORGEML_QUIET") == "1":
        import logging as _logging

        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"
        os.environ["TRANSFORMERS_VERBOSITY"] = "error"
        os.environ["DATASETS_VERBOSITY"] = "error"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        _logging.getLogger("huggingface_hub").setLevel(_logging.ERROR)
        warnings.filterwarnings("ignore", message=".*symlink.*", category=UserWarning)
        warnings.filterwarnings(
            "ignore", message=".*logging_dir.*deprecated.*", category=FutureWarning
        )
        warnings.filterwarnings("ignore", message=".*expandable_segments.*", category=UserWarning)
        warnings.filterwarnings("ignore", message=".*unauthenticated.*")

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

    # Early rejection of GGUF model names before dataset download
    try:
        from forgeml.backends.base import _check_gguf_model_name

        _check_gguf_model_name(cfg.model.name)
    except BackendError as exc:
        error(str(exc))
        raise typer.Exit(code=2) from None

    # Resolve backend first so we can show the actual backend name
    try:
        backend, resolved_backend_name = resolve_backend(cfg)
        resources = backend.estimate_resources(cfg)
    except BackendError as exc:
        error(str(exc))
        raise typer.Exit(code=3) from None

    # Generate run ID early so it appears in the pre-training summary
    if run_id is not None:
        from forgeml.cli._run_id import validate_run_id

        validate_run_id(run_id)
    else:
        run_id = uuid.uuid4().hex[:8]

    # Detect hardware and CUDA status
    from forgeml.hardware.detection import detect_hardware, diagnose_cuda_status

    hw = detect_hardware()
    cuda_diag = diagnose_cuda_status()

    # Print hardware/CUDA status block
    if cuda_diag.device == "cuda" and hw.primary_gpu:
        gpu = hw.primary_gpu
        info(f"Hardware: {gpu.name} ({gpu.vram_total_mb:,} MB VRAM)")
        cuda_ver = cuda_diag.torch_cuda_version or "available"
        compute = gpu.compute_capability or "unknown"
        info(f"CUDA: {cuda_ver} | Compute: {compute} | Device: cuda")
    elif cuda_diag.device == "mps":
        info("Hardware: Apple Silicon")
        info("Device: mps")
    elif cuda_diag.mismatch:
        driver_ver = cuda_diag.driver_cuda_version or "unknown"
        gpu_name = hw.primary_gpu.name if hw.primary_gpu else "NVIDIA GPU"
        warning(f"Hardware: {gpu_name} detected (driver CUDA {driver_ver})")
        warning("PyTorch: CPU-only build — torch.cuda.is_available() = False")
        if cuda_diag.fix_command:
            info(f"Fix: {cuda_diag.fix_command}")
    else:
        info("Hardware: CPU")

    # Show pre-training summary with actual backend name and hardware info
    show_training_summary(
        cfg,
        config_path,
        resolved_backend=resolved_backend_name,
        hw=hw,
        cuda_diag=cuda_diag,
        run_id=run_id,
    )
    console.print()

    # Show VRAM estimate if available
    estimated_vram = resources.get("vram_mb", 0)
    if estimated_vram > 0:
        info(f"Estimated VRAM: ~{estimated_vram}MB")

    # VRAM safety check
    if estimated_vram > 0 and hw.primary_gpu and not yes and not callbacks.non_interactive:
        gpu_vram = hw.primary_gpu.vram_total_mb
        if estimated_vram > gpu_vram:
            warning(
                f"Estimated VRAM ({estimated_vram:,}MB) exceeds GPU capacity "
                f"({gpu_vram:,}MB). Training may fail with OOM errors."
            )
            proceed = typer.confirm("Continue anyway?", default=False)
            if not proceed:
                info("Training cancelled.")
                raise typer.Exit(code=0)

    # CUDA mismatch blocking/warning logic
    if cuda_diag.mismatch:
        if cfg.model.quantization == "4bit":
            error("4bit quantization requires CUDA — cannot train with CPU-only PyTorch.")
            if cuda_diag.fix_command:
                error(f"Fix: {cuda_diag.fix_command}")
            raise typer.Exit(code=5)
        else:
            warning(
                "GPU detected but PyTorch has no CUDA support. "
                "Training will fall back to CPU and may be extremely slow."
            )
            if cuda_diag.fix_command:
                info(f"To fix: {cuda_diag.fix_command}")
            if not yes and not callbacks.non_interactive:
                proceed = typer.confirm("Continue with CPU training anyway?", default=False)
                if not proceed:
                    info("Training cancelled.")
                    raise typer.Exit(code=0)
    elif cuda_diag.device == "cpu" and not cuda_diag.gpu_found_by_smi:
        info("No GPU detected. Training will use CPU (this may be slow for large models).")

    # Confirmation
    if not yes and not callbacks.non_interactive:
        proceed = typer.confirm("Start training?", default=True)
        if not proceed:
            info("Training cancelled.")
            raise typer.Exit(code=0)

    # Load data
    val_dataset = None
    test_dataset = None
    try:
        from forgeml.data.loader import load_training_data
        from forgeml.data.processors import process_dataset
        from forgeml.data.validation import validate_dataset

        with console.status("[bold cyan]Downloading and loading dataset..."):
            loaded = load_training_data(cfg.dataset, yes=yes)

        # Unpack dict result (train/val/test splits) or use as-is
        if isinstance(loaded, dict):
            dataset = loaded["train"]
            val_dataset = loaded.get("val")
            test_dataset = loaded.get("test")
        else:
            dataset = loaded

        # Validate
        fmt = cfg.dataset.format or "completion"
        stats = validate_dataset(dataset, fmt)
        split_info = f"{stats.num_samples} train"
        if val_dataset is not None:
            split_info += f", {len(val_dataset)} validation"
        if test_dataset is not None:
            split_info += f", {len(test_dataset)} test"
        info(f"Dataset: {split_info} samples, {stats.num_columns} columns")
        for w in stats.warnings:
            warning(w)

        # Process (Rich progress bars are handled inside process_dataset)
        dataset = process_dataset(dataset, cfg)
        if val_dataset is not None:
            val_dataset = process_dataset(val_dataset, cfg)
        success("Dataset loaded and processed.")
    except (ConfigError, BackendError) as exc:
        error(str(exc))
        raise typer.Exit(code=2) from None
    except Exception as exc:
        error(f"Data loading failed: {exc}")
        raise typer.Exit(code=1) from None

    # Set up monitoring callbacks
    train_callbacks: list[Any] = []
    tensorboard_proc = None
    if cfg.monitoring.tensorboard:
        try:
            from forgeml.monitoring.callbacks import TensorBoardCallback
            from forgeml.monitoring.tensorboard import launch_tensorboard

            log_dir = cfg.monitoring.log_dir or cfg.output.dir
            tb_cb = TensorBoardCallback(log_dir=log_dir)
            train_callbacks.append(tb_cb)
            info(f"TensorBoard logging to: {log_dir}")

            # Auto-launch TensorBoard if requested
            if tensorboard_auto:
                try:
                    tensorboard_proc, url = launch_tensorboard(log_dir)
                    info(f"TensorBoard launched at: {url}")
                except Exception as exc:
                    warning(f"Could not auto-launch TensorBoard: {exc}")
        except Exception:
            warning("TensorBoard not available. Training will proceed without logging.")

    # Hardware utilization monitor
    try:
        from forgeml.monitoring.hardware import HardwareMonitorCallback

        hw_monitor = HardwareMonitorCallback()
        train_callbacks.append(hw_monitor)
    except Exception:
        pass

    # Check for Optuna hyperparameter search
    if cfg.optuna is not None and cfg.optuna.enabled:
        try:
            run_optuna_search(
                cfg,
                backend,
                dataset,
                train_callbacks,
                log_file,
                quiet,
                run_id,
                val_dataset=val_dataset,
            )
            return
        except SearchError as exc:
            error(str(exc))
            raise typer.Exit(code=12) from None
        except Exception as exc:
            error(f"Hyperparameter search failed: {exc}")
            raise typer.Exit(code=1) from None
        finally:
            if tensorboard_proc is not None:
                try:
                    tensorboard_proc.terminate()
                    tensorboard_proc.wait(timeout=5)
                except Exception:
                    pass

    # Set up Ctrl+C handler and run training
    handler = InterruptHandler()
    try:
        with handler:
            info(f"Starting training with {backend.name} backend...")
            console.print()

            result = backend.train(
                config=cfg,
                dataset=dataset,
                callbacks=train_callbacks,
                log_file=log_file,
                quiet=quiet,
                run_id=run_id,
                baseline=baseline,
                val_dataset=val_dataset,
            )
            handler.checkpoint_path = result.checkpoint_path

            # Clean up callbacks
            for cb in train_callbacks:
                if hasattr(cb, "close"):
                    cb.close()

            console.print()
            success(f"Model saved to: {result.model_path}")

            # Save train_result.json
            result_path = result.save_json(cfg.output.dir)
            info(f"Training result saved to: {result_path}")

            # JSON output for agent consumption
            if callbacks.json_mode:
                json_output(result.to_dict())

            # Show baseline comparison if available
            if baseline and result.baseline_metrics and result.metrics:
                show_baseline_comparison(result.baseline_metrics, result.metrics)

            show_llm_next_steps(result.model_path, has_tensorboard=cfg.monitoring.tensorboard)

    except BackendError as exc:
        error(str(exc))
        raise typer.Exit(code=3) from None
    except Exception as exc:
        error(f"Training failed: {exc}")
        raise typer.Exit(code=1) from None
    finally:
        # Clean up TensorBoard process if launched
        if tensorboard_proc is not None:
            try:
                tensorboard_proc.terminate()
                tensorboard_proc.wait(timeout=5)
            except Exception:
                pass  # Ignore errors during cleanup
