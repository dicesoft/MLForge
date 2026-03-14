"""forge train multimodal — VLM training command."""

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
    show_multimodal_next_steps,
    show_training_summary,
)
from forgeml.cli._train_utils import resolve_backend, run_optuna_search
from forgeml.cli.console import console, error, info, json_output, success, warning
from forgeml.constants import DEFAULT_CONFIG
from forgeml.exceptions import BackendError, ConfigError, SearchError


@handle_errors
def train_multimodal(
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
    """Train a multimodal VLM (Vision-Language Model).

    Fine-tunes VLMs like LLaVA with image+text conversation data.
    Requires significant VRAM (16GB+ recommended).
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

    # Validate that this is a multimodal task
    task_type = cfg.task.type
    if not task_type.startswith("multimodal/"):
        error(
            f"Task type '{task_type}' is not a multimodal task. "
            "Use 'forge train llm' for text tasks, or set task.type to a "
            "multimodal task (multimodal/vlm)."
        )
        raise typer.Exit(code=2)

    # Resolve backend
    try:
        backend, resolved_backend_name = resolve_backend(cfg)
        resources = backend.estimate_resources(cfg)
    except BackendError as exc:
        error(str(exc))
        raise typer.Exit(code=3) from None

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

    # Show pre-training summary
    show_training_summary(
        cfg,
        config_path,
        resolved_backend=resolved_backend_name,
        hw=hw,
        cuda_diag=cuda_diag,
        run_id=run_id,
    )
    console.print()

    # Show VRAM estimate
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

    # CUDA mismatch handling
    if cuda_diag.mismatch:
        warning(
            "GPU detected but PyTorch has no CUDA support. "
            "VLM training on CPU will be extremely slow."
        )
        if cuda_diag.fix_command:
            info(f"To fix: {cuda_diag.fix_command}")
        if not yes and not callbacks.non_interactive:
            proceed = typer.confirm("Continue with CPU training anyway?", default=False)
            if not proceed:
                info("Training cancelled.")
                raise typer.Exit(code=0)

    # Check dataset size before downloading
    if cfg.dataset.name and not cfg.dataset.path and not yes and not callbacks.non_interactive:
        from forgeml.data.size_utils import (
            DEFAULT_HF_SIZE_THRESHOLD_BYTES,
            estimate_dataset_size,
            format_size,
        )

        ds_size = estimate_dataset_size(cfg.dataset.name, cfg.dataset.subset)
        if ds_size and ds_size > DEFAULT_HF_SIZE_THRESHOLD_BYTES:
            size_str = format_size(ds_size)
            warning(f"Dataset '{cfg.dataset.name}' is approximately {size_str}.")
            if not typer.confirm("Continue with download?", default=True):
                raise typer.Exit(code=0)

    # Confirmation
    if not yes and not callbacks.non_interactive:
        proceed = typer.confirm("Start training?", default=True)
        if not proceed:
            info("Training cancelled.")
            raise typer.Exit(code=0)

    # Load multimodal data
    try:
        from forgeml.data.multimodal_loader import MultimodalLoader

        loader = MultimodalLoader()
        mm_data = loader.load_multimodal_data(
            path=cfg.dataset.path,
            dataset_name=cfg.dataset.name,
            dataset_subset=cfg.dataset.subset
            or (cfg.dataset.columns.get("subset") if cfg.dataset.columns else None),
            split=cfg.dataset.split,
            max_samples=cfg.dataset.max_samples,
            trust_remote_code=cfg.dataset.trust_remote_code,
        )

        stats = mm_data.get("stats")
        if stats:
            info(f"Dataset: {stats.valid_samples} samples ({stats.total_conversations} turns)")
            info(f"Avg turns per conversation: {stats.avg_turns_per_conversation:.1f}")
            for w in stats.warnings:
                warning(w)

        success("Multimodal dataset loaded.")
    except (ConfigError, BackendError) as exc:
        error(str(exc))
        raise typer.Exit(code=2) from None
    except Exception as exc:
        error(f"Multimodal data loading failed: {exc}")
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
            run_optuna_search(cfg, backend, mm_data, train_callbacks, log_file, quiet, run_id)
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

    # Run training
    handler = InterruptHandler()
    try:
        with handler:
            info(f"Starting multimodal training with {backend.name} backend...")
            console.print()

            result = backend.train(
                config=cfg,
                dataset=mm_data,
                callbacks=train_callbacks,
                log_file=log_file,
                quiet=quiet,
                run_id=run_id,
                baseline=baseline,
            )
            handler.checkpoint_path = result.checkpoint_path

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

            if baseline and result.baseline_metrics and result.metrics:
                show_baseline_comparison(result.baseline_metrics, result.metrics)

            show_multimodal_next_steps(
                result.model_path, has_tensorboard=cfg.monitoring.tensorboard
            )

    except BackendError as exc:
        error(str(exc))
        raise typer.Exit(code=3) from None
    except Exception as exc:
        error(f"Multimodal training failed: {exc}")
        raise typer.Exit(code=1) from None
    finally:
        if tensorboard_proc is not None:
            try:
                tensorboard_proc.terminate()
                tensorboard_proc.wait(timeout=5)
            except Exception:
                pass
