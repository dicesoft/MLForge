"""forge train vision — vision model training command."""

from __future__ import annotations

import uuid
import warnings
from pathlib import Path
from typing import Any

import typer

from forgeml.cli import callbacks
from forgeml.cli._error_handler import handle_errors
from forgeml.cli._helpers import (
    InterruptHandler,
    setup_quiet_mode,
    show_baseline_comparison,
    show_training_summary,
    show_vision_next_steps,
)
from forgeml.cli._train_utils import resolve_backend, run_optuna_search
from forgeml.cli.console import console, error, info, json_output, success, warning
from forgeml.constants import DEFAULT_CONFIG
from forgeml.exceptions import BackendError, ConfigError, SearchError


@handle_errors
def train_vision(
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
    temp_data: bool = typer.Option(
        False,
        "--temp-data",
        help="Extract HF datasets to temp directory (cleaned up after training).",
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
    """Train a vision model using the specified configuration.

    Supports image classification, object detection (YOLO), and image
    generation (LoRA/DreamBooth). Loads the config, validates images,
    shows a summary, and runs training.
    """
    if quiet:
        setup_quiet_mode()

    # Suppress common noisy warnings regardless of quiet mode
    warnings.filterwarnings("ignore", message=".*logging_dir.*deprecated.*", category=FutureWarning)
    warnings.filterwarnings("ignore", message=".*expandable_segments.*", category=UserWarning)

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

    # Validate that this is a vision task
    task_type = cfg.task.type
    if not task_type.startswith("vision/"):
        error(
            f"Task type '{task_type}' is not a vision task. "
            "Use 'forge train llm' for text tasks, or set task.type to a "
            "vision task (vision/classification, vision/object_detection, vision/generation)."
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

    # CUDA mismatch handling
    if cuda_diag.mismatch:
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
        info("No GPU detected. Training will use CPU (this may be slow for vision models).")

    # Confirmation
    if not yes and not callbacks.non_interactive:
        proceed = typer.confirm("Start training?", default=True)
        if not proceed:
            info("Training cancelled.")
            raise typer.Exit(code=0)

    # Load vision data
    source_type = "path"
    loader = None
    try:
        from forgeml.data.vision_loader import VisionLoader

        dataset_path = cfg.dataset.path
        dataset_name = cfg.dataset.name
        dataset_subset = cfg.dataset.subset or (
            cfg.dataset.columns.get("subset") if cfg.dataset.columns else None
        )

        # Determine source type based on which config field is set
        # If both are set, path takes precedence (consistent with text training)
        if dataset_path:
            source_type = "path"
        elif dataset_name:
            source_type = "hf"
        else:
            error(
                "Dataset configuration must specify either 'path' (local) "
                "or 'name' (HuggingFace Hub) for vision training."
            )
            raise typer.Exit(code=2)

        fmt = cfg.dataset.format or "image_folder"

        # Detect Ultralytics built-in dataset names
        ultralytics_builtins = {"coco128", "coco8", "coco", "voc", "dota8", "dota"}
        if source_type == "hf" and dataset_name in ultralytics_builtins and fmt == "yolo":
            source_type = "ultralytics"

        if source_type == "ultralytics":
            info(f"Using Ultralytics built-in dataset: {dataset_name}")
            vision_data = {
                "ultralytics_data": f"{dataset_name}.yaml",
                "images": [],
                "annotations": {"labels": []},
                "classes": [],
            }
        else:
            loader = VisionLoader()

            # Check dataset size BEFORE spinner so the prompt is visible
            if source_type == "hf" and dataset_name and not yes and not callbacks.non_interactive:
                from forgeml.data.size_utils import (
                    DEFAULT_HF_SIZE_THRESHOLD_BYTES,
                    estimate_dataset_size,
                    format_size,
                )

                dataset_size = estimate_dataset_size(dataset_name, dataset_subset)
                if dataset_size and dataset_size > DEFAULT_HF_SIZE_THRESHOLD_BYTES:
                    size_str = format_size(dataset_size)
                    warning(f"Dataset '{dataset_name}' is approximately {size_str}.")
                    if not typer.confirm("Proceed with download?", default=True):
                        info("Download cancelled.")
                        raise typer.Exit(code=0)

            # Determine extraction directory for HF datasets
            output_dir = None
            if source_type == "hf":
                if dataset_path:
                    output_dir = Path(dataset_path)
                elif not temp_data:
                    output_dir = Path("./data")

            # Show dataset info before download
            if source_type == "hf" and dataset_name:
                try:
                    from forgeml.data.size_utils import format_size as _fmt_size
                    from forgeml.data.vision_loader import get_hf_dataset_info

                    ds_info = get_hf_dataset_info(dataset_name, dataset_subset)
                    size_str = (
                        _fmt_size(ds_info["size_bytes"]) if ds_info["size_bytes"] else "unknown"
                    )
                    n_splits = len(ds_info.get("splits", []))
                    n_examples = ds_info.get("num_examples", 0)
                    n_classes = ds_info.get("num_classes", 0)
                    parts = [dataset_name, f"{n_splits} splits"]
                    if n_examples:
                        parts.append(f"{n_examples:,} samples")
                    if n_classes:
                        parts.append(f"{n_classes} classes")
                    parts.append(size_str)
                    info(f"Dataset: {' | '.join(parts)}")

                    # Show forge config summary
                    config_parts = []
                    if cfg.dataset.max_samples:
                        config_parts.append(f"max_samples={cfg.dataset.max_samples}")
                    if cfg.dataset.min_per_class:
                        config_parts.append(f"min_per_class={cfg.dataset.min_per_class}")
                    if cfg.dataset.streaming:
                        config_parts.append("streaming=true")
                    if config_parts:
                        info(f"Sampling: {' | '.join(config_parts)}")
                except Exception:
                    pass  # Non-critical, skip silently

            info("Downloading and preparing vision dataset...")
            vision_data = loader.load_vision_data(
                path=dataset_path,
                fmt=fmt,
                validate=True,
                show_progress=not quiet,
                source_type=source_type,
                dataset_name=dataset_name,
                dataset_subset=dataset_subset,
                split=cfg.dataset.split,
                yes=True,  # Already confirmed above
                confirm_callback=None,
                streaming=cfg.dataset.streaming,
                max_samples=cfg.dataset.max_samples,
                output_dir=output_dir,
                min_per_class=cfg.dataset.min_per_class,
                num_classes=cfg.dataset.num_classes,
                val_split=cfg.dataset.val_split,
                test_split=cfg.dataset.test_split,
                trust_remote_code=cfg.dataset.trust_remote_code,
            )

            # Report dataset stats
            stats = vision_data.get("stats")
            if stats:
                info(f"Dataset: {stats.valid_images} valid images (of {stats.total_images} total)")
                if stats.corrupt_images > 0:
                    warning(f"Found {stats.corrupt_images} corrupt images — they will be skipped.")
                for w in stats.warnings:
                    warning(w)

                if stats.avg_width > 0:
                    avg = f"{int(stats.avg_width)}x{int(stats.avg_height)}"
                    if stats.min_resolution and stats.max_resolution:
                        mn = f"{stats.min_resolution[0]}x{stats.min_resolution[1]}"
                        mx = f"{stats.max_resolution[0]}x{stats.max_resolution[1]}"
                        if mn == mx:
                            info(f"Source images: {avg}")
                        else:
                            info(f"Source images: {avg} avg (range: {mn} – {mx})")
                    else:
                        info(f"Source images: {avg} avg")

            classes = vision_data.get("classes", [])
            if classes:
                info(
                    f"Classes: {len(classes)} ({', '.join(classes[:5])}"
                    f"{'...' if len(classes) > 5 else ''})"
                )

            # Report val/test split sizes
            val_images = vision_data.get("val_images")
            test_images = vision_data.get("test_images")
            if val_images:
                info(f"Validation set: {len(val_images)} images")
            if test_images:
                info(f"Test set: {len(test_images)} images")

            data_dir = vision_data.get("data_dir")
            if data_dir and not temp_data:
                info(f"Dataset extracted to: {data_dir}")

            success("Vision dataset loaded and validated.")

            # Show actual sampling result (total across train + val + test)
            train_images = vision_data.get("images", [])
            train_labels = vision_data.get("annotations", {}).get("labels", [])
            val_imgs = vision_data.get("val_images", [])
            test_imgs = vision_data.get("test_images", [])
            total_images = len(train_images) + len(val_imgs) + len(test_imgs)
            all_labels = list(train_labels)
            all_labels.extend(vision_data.get("val_annotations", {}).get("labels", []))
            all_labels.extend(vision_data.get("test_annotations", {}).get("labels", []))
            if total_images and all_labels:
                actual_classes = len(set(all_labels))
                avg_per_class = total_images // actual_classes if actual_classes else 0
                info(
                    f"Sampled: {total_images} images across {actual_classes} classes"
                    f" (~{avg_per_class} per class)"
                )

    except (ConfigError, BackendError) as exc:
        error(str(exc))
        raise typer.Exit(code=2) from None
    except Exception as exc:
        error(f"Vision data loading failed: {exc}")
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
            run_optuna_search(cfg, backend, vision_data, train_callbacks, log_file, quiet, run_id)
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
            info(f"Starting vision training with {backend.name} backend...")
            console.print()

            result = backend.train(
                config=cfg,
                dataset=vision_data,
                callbacks=train_callbacks,
                log_file=log_file,
                quiet=quiet,
                run_id=run_id,
                baseline=baseline,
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

            # Display test metrics if available
            test_metrics = {k: v for k, v in result.metrics.items() if k.startswith("test_")}
            if test_metrics:
                console.print()
                info("Test evaluation results:")
                for key, value in test_metrics.items():
                    info(f"  {key}: {value:.4f}")

            if baseline and result.baseline_metrics and result.metrics:
                show_baseline_comparison(result.baseline_metrics, result.metrics)

            show_vision_next_steps(result.model_path, has_tensorboard=cfg.monitoring.tensorboard)

    except BackendError as exc:
        error(str(exc))
        raise typer.Exit(code=3) from None
    except Exception as exc:
        error(f"Vision training failed: {exc}")
        raise typer.Exit(code=1) from None
    finally:
        # Clean up TensorBoard process if launched
        if tensorboard_proc is not None:
            try:
                tensorboard_proc.terminate()
                tensorboard_proc.wait(timeout=5)
            except Exception:
                pass
        # Clean up temporary HF dataset directory if created (only for --temp-data)
        if temp_data and source_type == "hf":
            try:
                loader.cleanup()
            except Exception:
                pass
