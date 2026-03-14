"""Shared training command helpers.

Extracted from cli/train.py to be shared between `train llm` and
`train vision` (and any future training sub-commands).
"""

from __future__ import annotations

import os
import signal
import warnings
from pathlib import Path
from typing import Any

import typer

from forgeml.cli.console import console, info, setup_warning_filters, warning


def setup_quiet_mode() -> None:
    """Apply quiet-mode environment variables and warning filters.

    Must be called before heavy ML library imports to be fully effective.
    """
    import logging as _logging

    os.environ["FORGEML_QUIET"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    os.environ["DATASETS_VERBOSITY"] = "error"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _logging.getLogger("huggingface_hub").setLevel(_logging.ERROR)
    warnings.filterwarnings("ignore")
    warnings.filterwarnings("ignore", message=".*unauthenticated.*")
    setup_warning_filters(quiet=True)


def show_training_summary(
    config: Any,
    config_path: Path,
    resolved_backend: str | None = None,
    hw: Any = None,
    cuda_diag: Any = None,
    run_id: str | None = None,
) -> None:
    """Display a pre-training summary table.

    Args:
        config: ForgeConfig instance.
        config_path: Path to the config YAML file.
        resolved_backend: Resolved backend name (or None to use config.backend).
        hw: Hardware detection result (optional).
        cuda_diag: CUDA diagnostic result (optional).
        run_id: Training run identifier (optional).
    """
    from rich.table import Table

    table = Table(title="Training Summary", show_header=True, header_style="bold cyan")
    table.add_column("Setting", style="bold")
    table.add_column("Value")

    backend_display = resolved_backend if resolved_backend else config.backend

    if run_id:
        table.add_row("Run ID", f"[cyan]{run_id}[/cyan]")
    table.add_row("Config", str(config_path))
    table.add_row("Task", config.task.type)
    table.add_row("Backend", backend_display)
    table.add_row("Model", config.model.name)
    table.add_row("Quantization", config.model.quantization or "none")

    if cuda_diag is not None:
        if cuda_diag.device == "cuda" and hw and hw.primary_gpu:
            gpu = hw.primary_gpu
            vram = f"{gpu.vram_total_mb:,} MB VRAM"
            table.add_row("Device", f"[green]{gpu.name} ({vram})[/green]")
        elif cuda_diag.device == "mps":
            table.add_row("Device", "[green]Apple MPS[/green]")
        elif cuda_diag.mismatch and hw:
            gpu_name = hw.primary_gpu.name if hw.primary_gpu else "GPU"
            table.add_row(
                "Device",
                f"[red]CPU (FALLBACK) — {gpu_name} detected but PyTorch has no CUDA[/red]",
            )
        else:
            table.add_row("Device", "[yellow]CPU[/yellow]")

    dataset_display = config.dataset.path or config.dataset.name or "not set"
    if config.dataset.streaming:
        dataset_display += " [dim cyan][streaming][/dim cyan]"
    table.add_row("Dataset", dataset_display)
    table.add_row("Format", config.dataset.format or "auto")
    table.add_row("Epochs", str(config.training.epochs))
    table.add_row("Batch Size", str(config.training.batch_size))
    table.add_row("Learning Rate", str(config.training.learning_rate))

    # Show modality-specific fields
    task_type = config.task.type if hasattr(config.task, "type") else ""
    if task_type.startswith("tabular/"):
        # Tabular/classical ML: skip GPU/VRAM/LoRA, show algorithm and CV info
        if config.tabular:
            table.add_row("Algorithm", config.tabular.algorithm)
            table.add_row("Problem Type", config.tabular.problem_type)
            table.add_row("CV Folds", str(config.tabular.cv_folds))
            table.add_row("Missing Strategy", config.tabular.missing_strategy)
    elif task_type.startswith("audio/"):
        # Audio: show sample rate and duration instead of seq length/LoRA
        if config.audio:
            table.add_row("Sample Rate", f"{config.audio.sample_rate} Hz")
            table.add_row(
                "Duration",
                f"{config.audio.min_duration}s - {config.audio.max_duration}s",
            )
            if config.audio.language:
                table.add_row("Language", config.audio.language)
    elif task_type.startswith("multimodal/"):
        table.add_row("Max Seq Length", str(config.training.max_seq_length))
        if config.multimodal:
            table.add_row("Image Size", str(config.multimodal.image_size))
            table.add_row(
                "Freeze Vision",
                "yes" if config.multimodal.freeze_vision_tower else "no",
            )
    else:
        table.add_row("Max Seq Length", str(config.training.max_seq_length))

    table.add_row("Output Dir", config.output.dir)

    console.print()
    console.print(table)


class InterruptHandler:
    """Context manager for graceful Ctrl+C handling during training.

    Usage::

        handler = InterruptHandler()
        with handler:
            result = backend.train(...)
            handler.checkpoint_path = result.checkpoint_path
    """

    def __init__(self) -> None:
        self.checkpoint_path: str | None = None
        self._original_handler: Any = None

    def __enter__(self) -> InterruptHandler:
        self._original_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._handle)
        return self

    def __exit__(self, *args: Any) -> None:
        signal.signal(signal.SIGINT, self._original_handler)

    def _handle(self, signum: int, frame: Any) -> None:
        console.print()
        warning("Training interrupted (Ctrl+C).")
        if self.checkpoint_path:
            info(f"Last checkpoint saved at: {self.checkpoint_path}")
            info(
                "To resume training, re-run the same command. "
                "The trainer will resume from the last checkpoint."
            )
        raise typer.Exit(code=10)


def show_llm_next_steps(model_path: str, has_tensorboard: bool = False) -> None:
    """Display post-training next steps for LLM workflows.

    Args:
        model_path: Path to the saved model.
        has_tensorboard: Whether TensorBoard monitoring was enabled.
    """
    console.print()
    info("Next steps:")
    info(f"  forge convert gguf --model {model_path}")
    info("  forge convert quantize --input <gguf_file> --quant q4_k_m")
    info("  forge serve ollama --model <quantized_gguf>")
    if has_tensorboard:
        info("  forge tensorboard")


def show_vision_next_steps(model_path: str, has_tensorboard: bool = False) -> None:
    """Display post-training next steps for vision workflows.

    Args:
        model_path: Path to the saved model.
        has_tensorboard: Whether TensorBoard monitoring was enabled.
    """
    console.print()
    info("Next steps:")
    info(f"  forge convert onnx --model {model_path}")
    info(f"  forge publish hf --model {model_path}")
    if has_tensorboard:
        info("  forge tensorboard")


def show_audio_next_steps(model_path: str, has_tensorboard: bool = False) -> None:
    """Display post-training next steps for audio workflows.

    Args:
        model_path: Path to the saved model.
        has_tensorboard: Whether TensorBoard monitoring was enabled.
    """
    console.print()
    info("Next steps:")
    info(f"  forge eval audio --model {model_path} --metric wer")
    info(f"  forge publish hf --model {model_path}")
    if has_tensorboard:
        info("  forge tensorboard")


def show_ml_next_steps(model_path: str) -> None:
    """Display post-training next steps for classical ML workflows.

    Args:
        model_path: Path to the saved model.
    """
    console.print()
    info("Next steps:")
    info(f"  forge eval ml --model {model_path}")
    info(f"  forge convert onnx --model {model_path}")
    info(f"  forge publish hf --model {model_path}")


def show_multimodal_next_steps(model_path: str, has_tensorboard: bool = False) -> None:
    """Display post-training next steps for multimodal VLM workflows.

    Args:
        model_path: Path to the saved model.
        has_tensorboard: Whether TensorBoard monitoring was enabled.
    """
    console.print()
    info("Next steps:")
    info(f"  forge convert gguf-vision --model {model_path}")
    info(f"  forge publish hf --model {model_path}")
    if has_tensorboard:
        info("  forge tensorboard")


# Metrics where lower values indicate better performance
_LOWER_IS_BETTER: set[str] = {
    "loss",
    "eval_loss",
    "wer",
    "cer",
    "rmse",
    "mae",
    "mape",
    "perplexity",
}


def show_baseline_comparison(
    baseline: dict[str, float],
    trained: dict[str, float],
) -> None:
    """Display a Rich table comparing baseline vs trained metrics.

    Green = improvement, Red = degradation.
    """
    from rich.table import Table

    if not baseline or not trained:
        return

    table = Table(
        title="Baseline vs Trained Comparison",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Metric", style="bold")
    table.add_column("Baseline", justify="right")
    table.add_column("Trained", justify="right")
    table.add_column("\u0394 Change", justify="right")
    table.add_column("Improvement", justify="center")

    common_keys = sorted(set(baseline.keys()) & set(trained.keys()))
    for key in common_keys:
        base_val = baseline[key]
        train_val = trained[key]
        delta = train_val - base_val

        lower_better = any(lb in key.lower() for lb in _LOWER_IS_BETTER)
        improved = (delta < 0) if lower_better else (delta > 0)

        delta_str = f"{delta:+.4f}"
        if improved:
            color = "green"
            mark = "[green]\u2713[/green]"
        elif abs(delta) < 1e-6:
            color = "white"
            mark = "\u2014"
        else:
            color = "red"
            mark = "[red]\u2717[/red]"

        table.add_row(
            key,
            f"{base_val:.4f}",
            f"{train_val:.4f}",
            f"[{color}]{delta_str}[/{color}]",
            mark,
        )

    console.print()
    console.print(table)


def find_latest_model_dir(output_dir: Path) -> Path | None:
    """Find the most recently modified model directory under output_dir.

    Scans for ``<run-id>/final/`` subdirectories containing a ``config.json``
    file and returns the most recently modified one.

    Args:
        output_dir: Root output directory to scan.

    Returns:
        Path to the latest model directory, or None if not found.
    """
    if not output_dir.exists():
        return None

    candidates: list[tuple[float, Path]] = []
    for subdir in output_dir.iterdir():
        if not subdir.is_dir():
            continue
        final_dir = subdir / "final"
        config_file = final_dir / "config.json"
        if config_file.exists():
            mtime = config_file.stat().st_mtime
            candidates.append((mtime, final_dir))

    if not candidates:
        return None

    # Return the most recently modified
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]
