"""forge hardware — display hardware info and recommendations."""

from __future__ import annotations

import typer
from rich.table import Table

from forgeml.cli import callbacks
from forgeml.cli.console import console, info, json_output, success, warning
from forgeml.hardware.detection import detect_hardware
from forgeml.hardware.matrix import get_recommendations
from forgeml.hardware.types import HardwareInfo

hardware_app = typer.Typer(
    name="hardware",
    help="Detect and display hardware information.",
    no_args_is_help=False,
)


def _hardware_to_dict(hw: HardwareInfo) -> dict:
    """Convert HardwareInfo to a JSON-serializable dict."""
    return {
        "cpu": {"name": hw.cpu_name, "cores": hw.cpu_cores},
        "ram": {"total_mb": hw.ram_total_mb, "available_mb": hw.ram_available_mb},
        "gpus": [
            {
                "name": g.name,
                "vram_total_mb": g.vram_total_mb,
                "vram_available_mb": g.vram_available_mb,
                "cuda_version": g.cuda_version,
                "compute_capability": g.compute_capability,
            }
            for g in hw.gpus
        ],
    }


def _show_hardware_table(hw: HardwareInfo) -> None:
    """Display hardware info as a Rich table."""
    # System info
    table = Table(title="System Hardware", show_header=True, header_style="bold cyan")
    table.add_column("Component", style="bold")
    table.add_column("Details")

    table.add_row("CPU", f"{hw.cpu_name} ({hw.cpu_cores} cores)")
    table.add_row(
        "RAM",
        f"{hw.ram_total_mb:,} MB total / {hw.ram_available_mb:,} MB available",
    )

    if hw.has_gpu:
        for i, gpu in enumerate(hw.gpus):
            gpu_detail = (
                f"{gpu.name}\n"
                f"  VRAM: {gpu.vram_total_mb:,} MB total / {gpu.vram_available_mb:,} MB available"
            )
            if gpu.cuda_version:
                gpu_detail += f"\n  CUDA: {gpu.cuda_version}"
            if gpu.compute_capability:
                gpu_detail += f"\n  Compute: {gpu.compute_capability}"
            table.add_row(f"GPU {i}", gpu_detail)
    else:
        table.add_row("GPU", "[yellow]No NVIDIA GPU detected[/yellow]")

    console.print(table)


def _show_recommendations(hw: HardwareInfo, task_type: str) -> None:
    """Display task-specific recommendations."""
    rec = get_recommendations(hw, task_type)

    table = Table(
        title=f"Recommendations for {task_type.upper()}",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Setting", style="bold")
    table.add_column("Recommendation")

    table.add_row("Max Model Size", rec.max_model_params)
    table.add_row("Suggested Models", "\n".join(rec.suggested_models))
    table.add_row("Max Batch Size", str(rec.max_batch_size))
    table.add_row("Quantization", rec.quant_level)
    table.add_row("Max Sequence Length", str(rec.max_seq_length))
    table.add_row("Notes", rec.notes)

    console.print()
    console.print(table)


@hardware_app.callback(invoke_without_command=True)
def hardware_main(
    json: bool = typer.Option(False, "--json", help="Output in JSON format."),
    task: str | None = typer.Option(  # noqa: UP007
        None,
        "--task",
        help="Show recommendations for a specific task type (sft, dpo).",
    ),
) -> None:
    """Detect and display hardware information.

    Shows CPU, RAM, and GPU details. Use --task to see training recommendations.
    """
    hw = detect_hardware()

    # Support both local --json flag and global --json (callbacks.json_mode)
    use_json = json or callbacks.json_mode
    if use_json:
        data = _hardware_to_dict(hw)
        if task:
            rec = get_recommendations(hw, task)
            data["recommendations"] = {
                "task_type": task,
                "max_model_params": rec.max_model_params,
                "suggested_models": rec.suggested_models,
                "max_batch_size": rec.max_batch_size,
                "quant_level": rec.quant_level,
                "max_seq_length": rec.max_seq_length,
                "notes": rec.notes,
            }
        json_output(data)
        return

    _show_hardware_table(hw)

    if not hw.has_gpu:
        console.print()
        warning("No NVIDIA GPU detected. Training will use CPU only (very slow).")
        info("For GPU-accelerated training, install NVIDIA drivers and CUDA toolkit.")
    else:
        console.print()
        success(f"{len(hw.gpus)} GPU(s) detected with {hw.total_vram_mb:,} MB total VRAM.")

    if task:
        _show_recommendations(hw, task)
