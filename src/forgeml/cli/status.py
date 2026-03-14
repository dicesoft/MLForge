"""forge status — project health check command."""

from __future__ import annotations

import json as json_lib
from pathlib import Path
from typing import Any

import typer

from forgeml.cli import callbacks
from forgeml.cli.console import console, json_output

status_app = typer.Typer(
    name="status",
    help="Project health check.",
    no_args_is_help=False,
)


def _check_config_validity() -> dict[str, Any]:
    """Check if forge.yaml exists and is valid."""
    config_path = Path("forge.yaml")
    if not config_path.exists():
        return {"config_valid": None, "config_errors": ["forge.yaml not found"]}
    try:
        from forgeml.config.loader import load_config

        load_config(config_path)
        return {"config_valid": True, "config_errors": []}
    except Exception as exc:
        return {"config_valid": False, "config_errors": [str(exc)]}


def _get_last_run(output_dir: Path) -> dict[str, Any] | None:
    """Read last training result from output directory."""
    result_file = output_dir / "train_result.json"
    if not result_file.exists():
        return None
    try:
        return json_lib.loads(result_file.read_text(encoding="utf-8"))
    except Exception:
        return None


def _scan_models(output_dir: Path) -> list[str]:
    """Scan output directory for model directories."""
    models: list[str] = []
    if not output_dir.exists():
        return models
    for p in output_dir.iterdir():
        if p.is_dir() and (p / "config.json").exists():
            models.append(str(p))
    return models


def _get_gpu_status() -> dict[str, Any] | None:
    """Get GPU hardware status."""
    try:
        from forgeml.cli.hardware import _hardware_to_dict
        from forgeml.hardware.detection import detect_hardware

        hw = detect_hardware()
        return _hardware_to_dict(hw)
    except Exception:
        return None


def collect_status() -> dict[str, Any]:
    """Collect all project status data."""
    output_dir = Path("./output")

    data: dict[str, Any] = {}
    data.update(_check_config_validity())
    data["last_run"] = _get_last_run(output_dir)
    data["models"] = _scan_models(output_dir)
    data["gpu"] = _get_gpu_status()

    return data


@status_app.callback(invoke_without_command=True)
def status_main() -> None:
    """Show project health: config validity, last run, models, GPU."""
    data = collect_status()

    if callbacks.json_mode:
        json_output(data)
        return

    # Rich output
    from rich.panel import Panel
    from rich.table import Table

    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_column("Label", style="bold cyan", width=16)
    table.add_column("Value")

    # Config status
    if data["config_valid"] is True:
        table.add_row("Config", "[green]Valid[/green]")
    elif data["config_valid"] is False:
        errors = "; ".join(data["config_errors"])
        table.add_row("Config", f"[red]Invalid[/red]: {errors}")
    else:
        table.add_row("Config", "[yellow]Not found[/yellow] (no forge.yaml)")

    # Last run
    last_run = data["last_run"]
    if last_run:
        status = last_run.get("status", "unknown")
        run_id = last_run.get("run_id", "?")
        duration = last_run.get("duration_seconds", 0)
        table.add_row("Last Run", f"{status} (id={run_id}, {duration:.0f}s)")
    else:
        table.add_row("Last Run", "[dim]None[/dim]")

    # Models
    models = data["models"]
    if models:
        table.add_row("Models", f"{len(models)} available")
        for m in models[:5]:
            table.add_row("", f"  {m}")
        if len(models) > 5:
            table.add_row("", f"  ... and {len(models) - 5} more")
    else:
        table.add_row("Models", "[dim]None[/dim]")

    # GPU
    gpu_data = data["gpu"]
    if gpu_data and gpu_data.get("gpus"):
        gpus = gpu_data["gpus"]
        for g in gpus:
            name = g.get("name", "Unknown")
            vram = g.get("vram_total_mb", 0)
            table.add_row("GPU", f"{name} ({vram:,} MB)")
    else:
        table.add_row("GPU", "[yellow]No GPU detected[/yellow]")

    console.print(Panel(table, title="ForgeML Status", border_style="cyan"))
